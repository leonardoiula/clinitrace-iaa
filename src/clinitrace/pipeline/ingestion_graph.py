"""Grafo Agéntico en LangGraph para ingesta, verificación determinista y HITL (interrupt)."""

from __future__ import annotations

import operator
import re
import time
from typing import Annotated, Any, Literal, TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt
from pydantic import BaseModel, Field

from clinitrace.config import Settings
from clinitrace.llm import (
    DiskResponseCache,
    build_chat_model,
    estimate_cost_usd,
    invoke_structured,
)
from clinitrace.normalization import canonicalize_analyte, canonicalize_unit, compute_lab_flag
from clinitrace.prompts import (
    CATEGORY_EXTRACTION_PROMPTS,
    HITL_ENRICHMENT_SYSTEM_PROMPT,
    RETRY_CORRECTION_TEMPLATE,
    ROUTER_SYSTEM_PROMPT,
)
from clinitrace.schemas import (
    ClinicalDocumentRecord,
    DocumentCategory,
    ExtractionOutput,
    LabResultItem,
    RawDocument,
    VerificationReport,
)
from clinitrace.storage import ClinicalStore, compute_document_hash
from clinitrace.verifier import normalize_record_in_place, verify_clinical_record

MAX_RETRIES = 2


class RouteDecision(BaseModel):
    category: DocumentCategory
    rationale: str = Field(default="")


class IngestionState(TypedDict, total=False):
    raw_doc: RawDocument
    document_hash: str
    category: DocumentCategory
    record: ClinicalDocumentRecord
    verification: VerificationReport
    retries: int
    hitl_mode: Literal["off", "simulated", "interactive"]
    simulated_user_context: str | None
    hitl_applied: bool
    input_tokens: Annotated[int, operator.add]
    output_tokens: Annotated[int, operator.add]
    trace_events: Annotated[list[str], operator.add]
    model_used: str
    persisted_doc_id: str | None


MONTH_MAP = {
    "enero": 1, "febrero": 2, "marzo": 3, "abril": 4, "mayo": 5, "junio": 6,
    "julio": 7, "agosto": 8, "septiembre": 9, "octubre": 10, "noviembre": 11, "diciembre": 12,
}


def _extract_iso_date_regex(text: str) -> str | None:
    m = re.search(r"\b(\d{4})-(\d{2})-(\d{2})\b", text)
    if m:
        return m.group(0)
    m = re.search(r"\b(\d{2})[/-](\d{2})[/-](\d{4})\b", text)
    if m:
        return f"{m.group(3)}-{m.group(2)}-{m.group(1)}"
    m = re.search(
        r"\b(\d{1,2})\s+de\s+(enero|febrero|marzo|abril|mayo|junio|julio|agosto|septiembre|octubre|noviembre|diciembre)\s+de\s+(\d{4})\b",
        text,
        re.IGNORECASE,
    )
    if m:
        month = MONTH_MAP[m.group(2).lower()]
        return f"{int(m.group(3)):04d}-{month:02d}-{int(m.group(1)):02d}"
    return None


def _mock_route(raw_text: str) -> DocumentCategory:
    low = raw_text.lower()
    if (
        "publicitario" in low
        or "comprobante fiscal" in low
        or "encuesta de satisfacción" in low
        or "no incluye resultados bioquímicos" in low
        or "no contiene resultados médicos" in low
    ):
        return DocumentCategory.RUIDO_O_IRRELEVANTE
    if "confirmación de turno" in low:
        return DocumentCategory.TURNO_O_ADMINISTRATIVO
    if "informe de estudio:" in low or "hallazgos:" in low:
        return DocumentCategory.IMAGEN_O_ESTUDIO
    if "resumen de consulta" in low or "evolución:" in low:
        return DocumentCategory.CONSULTA_MEDICA
    return DocumentCategory.LABORATORIO


def _mock_extract_by_category(raw_doc: RawDocument, category: DocumentCategory) -> ClinicalDocumentRecord:
    """Extractor determinista completo para modo mock (testing de grafo, HITL y storage)."""
    text = raw_doc.raw_text
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    iso_date = _extract_iso_date_regex(text)

    if category == DocumentCategory.RUIDO_O_IRRELEVANTE:
        return ClinicalDocumentRecord(
            category=DocumentCategory.RUIDO_O_IRRELEVANTE,
            summary="Correo administrativo o promocional sin datos clínicos.",
            is_relevant_clinical=False,
        )

    provider = lines[0].title() if lines else None
    if provider and "—" in provider:
        provider = provider.split("—")[0].strip()
    elif "en " in text and category == DocumentCategory.TURNO_O_ADMINISTRATIVO:
        m_prov = re.search(r"su turno en ([^:\n]+):", text)
        provider = m_prov.group(1).strip() if m_prov else None

    physician = None
    specialty = None
    m_doc_spec = re.search(r"Médico solicitante:\s*([^\(\n]+)\s*\(([^)\n]+)\)", text)
    if m_doc_spec:
        physician = m_doc_spec.group(1).strip()
        specialty = m_doc_spec.group(2).strip()
    else:
        m_deriv = re.search(r"Médico derivante:\s*([^-\n]+)\s*-\s*Servicio de\s*([^\n]+)", text)
        if m_deriv:
            physician = m_deriv.group(1).strip()
            specialty = m_deriv.group(2).strip()
        else:
            m_spec = re.search(r"Especialidad:\s*([^\n]+)", text)
            if m_spec:
                specialty = m_spec.group(1).strip()
            m_prof = re.search(r"Profesional:\s*([^\n]+)", text)
            if m_prof:
                physician = m_prof.group(1).strip()

    missing: list[str] = []
    if not physician:
        missing.append("ordering_physician")
    if not specialty:
        missing.append("specialty")

    if category == DocumentCategory.TURNO_O_ADMINISTRATIVO:
        m_time = re.search(r"a las\s+(\d{2}:\d{2})", text)
        appt_iso = f"{iso_date}T{m_time.group(1)}:00" if (iso_date and m_time) else None
        return ClinicalDocumentRecord(
            category=category,
            study_date=iso_date,
            provider_name=provider,
            specialty=specialty,
            ordering_physician=physician,
            study_title=f"Turno {specialty or 'Médico'}",
            summary=f"Turno confirmado con {physician or 'profesional'} ({specialty or 'N/D'}).",
            appointment_datetime=appt_iso,
            missing_metadata=missing,
        )

    if category in (DocumentCategory.IMAGEN_O_ESTUDIO, DocumentCategory.CONSULTA_MEDICA):
        findings: list[str] = []
        followups: list[str] = []
        section = ""
        for ln in lines:
            up = ln.upper()
            if "HALLAZGOS" in up or "EVOLUCIÓN" in up:
                section = "findings"
                continue
            if "SUGERENCIAS" in up or "INDICACIONES" in up:
                section = "followups"
                continue
            if ln.startswith(("-", "*")):
                content = ln.lstrip("-* ").strip()
                if section == "findings":
                    findings.append(content)
                elif section == "followups":
                    followups.append(content)
        return ClinicalDocumentRecord(
            category=category,
            study_date=iso_date,
            provider_name=provider,
            specialty=specialty,
            ordering_physician=physician,
            summary=f"Registro {category.value} del {iso_date}.",
            key_findings=findings,
            recommended_followups=followups,
            missing_metadata=missing,
        )

    # Laboratorio: soporta los 4 formatos sintéticos para validar el grafo en modo offline
    items: list[LabResultItem] = []
    in_results = False
    for ln in lines:
        if ln.upper().startswith("RESULTADOS"):
            in_results = True
            continue
        if ln.startswith("Validado bioquímicamente") or ln.startswith("Pag."):
            continue
        if not in_results:
            continue

        raw_name = val_txt = unit = ref_text = ""
        ref_min = ref_max = None

        if "| Actual:" in ln:
            m = re.match(
                r"^(.+?)\s*\|\s*Actual:\s*([\d.,]+)(?:\s*\(\*\))?\s+(\S+)\s*\|\s*Anterior.*?\|\s*VR:\s*(.+)$",
                ln,
            )
            if m:
                raw_name, val_txt, unit, ref_text = m.groups()
        elif ln.startswith("|"):
            parts = [p.strip() for p in ln.strip("|").split("|")]
            if len(parts) >= 4:
                raw_name, val_txt, unit, ref_text = parts[:4]
        elif "-> Resultado:" in ln:
            m = re.match(r"^-\s*(.+?)\s*->\s*Resultado:\s*([\d.,]+)\s*(\S+)\s*\[Valores de referencia:\s*(.+?)\]", ln)
            if m:
                raw_name, val_txt, unit, ref_text = m.groups()
        elif "(Ref:" in ln:
            m = re.match(r"^(.+?):\s*([\d.,]+)\s*(\S+)\s*\(Ref:\s*(.+?)\)", ln)
            if m:
                raw_name, val_txt, unit, ref_text = m.groups()
        elif "VR:" in ln:
            m = re.match(r"^(.+?)\s{2,}([\d.,]+)(?:\s*\(\*\))?\s+(\S+)\s+VR:\s*(.+)$", ln)
            if m:
                raw_name, val_txt, unit, ref_text = m.groups()

        if not raw_name or not val_txt:
            continue
        val = float(val_txt.replace(",", "."))
        m_range = re.search(r"([\d.,]+)\s*(?:-|a)\s*([\d.,]+)", ref_text)
        if m_range:
            ref_min = float(m_range.group(1).replace(",", "."))
            ref_max = float(m_range.group(2).replace(",", "."))
        else:
            m_up = re.search(r"Hasta\s*([\d.,]+)", ref_text, re.IGNORECASE)
            if m_up:
                ref_min = 0.0
                ref_max = float(m_up.group(1).replace(",", "."))

        canonical = canonicalize_analyte(raw_name)
        c_unit = canonicalize_unit(unit)
        items.append(
            LabResultItem(
                analyte_raw=raw_name.strip(),
                analyte_canonical=canonical,
                value=val,
                value_text=val_txt.strip(),
                unit=c_unit,
                ref_min=ref_min,
                ref_max=ref_max,
                ref_text=ref_text.strip(),
                flag=compute_lab_flag(val, ref_min, ref_max),
                source_quote=ln,
                confidence=0.95,
            )
        )

    return ClinicalDocumentRecord(
        category=DocumentCategory.LABORATORIO,
        study_date=iso_date,
        provider_name=provider,
        specialty=specialty,
        ordering_physician=physician,
        summary=f"Laboratorio del {iso_date} con {len(items)} analitos.",
        lab_results=items,
        missing_metadata=missing,
    )


def _mock_apply_hitl(record: ClinicalDocumentRecord, user_text: str) -> ClinicalDocumentRecord:
    """Parsea respuesta del paciente en modo mock para validar el flujo HITL."""
    updates: dict[str, Any] = {}
    m_doc = re.search(r"(Dr\.|Dra\.)\s+[A-ZÁÉÍÓÚ][a-záéíóú]+\s+[A-ZÁÉÍÓÚ][a-záéíóú]+", user_text)
    if m_doc and not record.ordering_physician:
        updates["ordering_physician"] = m_doc.group(0)
    for spec in ("Endocrinología", "Clínica Médica", "Hematología", "Ginecología", "Cardiología"):
        if spec.lower() in user_text.lower() and not record.specialty:
            updates["specialty"] = spec
            break
    remaining_missing = [m for m in record.missing_metadata if m not in updates]
    updates["missing_metadata"] = remaining_missing
    return record.model_copy(update=updates)


def build_ingestion_graph(
    settings: Settings,
    provider: str | None = None,
    model_name: str | None = None,
    store: ClinicalStore | None = None,
    use_cache: bool = True,
    checkpointer: Any = None,
    patient_id: str = "default",
    expected_patient_name: str | None = None,
):
    """Construye y compila el StateGraph de LangGraph para ingesta verificada + HITL."""
    chosen_provider = provider or settings.llm_provider
    cache = DiskResponseCache(settings.cache_dir, enabled=use_cache)

    llm = None
    resolved_model = "mock-agent"
    if chosen_provider != "mock":
        llm, resolved_model = build_chat_model(
            settings, provider=chosen_provider, model_name=model_name
        )

    def node_parse_and_route(state: IngestionState) -> dict[str, Any]:
        raw_doc = state["raw_doc"]
        doc_hash = compute_document_hash(raw_doc.raw_text)
        if chosen_provider == "mock":
            cat = _mock_route(raw_doc.raw_text)
            return {
                "document_hash": doc_hash,
                "category": cat,
                "retries": 0,
                "hitl_applied": False,
                "model_used": resolved_model,
                "input_tokens": 120,
                "output_tokens": 25,
                "trace_events": [f"route:{cat.value}"],
            }

        cache_payload = {
            "node": "route_v2",
            "provider": chosen_provider,
            "model": resolved_model,
            "doc_hash": doc_hash,
        }
        cached = cache.get("route", cache_payload)
        if cached:
            cat = DocumentCategory(cached["category"])
            in_tok, out_tok = int(cached["input_tokens"]), int(cached["output_tokens"])
        else:
            parsed, in_tok, out_tok = invoke_structured(
                llm,
                RouteDecision,
                [
                    SystemMessage(content=ROUTER_SYSTEM_PROMPT),
                    HumanMessage(content=raw_doc.raw_text[:3000]),
                ],
                provider=chosen_provider,
            )
            cat = parsed.category
            cache.set(
                "route",
                cache_payload,
                {"category": cat.value, "input_tokens": in_tok, "output_tokens": out_tok},
            )

        return {
            "document_hash": doc_hash,
            "category": cat,
            "retries": 0,
            "hitl_applied": False,
            "model_used": resolved_model,
            "input_tokens": in_tok,
            "output_tokens": out_tok,
            "trace_events": [f"route:{cat.value}"],
        }

    def node_extract_structured(state: IngestionState) -> dict[str, Any]:
        raw_doc = state["raw_doc"]
        category = state["category"]
        retries = state.get("retries", 0)
        prev_ver = state.get("verification")

        if chosen_provider == "mock":
            rec = _mock_extract_by_category(raw_doc, category)
            return {
                "record": rec,
                "retries": retries + (1 if prev_ver and not prev_ver.passed else 0),
                "input_tokens": 280,
                "output_tokens": 180,
                "trace_events": [f"extract:attempt_{retries + 1}"],
            }

        sys_prompt = CATEGORY_EXTRACTION_PROMPTS[category]
        user_content = f"DOCUMENTO ({raw_doc.filename}):\n\n{raw_doc.raw_text}"
        if prev_ver and not prev_ver.passed:
            bullets = "\n".join(
                f"- [{i.field}] {i.message}" for i in prev_ver.issues if i.severity == "error"
            )
            user_content += "\n\n" + RETRY_CORRECTION_TEMPLATE.format(issues_bullet_list=bullets)

        cache_payload = {
            "node": "extract_v3",
            "provider": chosen_provider,
            "model": resolved_model,
            "doc_hash": state["document_hash"],
            "category": category.value,
            "retry": retries,
            "feedback": prev_ver.model_dump(mode="json") if prev_ver and not prev_ver.passed else None,
        }
        cached = cache.get("extract", cache_payload)
        if cached:
            rec = ClinicalDocumentRecord.model_validate(cached["record"])
            in_tok, out_tok = int(cached["input_tokens"]), int(cached["output_tokens"])
        else:
            rec, in_tok, out_tok = invoke_structured(
                llm,
                ClinicalDocumentRecord,
                [
                    SystemMessage(content=sys_prompt),
                    HumanMessage(content=user_content),
                ],
                provider=chosen_provider,
            )
            cache.set(
                "extract",
                cache_payload,
                {
                    "record": rec.model_dump(mode="json"),
                    "input_tokens": in_tok,
                    "output_tokens": out_tok,
                },
            )

        next_retries = retries + (1 if prev_ver and not prev_ver.passed else 0)
        return {
            "record": rec,
            "retries": next_retries,
            "input_tokens": in_tok,
            "output_tokens": out_tok,
            "trace_events": [f"extract:attempt_{next_retries + 1}"],
        }

    def node_verify_and_normalize(state: IngestionState) -> dict[str, Any]:
        normalized = normalize_record_in_place(state["record"])
        ver = verify_clinical_record(normalized, state["raw_doc"].raw_text)
        # Guardrail multi-paciente: avisar si el nombre extraído del PDF no coincide con el perfil activo
        if expected_patient_name and normalized.patient_name:
            exp_tokens = {t.lower() for t in re.findall(r"[A-Za-zÁÉÍÓÚáéíóú]{3,}", expected_patient_name)}
            got_tokens = {t.lower() for t in re.findall(r"[A-Za-zÁÉÍÓÚáéíóú]{3,}", normalized.patient_name)}
            if exp_tokens and got_tokens and not (exp_tokens & got_tokens):
                reasons = list(ver.hitl_reasons) + [
                    f"Posible cruce de paciente: el documento dice '{normalized.patient_name}' "
                    f"pero el perfil activo es '{expected_patient_name}'."
                ]
                ver = ver.model_copy(update={"needs_hitl": True, "hitl_reasons": reasons})
        return {
            "record": normalized,
            "verification": ver,
            "trace_events": [f"verify:passed={ver.passed},grounding={ver.grounding_rate}"],
        }

    def route_after_verify(state: IngestionState) -> str:
        ver = state["verification"]
        retries = state.get("retries", 0)
        if not ver.passed and retries < MAX_RETRIES:
            return "retry_extract"
        hitl_mode = state.get("hitl_mode", "off")
        if ver.needs_hitl and hitl_mode in ("interactive", "simulated"):
            if hitl_mode == "simulated" and not state.get("simulated_user_context"):
                return "persist"
            return "human_review"
        return "persist"

    def node_human_review(state: IngestionState) -> dict[str, Any]:
        hitl_mode = state.get("hitl_mode", "off")
        ver = state["verification"]
        rec = state["record"]

        if hitl_mode == "interactive":
            user_answer = interrupt(
                {
                    "doc_id": state["raw_doc"].doc_id,
                    "reasons": ver.hitl_reasons,
                    "current_record": rec.model_dump(mode="json"),
                    "prompt": (
                        "Falta contexto o confirmación clínica antes de guardar. "
                        "Contame en lenguaje natural médico/especialidad/fecha o confirmá 'OK':"
                    ),
                }
            )
            user_text = str(user_answer)
        else:
            user_text = str(state.get("simulated_user_context") or "")

        if not user_text.strip() or user_text.strip().lower() == "ok":
            return {
                "hitl_applied": True,
                "trace_events": ["hitl:confirmed_without_changes"],
            }

        if chosen_provider == "mock":
            enriched = _mock_apply_hitl(rec, user_text)
            new_ver = verify_clinical_record(enriched, state["raw_doc"].raw_text)
            return {
                "record": enriched,
                "verification": new_ver,
                "hitl_applied": True,
                "input_tokens": 120,
                "output_tokens": 120,
                "trace_events": ["hitl:enriched_mock"],
            }

        parsed_enriched, in_tok, out_tok = invoke_structured(
            llm,
            ClinicalDocumentRecord,
            [
                SystemMessage(content=HITL_ENRICHMENT_SYSTEM_PROMPT),
                HumanMessage(
                    content=(
                        f"REGISTRO ACTUAL (JSON):\n{rec.model_dump_json(indent=2)}\n\n"
                        f"ACLARACIÓN DEL PACIENTE:\n{user_text}"
                    )
                ),
            ],
            provider=chosen_provider,
        )
        enriched = normalize_record_in_place(parsed_enriched)
        new_ver = verify_clinical_record(enriched, state["raw_doc"].raw_text)
        return {
            "record": enriched,
            "verification": new_ver,
            "hitl_applied": True,
            "input_tokens": in_tok,
            "output_tokens": out_tok,
            "trace_events": ["hitl:enriched_llm"],
        }

    def node_persist_record(state: IngestionState) -> dict[str, Any]:
        rec = state["record"]
        if store is None or rec.category == DocumentCategory.RUIDO_O_IRRELEVANTE:
            return {"persisted_doc_id": None, "trace_events": ["persist:skipped"]}
        doc_id, created = store.upsert_document(
            doc_id=state["raw_doc"].doc_id,
            filename=state["raw_doc"].filename,
            raw_text=state["raw_doc"].raw_text,
            record=rec,
            patient_id=patient_id,
            source_path=state["raw_doc"].source_path,
        )
        return {
            "persisted_doc_id": doc_id,
            "trace_events": [f"persist:id={doc_id},created={created}"],
        }

    graph = StateGraph(IngestionState)
    graph.add_node("parse_and_route", node_parse_and_route)
    graph.add_node("extract_structured", node_extract_structured)
    graph.add_node("verify_and_normalize", node_verify_and_normalize)
    graph.add_node("human_review", node_human_review)
    graph.add_node("persist_record", node_persist_record)

    graph.add_edge(START, "parse_and_route")
    graph.add_edge("parse_and_route", "extract_structured")
    graph.add_edge("extract_structured", "verify_and_normalize")
    graph.add_conditional_edges(
        "verify_and_normalize",
        route_after_verify,
        {
            "retry_extract": "extract_structured",
            "human_review": "human_review",
            "persist": "persist_record",
        },
    )
    graph.add_edge("human_review", "persist_record")
    graph.add_edge("persist_record", END)

    return graph.compile(checkpointer=checkpointer or InMemorySaver())


def run_agent_ingestion(
    raw_doc: RawDocument,
    settings: Settings,
    provider: str | None = None,
    model_name: str | None = None,
    store: ClinicalStore | None = None,
    hitl_mode: Literal["off", "simulated", "interactive"] = "off",
    simulated_user_context: str | None = None,
    use_cache: bool = True,
    thread_id: str | None = None,
) -> ExtractionOutput:
    """Ejecuta el grafo agéntico de ingesta y devuelve ExtractionOutput con telemetría."""
    app = build_ingestion_graph(
        settings=settings,
        provider=provider,
        model_name=model_name,
        store=store,
        use_cache=use_cache,
    )
    t0 = time.perf_counter()
    config = {"configurable": {"thread_id": thread_id or raw_doc.doc_id}}
    final_state = app.invoke(
        {
            "raw_doc": raw_doc,
            "hitl_mode": hitl_mode,
            "simulated_user_context": simulated_user_context,
            "input_tokens": 0,
            "output_tokens": 0,
            "trace_events": [],
        },
        config=config,
    )
    latency = time.perf_counter() - t0
    in_tok = int(final_state.get("input_tokens", 0))
    out_tok = int(final_state.get("output_tokens", 0))
    resolved_model = str(final_state.get("model_used", ""))

    return ExtractionOutput(
        doc_id=raw_doc.doc_id,
        document_hash=final_state["document_hash"],
        record=final_state["record"],
        verification=final_state["verification"],
        retries_used=int(final_state.get("retries", 0)),
        hitl_applied=bool(final_state.get("hitl_applied", False)),
        model_used=resolved_model,
        latency_seconds=latency,
        input_tokens=in_tok,
        output_tokens=out_tok,
        estimated_cost_usd=estimate_cost_usd(resolved_model, in_tok, out_tok),
    )
