"""Baseline zero-shot de una sola pasada (alternativa simple Y de la hipótesis)."""

from __future__ import annotations

import re
import time
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from clinitrace.config import Settings
from clinitrace.llm import (
    DiskResponseCache,
    build_chat_model,
    estimate_cost_usd,
    extract_token_usage,
    invoke_with_retry,
)
from clinitrace.prompts import BASELINE_ZEROSHOT_SYSTEM_PROMPT
from clinitrace.schemas import (
    ClinicalDocumentRecord,
    DocumentCategory,
    ExtractionOutput,
    LabFlag,
    LabResultItem,
    RawDocument,
)
from clinitrace.storage import compute_document_hash
from clinitrace.verifier import verify_clinical_record


def _mock_baseline_extract(raw_doc: RawDocument) -> ClinicalDocumentRecord:
    """Extractor heurístico simple para modo offline/CI (simula un baseline naive sin normalización)."""
    text = raw_doc.raw_text
    low = text.lower()

    if "publicitario" in low or "factura" in low or "encuesta de satisfacción" in low:
        return ClinicalDocumentRecord(
            category=DocumentCategory.RUIDO_O_IRRELEVANTE,
            summary="Documento sin datos clínicos.",
            is_relevant_clinical=False,
        )
    if "confirmación de turno" in low:
        m_date = re.search(r"(\d{2})/(\d{2})/(\d{4})\s+a las\s+(\d{2}:\d{2})", text)
        iso_date = f"{m_date.group(3)}-{m_date.group(2)}-{m_date.group(1)}" if m_date else None
        appt_iso = f"{iso_date}T{m_date.group(4)}:00" if m_date else None
        return ClinicalDocumentRecord(
            category=DocumentCategory.TURNO_O_ADMINISTRATIVO,
            study_date=iso_date,
            appointment_datetime=appt_iso,
            summary="Turno médico detectado por baseline.",
        )
    if "hallazgos:" in low:
        return ClinicalDocumentRecord(
            category=DocumentCategory.IMAGEN_O_ESTUDIO,
            summary="Informe de imagen detectado por baseline.",
            key_findings=[
                line.lstrip("- ").strip()
                for line in text.splitlines()
                if line.strip().startswith("-")
            ][:2],
        )
    if "evolución:" in low:
        return ClinicalDocumentRecord(
            category=DocumentCategory.CONSULTA_MEDICA,
            summary="Consulta médica detectada por baseline.",
            key_findings=[
                line.lstrip("* ").strip()
                for line in text.splitlines()
                if line.strip().startswith("*")
            ][:2],
        )

    # Baseline laboratorio naive: solo captura líneas con formato simple ':' (pierde otros layouts)
    items: list[LabResultItem] = []
    for line in text.splitlines():
        m = re.match(r"^\s*([A-Za-zÁÉÍÓÚáéíóú0-9\-\s\(\)]+):\s*([\d.,]+)\s*([^\s(]+)", line)
        if m and "paciente" not in m.group(1).lower() and "fecha" not in m.group(1).lower():
            raw_name = m.group(1).strip()
            val_txt = m.group(2).strip()
            try:
                val = float(val_txt.replace(",", "."))
            except ValueError:
                continue
            items.append(
                LabResultItem(
                    analyte_raw=raw_name,
                    analyte_canonical=raw_name,  # sin normalización
                    value=val,
                    value_text=val_txt,
                    unit=m.group(3).strip(),
                    flag=LabFlag.DESCONOCIDO,
                    source_quote=line.strip(),
                    confidence=0.7,
                )
            )
    return ClinicalDocumentRecord(
        category=DocumentCategory.LABORATORIO,
        summary="Laboratorio extraído por baseline zero-shot.",
        lab_results=items,
    )


def run_baseline_extraction(
    raw_doc: RawDocument,
    settings: Settings,
    provider: str | None = None,
    model_name: str | None = None,
    use_cache: bool = True,
) -> ExtractionOutput:
    """Ejecuta el baseline zero-shot (1 sola llamada, sin ruteo ni loop verificador)."""
    chosen_provider = provider or settings.llm_provider
    doc_hash = compute_document_hash(raw_doc.raw_text)
    t0 = time.perf_counter()

    if chosen_provider == "mock":
        record = _mock_baseline_extract(raw_doc)
        latency = time.perf_counter() - t0
        ver = verify_clinical_record(record, raw_doc.raw_text)
        return ExtractionOutput(
            doc_id=raw_doc.doc_id,
            document_hash=doc_hash,
            record=record,
            verification=ver,
            retries_used=0,
            hitl_applied=False,
            model_used="mock-baseline",
            latency_seconds=latency,
            input_tokens=300,
            output_tokens=150,
            estimated_cost_usd=0.0,
        )

    llm, resolved_model = build_chat_model(settings, provider=chosen_provider, model_name=model_name)
    cache = DiskResponseCache(settings.cache_dir, enabled=use_cache)
    cache_payload: dict[str, Any] = {
        "mode": "baseline_v1",
        "provider": chosen_provider,
        "model": resolved_model,
        "doc_hash": doc_hash,
    }

    cached = cache.get("baseline", cache_payload)
    if cached:
        record = ClinicalDocumentRecord.model_validate(cached["record"])
        in_tok = int(cached["input_tokens"])
        out_tok = int(cached["output_tokens"])
    else:
        structured_llm = llm.with_structured_output(ClinicalDocumentRecord, include_raw=True)
        response = invoke_with_retry(
            structured_llm,
            [
                SystemMessage(content=BASELINE_ZEROSHOT_SYSTEM_PROMPT),
                HumanMessage(content=f"DOCUMENTO:\n\n{raw_doc.raw_text}"),
            ],
        )
        parsed = response.get("parsed")
        raw_msg = response.get("raw")
        if parsed is None:
            raise RuntimeError(f"Baseline no devolvió JSON válido: {response.get('parsing_error')}")
        record = parsed
        in_tok, out_tok = extract_token_usage(raw_msg)
        cache.set(
            "baseline",
            cache_payload,
            {
                "record": record.model_dump(mode="json"),
                "input_tokens": in_tok,
                "output_tokens": out_tok,
            },
        )

    latency = time.perf_counter() - t0
    ver = verify_clinical_record(record, raw_doc.raw_text)
    cost = estimate_cost_usd(resolved_model, in_tok, out_tok)

    return ExtractionOutput(
        doc_id=raw_doc.doc_id,
        document_hash=doc_hash,
        record=record,
        verification=ver,
        retries_used=0,
        hitl_applied=False,
        model_used=resolved_model,
        latency_seconds=latency,
        input_tokens=in_tok,
        output_tokens=out_tok,
        estimated_cost_usd=cost,
    )
