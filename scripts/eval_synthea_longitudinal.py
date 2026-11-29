"""Benchmark externo longitudinal con MITRE Synthea (LOINC/UCUM real) en MLflow.

Convierte encuentros y observaciones reales de laboratorio de un paciente crónico
multi-año de MITRE Synthea (CSV/FHIR) en documentos clínicos heterogéneos
(LABORATORIO + CONSULTA_MEDICA) con Ground Truth exacto, ejecuta Baseline vs
Agente LangGraph con tracking en MLflow y opcionalmente carga el paciente como
segundo perfil en data/runtime/clinitrace.db para explorarlo en Streamlit.
"""

from __future__ import annotations

import argparse
import collections
import csv
import json
import re
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import mlflow
from rich.console import Console
from rich.table import Table

from clinitrace.config import get_settings
from clinitrace.evaluation.metrics import aggregate_scores, score_document
from clinitrace.normalization import canonicalize_analyte, canonicalize_unit, compute_lab_flag
from clinitrace.pipeline.baseline import run_baseline_extraction
from clinitrace.pipeline.ingestion_graph import run_agent_ingestion
from clinitrace.schemas import (
    AppointmentRecord,
    ClinicalDocumentRecord,
    DocumentCategory,
    GroundTruthDocument,
    LabResultItem,
    RawDocument,
)
from clinitrace.storage import ClinicalStore

console = Console()

DEFAULT_PATIENT_UUID = "5023649c-df68-3e03-8b3a-a6836cc42c39"
PROFILE_PATIENT_ID = "synthea_barreto"

# Mapa LOINC -> (nombre_canónico_clinitrace, unidad_canónica, ref_min, ref_max)
LOINC_CLINICAL_MAP: dict[str, tuple[str, str, float | None, float | None]] = {
    "2339-0": ("Glucemia", "mg/dL", 70.0, 100.0),
    "2345-7": ("Glucemia", "mg/dL", 70.0, 100.0),
    "4548-4": ("HbA1c", "%", 4.0, 5.7),
    "38483-4": ("Creatinina", "mg/dL", 0.7, 1.3),
    "2160-0": ("Creatinina", "mg/dL", 0.7, 1.3),
    "6299-2": ("Urea", "mg/dL", 7.0, 20.0),
    "3094-0": ("Urea", "mg/dL", 7.0, 20.0),
    "1742-6": ("TGP (ALT)", "U/L", 7.0, 56.0),
    "1920-8": ("TGO (AST)", "U/L", 10.0, 40.0),
    "2093-3": ("Colesterol Total", "mg/dL", None, 200.0),
    "18262-6": ("Colesterol LDL", "mg/dL", None, 100.0),
    "2085-9": ("Colesterol HDL", "mg/dL", 40.0, None),
    "2571-8": ("Triglicéridos", "mg/dL", None, 150.0),
    "718-7": ("Hemoglobina", "g/dL", 13.5, 17.5),
    "4544-3": ("Hematocrito", "%", 41.0, 50.0),
    "6690-2": ("Leucocitos", "x10^3/uL", 4.5, 11.0),
    "777-3": ("Plaquetas", "x10^3/uL", 150.0, 400.0),
    "2947-0": ("Sodio", "mmol/L", 136.0, 145.0),
    "2951-2": ("Sodio", "mmol/L", 136.0, 145.0),
    "6298-4": ("Potasio", "mmol/L", 3.5, 5.1),
    "2823-3": ("Potasio", "mmol/L", 3.5, 5.1),
    "49765-1": ("Calcio", "mg/dL", 8.5, 10.5),
    "17861-6": ("Calcio", "mg/dL", 8.5, 10.5),
    "2069-3": ("Cloro", "mmol/L", 98.0, 107.0),
    "5803-2": ("pH Urinario", "pH", 5.0, 8.0),
    "5804-0": ("Proteínas en Orina", "mg/dL", 0.0, 15.0),
    "33914-3": ("eGFR", "mL/min/1.73m2", 60.0, None),
}


def _clean_synthea_name(raw_name: str) -> str:
    """Elimina los sufijos numéricos que Synthea agrega a nombres sintéticos."""
    return re.sub(r"\d+", "", raw_name).strip()


def _format_ref_range(ref_min: float | None, ref_max: float | None, unit: str) -> str:
    if ref_min is not None and ref_max is not None:
        return f"{ref_min} - {ref_max} {unit}"
    if ref_max is not None:
        return f"< {ref_max} {unit}"
    if ref_min is not None:
        return f"> {ref_min} {unit}"
    return "N/D"


def build_synthea_documents(
    synthea_dir: Path,
    vault_dir: Path,
    patient_uuid: str = DEFAULT_PATIENT_UUID,
    max_docs: int = 18,
) -> tuple[str, list[GroundTruthDocument]]:
    """Genera documentos clínicos heterogéneos y Ground Truth desde CSVs de MITRE Synthea."""
    vault_dir.mkdir(parents=True, exist_ok=True)

    patients = {
        r["Id"]: r
        for r in csv.DictReader((synthea_dir / "patients.csv").open(encoding="utf-8"))
    }
    orgs = {
        r["Id"]: r["NAME"]
        for r in csv.DictReader((synthea_dir / "organizations.csv").open(encoding="utf-8"))
    }
    providers = {
        r["Id"]: (_clean_synthea_name(r["NAME"]), r.get("SPECIALITY", "INTERNAL MEDICINE"))
        for r in csv.DictReader((synthea_dir / "providers.csv").open(encoding="utf-8"))
    }
    encounters = {
        r["Id"]: r
        for r in csv.DictReader((synthea_dir / "encounters.csv").open(encoding="utf-8"))
        if r["PATIENT"] == patient_uuid
    }
    conditions = [
        r["DESCRIPTION"]
        for r in csv.DictReader((synthea_dir / "conditions.csv").open(encoding="utf-8"))
        if r["PATIENT"] == patient_uuid and not r.get("STOP")
    ]
    active_conditions = sorted(set(conditions))[:5]

    patient_row = patients[patient_uuid]
    patient_name = (
        f"{_clean_synthea_name(patient_row['FIRST'])} "
        f"{_clean_synthea_name(patient_row['LAST'])}"
    )

    enc_obs: dict[str, list[dict[str, str]]] = collections.defaultdict(list)
    with (synthea_dir / "observations.csv").open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["PATIENT"] != patient_uuid:
                continue
            if r["CODE"] not in LOINC_CLINICAL_MAP:
                continue
            try:
                float(r["VALUE"])
            except ValueError:
                continue
            enc_obs[r["ENCOUNTER"]].append(r)

    eligible: list[tuple[str, str, list[dict[str, str]]]] = []
    for eid, rows in enc_obs.items():
        seen_canon: set[str] = set()
        deduped: list[dict[str, str]] = []
        for r in rows:
            canon = LOINC_CLINICAL_MAP[r["CODE"]][0]
            if canon not in seen_canon:
                seen_canon.add(canon)
                deduped.append(r)
        if len(deduped) >= 4:
            dt_str = deduped[0]["DATE"][:10]
            eligible.append((dt_str, eid, deduped[:8]))

    eligible.sort(key=lambda x: x[0])

    if len(eligible) > max_docs:
        step = (len(eligible) - 1) / (max_docs - 1)
        selected = [eligible[round(i * step)] for i in range(max_docs)]
    else:
        selected = eligible

    ground_truths: list[GroundTruthDocument] = []

    for idx, (dt_str, eid, rows) in enumerate(selected, start=1):
        enc = encounters.get(eid, {})
        institution = orgs.get(enc.get("ORGANIZATION", ""), "Massachusetts General Clinic")
        prov_name, prov_spec = providers.get(
            enc.get("PROVIDER", ""), ("Clinic Staff", "INTERNAL MEDICINE")
        )
        physician = f"Dr/a. {prov_name}"
        doc_id = f"synthea_{idx:03d}"

        is_consult = idx % 3 == 0
        category = DocumentCategory.CONSULTA_MEDICA if is_consult else DocumentCategory.LABORATORIO
        specialty = prov_spec.title() if is_consult else "Laboratorio Clínico"

        gt_labs: list[LabResultItem] = []
        lab_lines: list[str] = []
        prose_items: list[str] = []

        for r in rows:
            code = r["CODE"]
            raw_desc = r["DESCRIPTION"]
            raw_unit = r["UNITS"] or LOINC_CLINICAL_MAP[code][1]
            val = round(float(r["VALUE"]), 2)
            canon_name, canon_unit, ref_min, ref_max = LOINC_CLINICAL_MAP[code]
            flag = compute_lab_flag(val, ref_min, ref_max)
            ref_str = _format_ref_range(ref_min, ref_max, raw_unit)

            gt_labs.append(
                LabResultItem(
                    analyte_raw=raw_desc,
                    analyte_canonical=canon_name,
                    value=val,
                    value_text=str(val),
                    unit=canon_unit,
                    ref_min=ref_min,
                    ref_max=ref_max,
                    ref_text=ref_str,
                    flag=flag,
                    source_quote=f"{raw_desc}: {val} {raw_unit}",
                )
            )
            lab_lines.append(f"- [{code}] {raw_desc}: {val} {raw_unit}  (Ref: {ref_str})")
            prose_items.append(f"{raw_desc} en {val} {raw_unit} (ref {ref_str})")

        if is_consult:
            enc_reason = (
                enc.get("REASONDESCRIPTION") or enc.get("DESCRIPTION") or "Follow-up encounter"
            )
            text = (
                f"CLINICAL ENCOUNTER NOTE / NOTA DE CONSULTA EXTERNA (MITRE Synthea EHR)\n"
                f"Institución: {institution}\n"
                f"Fecha: {dt_str}\n"
                f"Paciente: {patient_name}\n"
                f"Profesional: {physician} — Especialidad: {specialty}\n"
                f"Motivo de consulta: {enc_reason}\n"
                f"Antecedentes activos: {', '.join(active_conditions)}\n\n"
                f"Evolución y resultados revisados en consulta:\n"
                f"Paciente concurre a control longitudinal de patología crónica. "
                f"Se revisan determinaciones recientes: {'; '.join(prose_items)}.\n"
                f"Conducta: Se indica continuar controles periódicos y seguimiento ambulatorio.\n"
            )
            expected_findings = [enc_reason, *active_conditions[:2]]
            study_title = f"Consulta {specialty} — {enc_reason}"
        else:
            text = (
                f"LABORATORY REPORT / INFORME DE LABORATORIO CLÍNICO (MITRE Synthea LOINC)\n"
                f"Centro / Institución: {institution}\n"
                f"Fecha de realización: {dt_str}\n"
                f"Paciente: {patient_name}\n"
                f"Médico solicitante: {physician}\n"
                f"Encuentro EHR: {enc.get('DESCRIPTION', 'Laboratory panel')}\n\n"
                f"RESULTADOS ANALÍTICOS:\n"
                + "\n".join(lab_lines)
                + "\n\nInforme validado electrónicamente desde registro FHIR/LOINC.\n"
            )
            expected_findings = []
            study_title = f"Panel Laboratorio LOINC ({len(gt_labs)} analitos)"

        file_path = vault_dir / f"{doc_id}_{dt_str}.txt"
        file_path.write_text(text, encoding="utf-8")

        raw_doc = RawDocument(
            doc_id=doc_id,
            filename=file_path.name,
            source_channel="manual",
            raw_text=text,
            source_path=str(file_path.resolve()),
        )
        expected_rec = ClinicalDocumentRecord(
            category=category,
            patient_name=patient_name,
            study_date=dt_str,
            provider_name=institution,
            specialty=specialty,
            ordering_physician=physician,
            study_title=study_title,
            summary=f"Registro Synthea EHR ({dt_str}) en {institution}.",
            lab_results=gt_labs,
            key_findings=expected_findings,
        )
        ground_truths.append(
            GroundTruthDocument(
                doc_id=doc_id,
                split="test",
                template_style="synthea_loinc_consult" if is_consult else "synthea_loinc_lab",
                raw_document=raw_doc,
                expected=expected_rec,
            )
        )

    return patient_name, ground_truths


def _audit_loinc_gaps(
    preds: list[tuple[str, ClinicalDocumentRecord]],
    gts: list[GroundTruthDocument],
) -> dict[str, Any]:
    """Audita exactamente qué analitos/unidades LOINC quedaron sin normalizar."""
    gt_by_id = {g.doc_id: g for g in gts}
    unmatched_analytes: collections.Counter[str] = collections.Counter()
    unmatched_units: collections.Counter[str] = collections.Counter()
    total_gt_labs = 0
    matched_canon_labs = 0
    matched_units = 0

    for doc_id, pred in preds:
        gt = gt_by_id[doc_id]
        total_gt_labs += len(gt.expected.lab_results)
        gt_by_name = {
            canonicalize_analyte(lab.analyte_canonical): lab for lab in gt.expected.lab_results
        }

        for p_lab in pred.lab_results:
            p_canon = canonicalize_analyte(p_lab.analyte_canonical or p_lab.analyte_raw)
            if p_canon in gt_by_name:
                matched_canon_labs += 1
                gt_unit = canonicalize_unit(gt_by_name[p_canon].unit)
                p_unit = canonicalize_unit(p_lab.unit)
                if gt_unit == p_unit:
                    matched_units += 1
                else:
                    unmatched_units[f"{p_lab.unit} (esperado {gt_unit})"] += 1
            else:
                unmatched_analytes[f"{p_lab.analyte_raw} -> {p_canon}"] += 1

    return {
        "total_gt_labs": total_gt_labs,
        "matched_canon_labs": matched_canon_labs,
        "analyte_canonical_match_rate": round(matched_canon_labs / max(1, total_gt_labs), 4),
        "unit_exact_match_rate": round(matched_units / max(1, matched_canon_labs), 4),
        "top_unmatched_analytes": unmatched_analytes.most_common(12),
        "top_unmatched_units": unmatched_units.most_common(10),
    }


def run_benchmark(
    mode: str,
    tag: str,
    provider: str,
    model: str | None,
    gts: list[GroundTruthDocument],
    patient_name: str,
    load_db: bool = False,
) -> dict[str, Any]:
    settings = get_settings()
    if model:
        settings = settings.model_copy(update={"gemini_model": model})
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    mlflow.set_experiment(settings.mlflow_experiment_name)

    run_name = f"synthea_{tag}_{mode}_{provider}"
    scores = []
    preds_for_audit: list[tuple[str, ClinicalDocumentRecord]] = []
    extracted_for_db = []
    errors = 0

    console.print(
        f"\n[bold cyan]=== Ejecutando {run_name} ({len(gts)} docs Synthea) ===[/bold cyan]"
    )

    with mlflow.start_run(run_name=run_name):
        mlflow.log_params(
            {
                "dataset": "mitre_synthea_csv_longitudinal",
                "patient": patient_name,
                "tag": tag,
                "mode": mode,
                "provider": provider,
                "model": settings.gemini_model if provider == "google_genai" else provider,
                "n_docs": len(gts),
            }
        )

        for i, gt in enumerate(gts, start=1):
            t0 = time.perf_counter()
            doc = gt.raw_document
            try:
                if mode == "baseline":
                    out = run_baseline_extraction(doc, settings=settings, provider=provider)
                else:
                    out = run_agent_ingestion(
                        doc, settings=settings, provider=provider, hitl_mode="off"
                    )
                dt_s = time.perf_counter() - t0
                sc = score_document(gt, out)
                scores.append(sc)
                preds_for_audit.append((doc.doc_id, out.record))
                extracted_for_db.append((doc, out))
                lf1_str = f"{sc.lab_f1:.3f}" if sc.lab_f1 is not None else "N/A  "
                print(
                    f"  [{i:2d}/{len(gts)}] {doc.doc_id} ({gt.expected.category.value:15s}) "
                    f"| score={sc.weighted_score:.3f} | lab_f1={lf1_str} "
                    f"| hall={sc.hallucinated_values} | retries={out.retries_used} | {dt_s:.1f}s",
                    flush=True,
                )
            except Exception as exc:
                errors += 1
                print(f"  [{i:2d}/{len(gts)}] {doc.doc_id} | ERROR: {exc}", flush=True)

        summary = aggregate_scores(scores)
        audit = _audit_loinc_gaps(preds_for_audit, gts)

        mlflow.log_metrics(
            {
                "resolved_rate": float(summary.get("resolved_rate", 0.0)),
                "weighted_score_mean": float(summary.get("weighted_score_mean", 0.0)),
                "lab_f1_mean": float(summary.get("lab_f1_mean") or 0.0),
                "lab_numeric_accuracy_mean": float(
                    summary.get("lab_numeric_accuracy_mean") or 0.0
                ),
                "date_accuracy": float(summary.get("date_accuracy", 0.0)),
                "category_accuracy": float(summary.get("category_accuracy", 0.0)),
                "numeric_hallucination_rate": float(
                    summary.get("numeric_hallucination_rate", 0.0)
                ),
                "analyte_canonical_match_rate": float(audit["analyte_canonical_match_rate"]),
                "unit_exact_match_rate": float(audit["unit_exact_match_rate"]),
                "total_tokens": float(summary.get("total_tokens", 0)),
                "cost_per_resolved_doc_usd": float(
                    summary.get("cost_per_resolved_doc_usd") or 0.0
                ),
                "errors": float(errors),
            }
        )

        report = {
            "run_name": run_name,
            "timestamp": datetime.now().isoformat(),
            "summary": summary,
            "loinc_audit": audit,
            "errors": errors,
        }
        out_path = Path("runs") / f"{run_name}.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        mlflow.log_artifact(str(out_path))

    if load_db and mode == "agent" and extracted_for_db:
        store = ClinicalStore(settings.db_path)
        store.upsert_patient(
            PROFILE_PATIENT_ID,
            f"{patient_name} (MITRE Synthea)",
            notes="Historial longitudinal externo 2018-2026 convertido desde MITRE Synthea (LOINC/FHIR).",
        )
        inserted = 0
        for doc, out in extracted_for_db:
            rec = out.record.model_copy(update={"patient_name": patient_name})
            _, is_new = store.upsert_document(
                doc_id=doc.doc_id,
                filename=doc.filename,
                raw_text=doc.raw_text,
                record=rec,
                patient_id=PROFILE_PATIENT_ID,
                source_path=doc.source_path,
            )
            if is_new:
                inserted += 1
        if not store.list_appointments(patient_id=PROFILE_PATIENT_ID):
            store.add_appointment(
                AppointmentRecord(
                    datetime_iso="2026-12-10T10:30:00",
                    specialty="Cardiología",
                    physician="Dr. Seguimiento Synthea",
                    location="Massachusetts General Clinic",
                    notes="Revisar evolución de Glucemia, HbA1c y función renal (eGFR).",
                    status="pendiente",
                ),
                patient_id=PROFILE_PATIENT_ID,
            )
            store.add_appointment(
                AppointmentRecord(
                    datetime_iso="2026-12-22T09:00:00",
                    specialty="Clínica Médica",
                    physician="Dra. Control Metabólico",
                    location="Massachusetts General Clinic",
                    notes="Traer ficha pre-consulta y evolución 2018-2026.",
                    status="pendiente",
                ),
                patient_id=PROFILE_PATIENT_ID,
            )
        console.print(
            f"[bold green]✓ Perfil '{PROFILE_PATIENT_ID}' ({patient_name} - MITRE Synthea) "
            f"cargado en {settings.db_path} ({len(extracted_for_db)} docs, {inserted} nuevos).[/bold green]"
        )

    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark longitudinal MITRE Synthea en MLflow")
    parser.add_argument(
        "--synthea-dir", type=Path, default=Path("data/external/synthea/extracted")
    )
    parser.add_argument(
        "--vault-dir", type=Path, default=Path("data/runtime/vault/synthea_barreto")
    )
    parser.add_argument("--max-docs", type=int, default=18)
    parser.add_argument("--provider", type=str, default="google_genai")
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--tag", type=str, default="v0_before_loinc")
    parser.add_argument("--mode", choices=["baseline", "agent", "both"], default="both")
    parser.add_argument("--load-db", action="store_true")
    args = parser.parse_args()

    patient_name, gts = build_synthea_documents(
        synthea_dir=args.synthea_dir,
        vault_dir=args.vault_dir,
        max_docs=args.max_docs,
    )
    console.print(
        f"[green]Synthea preparado:[/green] Paciente={patient_name} | "
        f"{len(gts)} documentos longitudinales ({gts[0].expected.study_date} -> {gts[-1].expected.study_date}) | "
        f"{sum(len(g.expected.lab_results) for g in gts)} mediciones LOINC Ground Truth."
    )

    modes = ["baseline", "agent"] if args.mode == "both" else [args.mode]
    results = {}
    for m in modes:
        results[m] = run_benchmark(
            mode=m,
            tag=args.tag,
            provider=args.provider,
            model=args.model,
            gts=gts,
            patient_name=patient_name,
            load_db=args.load_db,
        )

    table = Table(title=f"Resumen MITRE Synthea ({args.tag})")
    table.add_column("Modo")
    table.add_column("Resolved")
    table.add_column("Weighted")
    table.add_column("Lab F1")
    table.add_column("Canon Match")
    table.add_column("Unit Match")
    table.add_column("Halluc.")
    for m, rep in results.items():
        s = rep["summary"]
        a = rep["loinc_audit"]
        table.add_row(
            m,
            f"{s.get('resolved_rate', 0):.1%}",
            f"{s.get('weighted_score_mean', 0):.4f}",
            f"{(s.get('lab_f1_mean') or 0):.4f}",
            f"{a['analyte_canonical_match_rate']:.1%}",
            f"{a['unit_exact_match_rate']:.1%}",
            f"{s.get('numeric_hallucination_rate', 0):.2%}",
        )
    console.print(table)
    for m, rep in results.items():
        console.print(
            f"[bold]Top analitos sin normalizar ({m}):[/bold]",
            rep["loinc_audit"]["top_unmatched_analytes"][:8],
        )
        console.print(
            f"[bold]Top unidades sin normalizar ({m}):[/bold]",
            rep["loinc_audit"]["top_unmatched_units"][:6],
        )


if __name__ == "__main__":
    main()
