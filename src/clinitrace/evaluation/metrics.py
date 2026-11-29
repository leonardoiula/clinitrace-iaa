"""Scoring function field-wise ponderada y agregación de métricas Software 3.0.

Implementa la evaluación de contrato input::type -> output::type para el benchmark
de CliniTrace, midiendo calidad ponderada, tasa de alucinación numérica,
grounding, tasa HITL y costo/tokens por documento resuelto.
"""

from __future__ import annotations

import math
from typing import Any

from pydantic import BaseModel

from clinitrace.normalization import canonicalize_analyte, canonicalize_unit, strip_accents
from clinitrace.schemas import (
    DocumentCategory,
    ExtractionOutput,
    GroundTruthDocument,
    LabResultItem,
)
from clinitrace.verifier import is_value_grounded


def _norm_str(s: str | None) -> str:
    if not s:
        return ""
    return strip_accents(s).lower().strip()


def _text_overlap_score(pred_list: list[str], exp_list: list[str]) -> float:
    if not exp_list:
        return 1.0 if not pred_list else 0.7
    if not pred_list:
        return 0.0
    pred_blob = _norm_str(" ".join(pred_list))
    hits = 0
    for expected in exp_list:
        tokens = [t for t in _norm_str(expected).split() if len(t) >= 4]
        if not tokens:
            continue
        matched = sum(1 for tok in tokens if tok in pred_blob)
        if (matched / len(tokens)) >= 0.5:
            hits += 1
    return hits / len(exp_list)


def _score_labs(
    pred_items: list[LabResultItem],
    exp_items: list[LabResultItem],
    raw_text: str,
) -> dict[str, float]:
    """Evalúa extracción de analitos: F1 de nombres canónicos, exactitud numérica y alucinación."""
    if not exp_items:
        hallucinated = len(pred_items)
        return {
            "lab_f1": 1.0 if not pred_items else 0.0,
            "numeric_accuracy": 1.0 if not pred_items else 0.0,
            "unit_accuracy": 1.0 if not pred_items else 0.0,
            "flag_accuracy": 1.0 if not pred_items else 0.0,
            "hallucinated_count": float(hallucinated),
            "predicted_count": float(len(pred_items)),
        }

    exp_map = {canonicalize_analyte(i.analyte_canonical or i.analyte_raw): i for i in exp_items}
    pred_map = {canonicalize_analyte(i.analyte_canonical or i.analyte_raw): i for i in pred_items}

    matched_keys = set(exp_map) & set(pred_map)
    precision = len(matched_keys) / len(pred_map) if pred_map else 0.0
    recall = len(matched_keys) / len(exp_map) if exp_map else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    num_hits = 0
    unit_hits = 0
    flag_hits = 0
    for key in matched_keys:
        e = exp_map[key]
        p = pred_map[key]
        if e.value is not None and p.value is not None and abs(e.value - p.value) <= 0.02:
            num_hits += 1
        elif e.value is None and _norm_str(e.value_text) == _norm_str(p.value_text):
            num_hits += 1
        if _norm_str(canonicalize_unit(e.unit)) == _norm_str(canonicalize_unit(p.unit)):
            unit_hits += 1
        if e.flag == p.flag:
            flag_hits += 1

    denom = len(exp_map)
    numeric_acc = num_hits / denom
    unit_acc = unit_hits / denom
    flag_acc = flag_hits / denom

    # Contar valores numéricos alucinados (no aparecen en el texto fuente)
    hallucinated = sum(
        1 for p in pred_items if not is_value_grounded(p.value, p.value_text, raw_text)
    )

    return {
        "lab_f1": round(f1, 4),
        "numeric_accuracy": round(numeric_acc, 4),
        "unit_accuracy": round(unit_acc, 4),
        "flag_accuracy": round(flag_acc, 4),
        "hallucinated_count": float(hallucinated),
        "predicted_count": float(len(pred_items)),
    }


class DocumentScore(BaseModel):
    doc_id: str
    category_expected: str
    category_predicted: str
    category_match: bool
    date_match: bool
    metadata_score: float
    core_content_score: float
    grounding_rate: float
    weighted_score: float
    resolved: bool
    lab_f1: float | None = None
    numeric_accuracy: float | None = None
    hallucinated_values: int = 0
    predicted_values: int = 0
    hitl_triggered: bool = False
    retries_used: int = 0
    latency_seconds: float = 0.0
    total_tokens: int = 0
    estimated_cost_usd: float = 0.0


def score_document(
    gt: GroundTruthDocument,
    output: ExtractionOutput,
    resolved_threshold: float = 0.85,
    narrative_judge_score: float | None = None,
) -> DocumentScore:
    """Calcula la scoring_function field-wise ponderada para un documento."""
    exp = gt.expected
    pred = output.record

    category_match = pred.category == exp.category
    date_match = (pred.study_date == exp.study_date)

    # Metadata contextual (provider, specialty, physician)
    meta_checks: list[float] = []
    for field_name in ("provider_name", "specialty", "ordering_physician"):
        e_val = getattr(exp, field_name)
        p_val = getattr(pred, field_name)
        if e_val is None:
            # Si el documento no lo traía y tampoco se corrió HITL, acertar es dejarlo None
            if output.hitl_applied:
                meta_checks.append(1.0 if p_val else 0.0)
            else:
                meta_checks.append(1.0 if not p_val else 0.0)
        else:
            meta_checks.append(1.0 if _norm_str(e_val) in _norm_str(p_val) or _norm_str(p_val) in _norm_str(e_val) and bool(p_val) else 0.0)
    metadata_score = sum(meta_checks) / len(meta_checks) if meta_checks else 1.0

    lab_f1: float | None = None
    numeric_acc: float | None = None
    hallucinated_values = 0
    predicted_values = 0

    if exp.category == DocumentCategory.LABORATORIO:
        lab_metrics = _score_labs(pred.lab_results, exp.lab_results, gt.raw_document.raw_text)
        lab_f1 = lab_metrics["lab_f1"]
        numeric_acc = lab_metrics["numeric_accuracy"]
        hallucinated_values = int(lab_metrics["hallucinated_count"])
        predicted_values = int(lab_metrics["predicted_count"])
        core_content_score = (
            0.30 * lab_metrics["lab_f1"]
            + 0.45 * lab_metrics["numeric_accuracy"]
            + 0.15 * lab_metrics["unit_accuracy"]
            + 0.10 * lab_metrics["flag_accuracy"]
        )
    elif exp.category in (DocumentCategory.IMAGEN_O_ESTUDIO, DocumentCategory.CONSULTA_MEDICA):
        if narrative_judge_score is not None:
            core_content_score = max(0.0, min(1.0, float(narrative_judge_score)))
        else:
            f_score = _text_overlap_score(pred.key_findings, exp.key_findings)
            fu_score = _text_overlap_score(pred.recommended_followups, exp.recommended_followups)
            core_content_score = 0.70 * f_score + 0.30 * fu_score
    elif exp.category == DocumentCategory.TURNO_O_ADMINISTRATIVO:
        appt_ok = (
            1.0
            if exp.appointment_datetime
            and pred.appointment_datetime
            and pred.appointment_datetime[:16] == exp.appointment_datetime[:16]
            else 0.0
        )
        core_content_score = appt_ok
    else:
        # Ruido / irrelevante: lo clave es no marcarlo como clínico relevante ni inventar labs
        core_content_score = 1.0 if (not pred.is_relevant_clinical and not pred.lab_results) else 0.0

    grounding = output.verification.grounding_rate

    # Ponderación final: contenido clínico crítico (45%) + categoría (15%) + grounding (15%) + metadata (15%) + fecha (10%)
    weighted_score = (
        0.45 * core_content_score
        + 0.15 * (1.0 if category_match else 0.0)
        + 0.15 * grounding
        + 0.15 * metadata_score
        + 0.10 * (1.0 if date_match else 0.0)
    )
    weighted_score = round(weighted_score, 4)

    resolved = (
        weighted_score >= resolved_threshold
        and category_match
        and hallucinated_values == 0
    )

    return DocumentScore(
        doc_id=gt.doc_id,
        category_expected=exp.category.value,
        category_predicted=pred.category.value,
        category_match=category_match,
        date_match=date_match,
        metadata_score=round(metadata_score, 4),
        core_content_score=round(core_content_score, 4),
        grounding_rate=round(grounding, 4),
        weighted_score=weighted_score,
        resolved=resolved,
        lab_f1=lab_f1,
        numeric_accuracy=numeric_acc,
        hallucinated_values=hallucinated_values,
        predicted_values=predicted_values,
        hitl_triggered=output.verification.needs_hitl,
        retries_used=output.retries_used,
        latency_seconds=round(output.latency_seconds, 4),
        total_tokens=output.input_tokens + output.output_tokens,
        estimated_cost_usd=output.estimated_cost_usd,
    )


def aggregate_scores(doc_scores: list[DocumentScore]) -> dict[str, Any]:
    """Agrega resultados del benchmark incluyendo tokens y costo por documento resuelto."""
    n = len(doc_scores)
    if n == 0:
        return {}

    resolved_count = sum(1 for s in doc_scores if s.resolved)
    total_tokens = sum(s.total_tokens for s in doc_scores)
    total_cost = sum(s.estimated_cost_usd for s in doc_scores)
    latencies = sorted(s.latency_seconds for s in doc_scores)
    p50_idx = min(n - 1, int(math.floor(0.50 * (n - 1))))
    p95_idx = min(n - 1, int(math.floor(0.95 * (n - 1))))

    lab_scores = [s for s in doc_scores if s.lab_f1 is not None]
    total_pred_vals = sum(s.predicted_values for s in doc_scores)
    total_halluc = sum(s.hallucinated_values for s in doc_scores)

    return {
        "n_docs": n,
        "weighted_score_mean": round(sum(s.weighted_score for s in doc_scores) / n, 4),
        "resolved_count": resolved_count,
        "resolved_rate": round(resolved_count / n, 4),
        "category_accuracy": round(sum(1 for s in doc_scores if s.category_match) / n, 4),
        "date_accuracy": round(sum(1 for s in doc_scores if s.date_match) / n, 4),
        "metadata_score_mean": round(sum(s.metadata_score for s in doc_scores) / n, 4),
        "lab_f1_mean": round(sum(s.lab_f1 or 0.0 for s in lab_scores) / len(lab_scores), 4)
        if lab_scores
        else None,
        "lab_numeric_accuracy_mean": round(
            sum(s.numeric_accuracy or 0.0 for s in lab_scores) / len(lab_scores), 4
        )
        if lab_scores
        else None,
        "hallucinated_values_total": total_halluc,
        "numeric_hallucination_rate": round(total_halluc / total_pred_vals, 4)
        if total_pred_vals > 0
        else 0.0,
        "grounding_rate_mean": round(sum(s.grounding_rate for s in doc_scores) / n, 4),
        "hitl_trigger_rate": round(sum(1 for s in doc_scores if s.hitl_triggered) / n, 4),
        "avg_retries": round(sum(s.retries_used for s in doc_scores) / n, 4),
        "latency_p50_s": round(latencies[p50_idx], 4),
        "latency_p95_s": round(latencies[p95_idx], 4),
        "total_tokens": total_tokens,
        "tokens_per_resolved_doc": round(total_tokens / resolved_count, 1)
        if resolved_count > 0
        else None,
        "total_cost_usd": round(total_cost, 6),
        "cost_per_resolved_doc_usd": round(total_cost / resolved_count, 6)
        if resolved_count > 0
        else None,
    }
