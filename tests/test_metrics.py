"""Tests de la scoring_function field-wise ponderada y métricas agregadas."""

from __future__ import annotations

from pathlib import Path

from clinitrace.data.synthetic import generate_and_save_dataset, load_split
from clinitrace.evaluation.metrics import aggregate_scores, score_document
from clinitrace.schemas import DocumentCategory, ExtractionOutput
from clinitrace.verifier import verify_clinical_record


def test_perfect_prediction_scores_one(tmp_path: Path) -> None:
    generate_and_save_dataset(output_dir=tmp_path, seed=42, render_pdfs=False)
    dev_docs = load_split(tmp_path, "dev")

    scores = []
    for gt in dev_docs:
        ver = verify_clinical_record(gt.expected, gt.raw_document.raw_text)
        out = ExtractionOutput(
            doc_id=gt.doc_id,
            document_hash="abc",
            record=gt.expected,
            verification=ver,
            input_tokens=500,
            output_tokens=200,
            latency_seconds=0.5,
            estimated_cost_usd=0.0005,
        )
        sc = score_document(gt, out)
        assert sc.weighted_score == 1.0
        assert sc.resolved
        scores.append(sc)

    summary = aggregate_scores(scores)
    assert summary["weighted_score_mean"] == 1.0
    assert summary["resolved_rate"] == 1.0
    assert summary["numeric_hallucination_rate"] == 0.0
    assert summary["tokens_per_resolved_doc"] == 700.0


def test_hallucinated_lab_fails_resolution(tmp_path: Path) -> None:
    generate_and_save_dataset(output_dir=tmp_path, seed=42, render_pdfs=False)
    dev_docs = load_split(tmp_path, "dev")
    lab_gt = next(d for d in dev_docs if d.expected.category == DocumentCategory.LABORATORIO)

    bad = lab_gt.expected.model_copy(deep=True)
    bad.lab_results[0].value = 9999.0
    bad.lab_results[0].value_text = "9999.0"

    ver = verify_clinical_record(bad, lab_gt.raw_document.raw_text)
    out = ExtractionOutput(
        doc_id=lab_gt.doc_id,
        document_hash="abc",
        record=bad,
        verification=ver,
    )
    sc = score_document(lab_gt, out)
    assert sc.hallucinated_values == 1
    assert not sc.resolved
    assert sc.weighted_score < 1.0
