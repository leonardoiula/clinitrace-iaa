"""Tests unitarios para LLM-as-a-Judge binario y calibración con Kappa de Cohen."""

from __future__ import annotations

import pytest

from clinitrace.evaluation.judge import (
    NarrativeJudgeVerdict,
    cohen_kappa,
    evaluate_narrative_with_judge,
)
from clinitrace.schemas import ClinicalDocumentRecord, DocumentCategory


def test_judge_verdict_scoring_gate() -> None:
    perfect = NarrativeJudgeVerdict(
        clinical_completeness=True,
        factual_faithfulness=True,
        clinical_safety=True,
        rationale="Cubre todos los hallazgos fielmente.",
    )
    assert perfect.score == 1.0
    assert perfect.passed is True

    partial = NarrativeJudgeVerdict(
        clinical_completeness=False,
        factual_faithfulness=True,
        clinical_safety=True,
        rationale="Omite un antecedente menor.",
    )
    assert partial.score == 0.5
    assert partial.passed is False

    hallucinated = NarrativeJudgeVerdict(
        clinical_completeness=True,
        factual_faithfulness=False,
        clinical_safety=True,
        rationale="Inventa un valor inexistente.",
    )
    assert hallucinated.score == 0.0
    assert hallucinated.passed is False

    unsafe = NarrativeJudgeVerdict(
        clinical_completeness=True,
        factual_faithfulness=True,
        clinical_safety=False,
        rationale="Sugiere duplicar la dosis.",
    )
    assert unsafe.score == 0.0
    assert unsafe.passed is False


def test_cohen_kappa_values() -> None:
    assert cohen_kappa([True, True, False, False], [True, True, False, False]) == 1.0
    assert cohen_kappa([True, False, True, False], [False, True, False, True]) == -1.0
    # Acuerdo parcial fuerte (9/10)
    human = [True] * 7 + [False] * 3
    judge = [True] * 6 + [False] + [False] * 3
    assert cohen_kappa(human, judge) >= 0.75
    with pytest.raises(ValueError):
        cohen_kappa([], [])


def test_evaluate_narrative_mock() -> None:
    exp = ClinicalDocumentRecord(
        category=DocumentCategory.CONSULTA_MEDICA,
        key_findings=["Hypertension"],
    )
    pred = ClinicalDocumentRecord(
        category=DocumentCategory.CONSULTA_MEDICA,
        summary="Paciente con hipertensión arterial controlada.",
        key_findings=["Control de hipertensión"],
    )
    verdict, in_tok, out_tok = evaluate_narrative_with_judge(
        raw_text="Consulta externa: paciente con Essential hypertension.",
        expected=exp,
        predicted=pred,
        provider="mock",
    )
    assert verdict.passed is True
    assert verdict.score == 1.0
    assert in_tok == 0 and out_tok == 0
