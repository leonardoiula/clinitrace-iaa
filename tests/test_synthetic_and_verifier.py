"""Tests unitarios para generador sintético, normalización y verificador determinista."""

from __future__ import annotations

from pathlib import Path

from clinitrace.data.synthetic import audit_dataset, generate_and_save_dataset, load_split
from clinitrace.normalization import canonicalize_analyte, canonicalize_unit, compute_lab_flag
from clinitrace.schemas import DocumentCategory, LabFlag
from clinitrace.verifier import (
    check_clinical_safety_guardrail,
    normalize_record_in_place,
    verify_clinical_record,
)


def test_canonical_normalization() -> None:
    assert canonicalize_analyte("Tirotrofina Ultrasensible") == "TSH"
    assert canonicalize_analyte("Tiroxina Libre (FT4)") == "T4 Libre"
    assert canonicalize_analyte("Hemoglobina Glicosilada A1c") == "HbA1c"
    assert canonicalize_analyte("25-OH Vitamina D") == "Vitamina D"
    assert canonicalize_unit("uui/ml") == "uUI/mL"
    assert canonicalize_unit("ng/dl") == "ng/dL"
    assert compute_lab_flag(6.8, 0.4, 4.0) == LabFlag.ALTO
    assert compute_lab_flag(0.2, 0.4, 4.0) == LabFlag.BAJO
    assert compute_lab_flag(2.1, 0.4, 4.0) == LabFlag.NORMAL


def test_synthetic_generator_and_ground_truth_verification(tmp_path: Path) -> None:
    report = generate_and_save_dataset(output_dir=tmp_path, seed=42, render_pdfs=False)
    assert report["total_docs"] == 70
    assert report["splits"] == {"dev": 30, "test": 40}
    assert report["dev_test_exact_overlap"] == 0
    assert report["abnormal_lab_analytes"] > 0

    docs = load_split(tmp_path, "dev") + load_split(tmp_path, "test")
    assert len(docs) == 70
    assert audit_dataset(docs)["dev_test_exact_overlap"] == 0

    # Todos los Ground Truth generados deben pasar verificación determinista con grounding 1.0
    for gt in docs:
        normalized = normalize_record_in_place(gt.expected)
        ver = verify_clinical_record(normalized, gt.raw_document.raw_text)
        assert ver.passed, f"Falló verificación en {gt.doc_id}: {ver.issues}"
        assert ver.grounding_rate == 1.0


def test_verifier_catches_numeric_hallucination(tmp_path: Path) -> None:
    generate_and_save_dataset(output_dir=tmp_path, seed=42, render_pdfs=False)
    dev_docs = load_split(tmp_path, "dev")
    lab_doc = next(d for d in dev_docs if d.expected.category == DocumentCategory.LABORATORIO)

    # Inyectar un valor alucinado que no existe en el documento
    corrupted = lab_doc.expected.model_copy(deep=True)
    corrupted.lab_results[0].value = 999.99
    corrupted.lab_results[0].value_text = "999.99"

    ver = verify_clinical_record(corrupted, lab_doc.raw_document.raw_text)
    assert not ver.passed
    assert ver.grounding_rate < 1.0
    assert any("Posible alucinación" in i.message for i in ver.issues)


def test_clinical_safety_guardrail() -> None:
    violations = check_clinical_safety_guardrail(
        "Usted tiene hipotiroidismo y debe tomar levotiroxina 50 mcg.",
        raw_text="TSH: 6,80 uUI/mL",
    )
    assert len(violations) >= 2

    safe = check_clinical_safety_guardrail(
        "El laboratorio reporta TSH 6,80 uUI/mL, por encima del rango de referencia (0,40-4,00).",
        raw_text="TSH: 6,80 uUI/mL",
    )
    assert safe == []


def test_confidence_percentage_scale_normalization() -> None:
    from clinitrace.schemas import ClinicalDocumentRecord, LabResultItem

    item = LabResultItem(
        analyte_raw="TSH",
        analyte_canonical="TSH",
        value=2.5,
        value_text="2.5",
        source_quote="TSH: 2.5",
        confidence=95,
    )
    rec = ClinicalDocumentRecord(
        category=DocumentCategory.LABORATORIO,
        overall_confidence=100,
        lab_results=[item],
    )
    assert item.confidence == 0.95
    assert rec.overall_confidence == 1.0
