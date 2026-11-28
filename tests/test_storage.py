"""Tests de persistencia idempotente en SQLite, series longitudinales y exportación .ics."""

from __future__ import annotations

from pathlib import Path

from clinitrace.data.synthetic import generate_and_save_dataset, load_split
from clinitrace.schemas import AppointmentRecord, DocumentCategory
from clinitrace.storage import ClinicalStore


def test_idempotent_upsert_and_queries(tmp_path: Path) -> None:
    ds_dir = tmp_path / "ds"
    generate_and_save_dataset(output_dir=ds_dir, seed=42, render_pdfs=False)
    dev_docs = load_split(ds_dir, "dev")

    store = ClinicalStore(tmp_path / "test.db")
    lab_doc = next(d for d in dev_docs if d.expected.category == DocumentCategory.LABORATORIO)

    id1, created1 = store.upsert_document(
        doc_id=lab_doc.doc_id,
        filename=lab_doc.raw_document.filename,
        raw_text=lab_doc.raw_document.raw_text,
        record=lab_doc.expected,
    )
    id2, created2 = store.upsert_document(
        doc_id="otro_id_duplicado",
        filename=lab_doc.raw_document.filename,
        raw_text=lab_doc.raw_document.raw_text,
        record=lab_doc.expected,
    )

    assert created1 is True
    assert created2 is False
    assert id1 == id2
    assert len(store.search_documents()) == 1

    first_analyte = lab_doc.expected.lab_results[0].analyte_canonical
    series = store.get_biomarker_series(first_analyte)
    assert len(series) == 1
    assert series[0]["analyte_canonical"] == first_analyte


def test_appointments_and_ics_export(tmp_path: Path) -> None:
    store = ClinicalStore(tmp_path / "test.db")
    appt_id = store.add_appointment(
        AppointmentRecord(
            datetime_iso="2026-12-10T10:30:00",
            specialty="Endocrinología",
            physician="Dra. Carolina Gómez",
            location="Consultorio Integral Belgrano",
            notes="Llevar perfil tiroideo y ecografía.",
        )
    )
    # Re-agregar mismo turno debe ser idempotente
    appt_id_2 = store.add_appointment(
        AppointmentRecord(
            datetime_iso="2026-12-10T10:30:00",
            specialty="Endocrinología",
            physician="Dra. Carolina Gómez",
        )
    )
    assert appt_id == appt_id_2
    assert len(store.list_appointments()) == 1

    ics_path = store.export_appointments_ics(tmp_path / "turnos.ics")
    ics_text = ics_path.read_text(encoding="utf-8")
    assert "BEGIN:VCALENDAR" in ics_text
    assert "Turno Endocrinología - Dra. Carolina Gómez" in ics_text
