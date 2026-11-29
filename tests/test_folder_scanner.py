"""Tests del escáner de carpetas locales (procesables vs archivos no procesables)."""

from __future__ import annotations

from pathlib import Path

from clinitrace.data.folder_scanner import scan_clinical_folder


def test_folder_scanner_separates_processable_and_unsupported(tmp_path: Path) -> None:
    (tmp_path / "lab_tiroides.pdf").write_bytes(b"%PDF-1.4 fake")
    (tmp_path / "consulta_clinica.txt").write_text("Evolución médica", encoding="utf-8")
    (tmp_path / "imagenes_rmn.zip").write_bytes(b"PK\x03\x04")
    (tmp_path / "placa_torax.dcm").write_bytes(b"DICM")
    (tmp_path / "receta_foto.jpg").write_bytes(b"\xff\xd8\xff")
    (tmp_path / ".hidden_file").write_text("ignore", encoding="utf-8")

    result = scan_clinical_folder(tmp_path, recursive=False)

    proc_names = [f.filename for f in result.processable]
    unsup_names = [f.filename for f in result.unsupported]

    assert proc_names == ["consulta_clinica.txt", "lab_tiroides.pdf"]
    assert unsup_names == ["imagenes_rmn.zip", "placa_torax.dcm", "receta_foto.jpg"]
    zip_item = next(f for f in result.unsupported if f.filename == "imagenes_rmn.zip")
    assert "comprimido" in zip_item.reason.lower()
