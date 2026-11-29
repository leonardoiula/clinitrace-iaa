"""Escáner de carpetas locales para ingesta en lote y registro de archivos no procesables."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

from pydantic import BaseModel

SUPPORTED_TEXT_EXTENSIONS = {".pdf", ".txt", ".md", ".eml"}

UNSUPPORTED_REASONS: dict[str, str] = {
    ".zip": "Archivo comprimido (ej. paquete de imágenes médicas) — no procesado por LLM",
    ".rar": "Archivo comprimido — no procesado por LLM",
    ".7z": "Archivo comprimido — no procesado por LLM",
    ".dcm": "Imagen médica DICOM cruda — fuera de alcance textual",
    ".jpg": "Imagen sin OCR — fuera de alcance textual",
    ".jpeg": "Imagen sin OCR — fuera de alcance textual",
    ".png": "Imagen sin OCR — fuera de alcance textual",
    ".webp": "Imagen sin OCR — fuera de alcance textual",
    ".mp4": "Video diagnóstico — fuera de alcance textual",
    ".avi": "Video diagnóstico — fuera de alcance textual",
}


class ScannedFile(BaseModel):
    filename: str
    path: str
    extension: str
    size_kb: float
    modified_date: str
    processable: bool
    reason: str


class FolderScanResult(BaseModel):
    folder: str
    processable: list[ScannedFile]
    unsupported: list[ScannedFile]


def scan_clinical_folder(folder: Path, recursive: bool = False) -> FolderScanResult:
    """Escanea una carpeta local separando documentos procesables de adjuntos no procesables."""
    root = Path(folder).expanduser().resolve()
    if not root.exists() or not root.is_dir():
        raise FileNotFoundError(f"La carpeta no existe o no es un directorio válido: {root}")

    iterator = root.rglob("*") if recursive else root.iterdir()
    processable: list[ScannedFile] = []
    unsupported: list[ScannedFile] = []

    for item in sorted(iterator):
        if not item.is_file() or item.name.startswith("."):
            continue
        ext = item.suffix.lower()
        stat = item.stat()
        size_kb = round(stat.st_size / 1024, 1)
        mod_date = datetime.fromtimestamp(stat.st_mtime).strftime("%Y-%m-%d")
        if ext in SUPPORTED_TEXT_EXTENSIONS:
            processable.append(
                ScannedFile(
                    filename=item.name,
                    path=str(item),
                    extension=ext,
                    size_kb=size_kb,
                    modified_date=mod_date,
                    processable=True,
                    reason="Texto/PDF compatible con grafo de extracción",
                )
            )
        else:
            reason = UNSUPPORTED_REASONS.get(
                ext, f"Formato '{ext or 'sin extensión'}' no soportado para extracción textual"
            )
            unsupported.append(
                ScannedFile(
                    filename=item.name,
                    path=str(item),
                    extension=ext or "(sin ext)",
                    size_kb=size_kb,
                    modified_date=mod_date,
                    processable=False,
                    reason=reason,
                )
            )

    return FolderScanResult(
        folder=str(root),
        processable=processable,
        unsupported=unsupported,
    )
