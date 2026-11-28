"""Lectura de documentos crudos desde archivos locales (.pdf, .txt, .md, .eml)."""

from __future__ import annotations

from pathlib import Path

from clinitrace.schemas import RawDocument


def extract_text_from_pdf(pdf_path: Path) -> str:
    """Extrae texto de un PDF utilizando pypdf página por página."""
    from pypdf import PdfReader

    reader = PdfReader(str(pdf_path))
    pages = [(page.extract_text() or "").strip() for page in reader.pages]
    return "\n\n".join(p for p in pages if p)


def load_raw_document(file_path: Path, doc_id: str | None = None) -> RawDocument:
    """Carga un archivo PDF o texto plano en el contrato RawDocument."""
    path = Path(file_path)
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        raw_text = extract_text_from_pdf(path)
        channel = "pdf"
    else:
        raw_text = path.read_text(encoding="utf-8", errors="replace")
        channel = "email_text"

    return RawDocument(
        doc_id=doc_id or path.stem,
        filename=path.name,
        raw_text=raw_text,
        source_channel=channel,  # type: ignore[arg-type]
    )
