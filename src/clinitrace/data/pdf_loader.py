"""Lectura de documentos crudos desde archivos locales (.pdf, .txt, .md, .eml)."""

from __future__ import annotations

from pathlib import Path

from clinitrace.schemas import RawDocument


def extract_pages_from_pdf(pdf_path: Path) -> list[str]:
    """Extrae texto de un PDF devolviendo una lista de páginas no vacías."""
    from pypdf import PdfReader

    reader = PdfReader(str(pdf_path))
    return [(page.extract_text() or "").strip() for page in reader.pages if (page.extract_text() or "").strip()]


def extract_text_from_pdf(pdf_path: Path) -> str:
    """Extrae texto de un PDF utilizando pypdf página por página."""
    return "\n\n".join(extract_pages_from_pdf(pdf_path))


def load_raw_document_pages(pdf_path: Path, doc_id_prefix: str | None = None) -> list[RawDocument]:
    """Divide un PDF multipágina largo en documentos por página (ideal para modelos locales 7B)."""
    path = Path(pdf_path)
    prefix = doc_id_prefix or path.stem
    pages = extract_pages_from_pdf(path)
    return [
        RawDocument(
            doc_id=f"{prefix}_p{idx}",
            filename=f"{path.stem}_p{idx}{path.suffix}",
            raw_text=page_text,
            source_channel="pdf",
        )
        for idx, page_text in enumerate(pages, start=1)
    ]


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
        source_path=str(path.resolve()),
    )
