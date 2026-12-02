"""Genera un PDF ejecutivo con la Hoja de Ruta de Evolución y Productización de CliniTrace."""

from __future__ import annotations

from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (
    HRFlowable,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

ROOT = Path(__file__).resolve().parents[1]
OUT_PDF = ROOT / "docs" / "Roadmap_Evolucion_Producto_CliniTrace.pdf"
GH_REPO = "https://github.com/leonardoiula/clinitrace-iaa"

NAVY = colors.HexColor("#0F172A")
SLATE = colors.HexColor("#334155")
MUTED = colors.HexColor("#64748B")
TEAL = colors.HexColor("#0D9488")
BG_ROW = colors.HexColor("#F8FAFC")
BG_TEAL = colors.HexColor("#F0FDFA")
BORDER = colors.HexColor("#CBD5E1")


def build_pdf() -> Path:
    OUT_PDF.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(
        str(OUT_PDF),
        pagesize=A4,
        leftMargin=1.6 * cm,
        rightMargin=1.6 * cm,
        topMargin=1.5 * cm,
        bottomMargin=1.5 * cm,
        title="CliniTrace — Evolución hacia un Producto Accesible y Seguro",
        author="Leonardo Iula",
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "Title",
        parent=styles["Heading1"],
        fontName="Helvetica-Bold",
        fontSize=17.5,
        leading=21.5,
        textColor=NAVY,
        spaceAfter=4,
    )
    subtitle_style = ParagraphStyle(
        "Sub",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=9.2,
        leading=13,
        textColor=MUTED,
        spaceAfter=8,
    )
    sec_style = ParagraphStyle(
        "Sec",
        parent=styles["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=12.0,
        leading=15.5,
        textColor=TEAL,
        spaceBefore=10,
        spaceAfter=4,
    )
    body_style = ParagraphStyle(
        "Body",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=9.0,
        leading=12.8,
        textColor=SLATE,
        spaceAfter=5,
    )
    cell_bold = ParagraphStyle(
        "CellBold",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=8.4,
        leading=11.0,
        textColor=NAVY,
    )
    cell_text = ParagraphStyle(
        "CellText",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=8.4,
        leading=11.0,
        textColor=SLATE,
    )
    header_cell = ParagraphStyle(
        "HeaderCell",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=8.6,
        leading=11.0,
        textColor=colors.white,
    )
    footer_style = ParagraphStyle(
        "Footer",
        parent=styles["Normal"],
        fontName="Helvetica-Oblique",
        fontSize=8.2,
        leading=11,
        textColor=MUTED,
    )

    story = []
    story.append(Paragraph("CliniTrace — Hoja de Ruta hacia un Producto Real", title_style))
    story.append(
        Paragraph(
            "<b>Evolución, Accesibilidad, Seguridad y Escalado</b> &nbsp;|&nbsp; "
            "TP Integrador · Inteligencia Artificial Agéntica (UBA, 2026) · Leonardo Iula<br/>"
            f'Repositorio público: <a href="{GH_REPO}" color="#2563EB"><u>github.com/leonardoiula/clinitrace-iaa</u></a>',
            subtitle_style,
        )
    )
    story.append(HRFlowable(width="100%", thickness=1.5, color=TEAL, spaceAfter=8))

    story.append(
        Paragraph(
            "Hoy CliniTrace es un sistema funcional y replicable para perfiles técnicos (Python/Docker). "
            "Para evolucionarlo hacia una herramienta que <b>cualquier paciente o familiar sin conocimientos "
            "técnicos</b> pueda instalar y utilizar de forma cotidiana y segura, la hoja de ruta se organiza "
            "en <b>cuatro ejes estratégicos</b>:",
            body_style,
        )
    )

    # 1. Accesibilidad y distribución
    story.append(Paragraph("1. Distribución y Accesibilidad (de Repositorio a App Usable)", sec_style))
    dist_tbl = Table(
        [
            [
                Paragraph("Modelo de Distribución", header_cell),
                Paragraph("Cómo funciona para el usuario final", header_cell),
                Paragraph("Trade-off clave", header_cell),
            ],
            [
                Paragraph("Camino A · App de Escritorio Local-First (Recomendado)", cell_bold),
                Paragraph(
                    "Instalador de 1 clic (Tauri/Electron + backend empaquetado) para Windows/macOS. "
                    "Un asistente visual inicial reemplaza al archivo .env: detecta RAM/GPU y ofrece "
                    "(1) modo 100% local con Ollama integrado (modelo 3B/7B/14B según hardware) o "
                    "(2) modo BYOK (Bring Your Own Key) pegando una API key en Configuración.",
                    cell_text,
                ),
                Paragraph(
                    "Máxima privacidad PHI y costo marginal $0. Requiere instalar en PC/notebook.",
                    cell_text,
                ),
            ],
            [
                Paragraph("Camino B · Web App / SaaS en la Nube (Acceso Móvil)", cell_bold),
                Paragraph(
                    "Migración de SQLite a PostgreSQL multi-tenant con Row-Level Security (RLS), "
                    "autenticación moderna (OAuth2/passkeys) y bóveda de PDFs en buckets cifrados "
                    "(S3/GCS). Inferencia mediante APIs con Zero Data Retention (ZDR) como Vertex AI, "
                    "AWS Bedrock o Azure OpenAI.",
                    cell_text,
                ),
                Paragraph(
                    "Cero instalación y acceso desde el celular. Implica costos operativos y contratos ZDR/BAA.",
                    cell_text,
                ),
            ],
        ],
        colWidths=[4.2 * cm, 9.5 * cm, 4.1 * cm],
    )
    dist_tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), NAVY),
                ("BACKGROUND", (0, 2), (-1, 2), BG_ROW),
                ("GRID", (0, 0), (-1, -1), 0.4, BORDER),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    story.append(dist_tbl)

    # 2. Evolución técnica
    story.append(Paragraph("2. Evolución Técnica del Motor (4 Mejoras de Alto Impacto)", sec_style))
    story.append(
        Paragraph(
            "• <b>OCR + Visión (VLM) para PDFs escaneados y fotos:</b> hoy <font face='Courier'>pypdf</font> "
            "solo lee PDFs con capa de texto digital. Incorporar <b>Docling / PaddleOCR</b> o un modelo "
            "visual local (<i>Qwen2.5-VL</i>) antes del Flujo 1 habilita procesar fotos tomadas con el celular "
            "a órdenes manuscritas o estudios impresos.",
            body_style,
        )
    )
    story.append(
        Paragraph(
            "• <b>Ingesta pasiva sin fricción (Gmail / Drive):</b> conectores opcionales por OAuth local "
            "para monitorear la casilla o una carpeta sincronizada, aprovechando el nodo "
            "<font face='Courier'>parse_and_route</font> que ya demostró filtrar el <b>80% de correos "
            "administrativos/ruido</b> en bandeja real, más sincronización directa con Google Calendar.",
            body_style,
        )
    )
    story.append(
        Paragraph(
            "• <b>Escalabilidad local con Map-Reduce (<font face='Courier'>Send()</font> en LangGraph):</b> "
            "dividir protocolos largos (6+ páginas) en chunks o páginas paralelas para reducir la latencia "
            "en hardware modesto (RX 580 / 8 GB VRAM) y evitar truncamientos de ventana de contexto.",
            body_style,
        )
    )
    story.append(
        Paragraph(
            "• <b>Interoperabilidad HL7 FHIR + Ficha Pre-Consulta compartible:</b> aprovechar la normalización "
            "bilingüe LOINC/UCUM ya implementada para importar/exportar bundles <b>HL7 FHIR JSON</b> y "
            "generar la Ficha Pre-Consulta en <b>PDF imprimible o compartible por código QR</b> en consultorio.",
            body_style,
        )
    )

    # 3. Seguridad, privacidad y marco regulatorio
    story.append(Paragraph("3. Seguridad, Privacidad y Marco Regulatorio en Salud", sec_style))
    sec_box = Table(
        [
            [
                Paragraph(
                    "• <b>Cifrado en reposo:</b> migrar SQLite a <b>SQLCipher</b> y cifrar el "
                    "<i>vault</i> de archivos originales (<font face='Courier'>data/runtime/vault/</font>) "
                    "con contraseña o llave del dispositivo.<br/>"
                    "• <b>Tolerancia cero a alucinaciones persistidas:</b> en producción, bloquear "
                    "automáticamente el guardado de cualquier analito con <font face='Courier'>val_ok=False</font> "
                    "hasta aprobación explícita vía HITL.<br/>"
                    "• <b>Cumplimiento normativo:</b> adecuación a la <b>Ley 25.326</b> de Protección de "
                    "Datos Personales en Argentina (datos sensibles de salud) / HIPAA a escala internacional, "
                    "con consentimiento informado explícito.<br/>"
                    "• <b>Frontera regulatoria clara:</b> mantener el límite estricto de <b>no diagnosticar ni "
                    "prescribir</b>, conservando la categoría de herramienta de organización personal y "
                    "evitando encuadrar como dispositivo médico de alto riesgo (SaMD — ANMAT/FDA).",
                    cell_text,
                )
            ]
        ],
        colWidths=[17.8 * cm],
    )
    sec_box.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), BG_TEAL),
                ("BOX", (0, 0), (-1, -1), 0.8, TEAL),
                ("LEFTPADDING", (0, 0), (-1, -1), 9),
                ("RIGHTPADDING", (0, 0), (-1, -1), 9),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story.append(sec_box)

    # 4. Hoja de ruta en 3 fases
    story.append(Paragraph("4. Hoja de Ruta Pragmática en 3 Etapas", sec_style))
    road_tbl = Table(
        [
            [
                Paragraph("Etapa", header_cell),
                Paragraph("Horizonte", header_cell),
                Paragraph("Entregables Concretos y Validación", header_cell),
            ],
            [
                Paragraph("Fase 1 · Open-Source Usable", cell_bold),
                Paragraph("1 mes", cell_bold),
                Paragraph(
                    "Despliegue en 1 comando (docker compose up), pantalla visual de Settings "
                    "(sin editar .env), OCR básico para PDFs escaneados y exportación directa de la "
                    "Ficha Pre-Consulta a PDF.",
                    cell_text,
                ),
            ],
            [
                Paragraph("Fase 2 · Beta Cerrada con Usuarios Reales", cell_bold),
                Paragraph("2–3 meses", cell_bold),
                Paragraph(
                    "App de escritorio 1-click, cifrado SQLCipher, conector opcional a Gmail, "
                    "calibración humana de LLM-as-a-Judge (cohen_kappa con juez cross-family) y "
                    "piloto de usabilidad con pacientes crónicos y médicos reales.",
                    cell_text,
                ),
            ],
            [
                Paragraph("Fase 3 · Escala y Ecosistema Clínico", cell_bold),
                Paragraph("6+ meses", cell_bold),
                Paragraph(
                    "App móvil (captura de estudios por foto en consultorio), opción cloud cifrada "
                    "con Zero Data Retention (ZDR) e interoperabilidad bidireccional HL7 FHIR con "
                    "portales de salud y laboratorios.",
                    cell_text,
                ),
            ],
        ],
        colWidths=[4.2 * cm, 2.3 * cm, 11.3 * cm],
    )
    road_tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), NAVY),
                ("BACKGROUND", (0, 2), (-1, 2), BG_ROW),
                ("GRID", (0, 0), (-1, -1), 0.4, BORDER),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    story.append(road_tbl)

    story.append(Spacer(1, 10))
    story.append(HRFlowable(width="100%", thickness=0.6, color=BORDER, spaceAfter=4))
    story.append(
        Paragraph(
            "Documento complementario de visión y próximos pasos — CliniTrace v0.5.2 (TP Integrador IA Agéntica, UBA 2026).",
            footer_style,
        )
    )

    doc.build(story)
    return OUT_PDF


if __name__ == "__main__":
    out = build_pdf()
    print(f"PDF de Roadmap generado: {out} ({out.stat().st_size} bytes)")
