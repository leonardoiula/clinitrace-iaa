"""Genera un PDF navegable con el mapa completo de documentación, presentación y código de CliniTrace."""

from __future__ import annotations

from pathlib import Path
from urllib.parse import quote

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
OUT_PDF = ROOT / "docs" / "Mapa_Proyecto_CliniTrace.pdf"
GH_BASE = "https://github.com/leonardoiula/clinitrace-iaa/blob/main"

NAVY = colors.HexColor("#0F172A")
SLATE = colors.HexColor("#334155")
MUTED = colors.HexColor("#64748B")
TEAL = colors.HexColor("#0D9488")
BLUE = colors.HexColor("#2563EB")
BG_ROW = colors.HexColor("#F8FAFC")
BORDER = colors.HexColor("#CBD5E1")


def _file_uri(rel_path: str) -> str:
    abs_posix = (ROOT / rel_path).resolve().as_posix()
    return "file:///" + quote(abs_posix, safe="/:")


def _gh_uri(rel_path: str) -> str:
    return f"{GH_BASE}/{quote(rel_path, safe='/')}"


def _links_html(rel_path: str) -> str:
    local_url = _file_uri(rel_path)
    gh_url = _gh_uri(rel_path)
    return (
        f'<a href="{local_url}" color="#0D9488"><u>Local</u></a>'
        f' &nbsp;|&nbsp; '
        f'<a href="{gh_url}" color="#2563EB"><u>GitHub</u></a>'
    )


SECTIONS: list[tuple[str, str, list[tuple[str, str, str]]]] = [
    (
        "1. Presentación y Defensa Oral (empezar por acá)",
        "Material principal para entender el relato completo y preparar los 15 minutos + preguntas.",
        [
            (
                "INFORME_TECNICO_CLINITRACE.md",
                "docs/INFORME_TECNICO_CLINITRACE.md",
                "Informe técnico integral de lectura: visión, construcción paso a paso del agente y los 3 benchmarks.",
            ),
            (
                "Presentacion_TP_IAA_CliniTrace.pptx",
                "docs/Presentacion_TP_IAA_CliniTrace.pptx",
                "PowerPoint final de 10 slides con arquitectura visual y 2 gráficos reales de test.",
            ),
            (
                "presentacion_iaa_clinitrace.md",
                "docs/presentacion_iaa_clinitrace.md",
                "Guion completo slide por slide (15 minutos) alineado con la rúbrica de la cátedra.",
            ),
            (
                "guia_defensa_oral.md",
                "docs/guia_defensa_oral.md",
                "Pacing exacto + banco de 12 preguntas difíciles de los docentes con respuestas técnicas.",
            ),
            (
                "benchmark_test_quality.png",
                "docs/assets/benchmark_test_quality.png",
                "Gráfico 1: Resolución, Weighted Score y Fechas en split congelado test (40 docs).",
            ),
            (
                "benchmark_tradeoff_local_vs_api.png",
                "docs/assets/benchmark_tradeoff_local_vs_api.png",
                "Gráfico 2: Trade-off Local (RX 580) vs API Cloud + impacto marginal del HITL.",
            ),
        ],
    ),
    (
        "2. Documentación del Proyecto (Qué se hizo y Evidencia)",
        "Especificación formal, hipótesis medibles, antecedentes y resultados experimentales.",
        [
            (
                "README.md",
                "README.md",
                "Puerta de entrada del repositorio: instalación, comandos CLI, Streamlit y MLflow UI.",
            ),
            (
                "SPEC.md",
                "SPEC.md",
                "Fuente de verdad: problema, fuera de alcance, contratos, hipótesis H1/H2/H3 y sensores.",
            ),
            (
                "resultados_experimentos.md",
                "docs/resultados_experimentos.md",
                "Reporte experimental completo de test (40 docs), análisis de fallas y prueba real Gmail.",
            ),
            (
                "antecedentes.md",
                "docs/antecedentes.md",
                "Revisión de mercado (portales, Apple Health, Guava, chats) y literatura científica.",
            ),
            (
                "PROGRESS.md",
                "PROGRESS.md",
                "Estado actual de avance, comandos rápidos de arranque y pendientes opcionales.",
            ),
            (
                "CHANGELOG.md",
                "CHANGELOG.md",
                "Historial cronológico de versiones (0.1.0-alpha → 0.3.0).",
            ),
        ],
    ),
    (
        "3. Artefactos de Agentic Coding (Consigna IAA)",
        "Reglas, skills curadas y decisiones de arquitectura inmutables exigidas por la materia.",
        [
            (
                "AGENTS.md",
                "AGENTS.md",
                "Reglas cortas y estables para agentes: privacidad PHI, seguridad clínica y disciplina Soft 3.0.",
            ),
            (
                "ficha-preconsulta/SKILL.md",
                ".agents/skills/ficha-preconsulta/SKILL.md",
                "Skill curada por humanos (5 pasos + criterios de verificación), cargada on-demand.",
            ),
            (
                "ADR 0001 · Dataset Sintético",
                "docs/adr/0001-synthetic-clinical-dataset.md",
                "Por qué generador sintético evaluado + aislamiento estricto de PHI en data/private/.",
            ),
            (
                "ADR 0002 · LangGraph + Verificador + HITL",
                "docs/adr/0002-langgraph-deterministic-verifier-hitl.md",
                "Por qué grafo controlado con sensor de grounding, interrupt() e idempotencia SQLite.",
            ),
            (
                "ADR 0003 · Dual Gemini vs Ollama Local",
                "docs/adr/0003-local-ollama-vs-gemini-api.md",
                "Por qué combinar Gemini Free Tier (benchmark público) + Ollama local (privacidad real).",
            ),
        ],
    ),
    (
        "4. Mapa del Código Fuente (src/clinitrace/)",
        "Cómo funciona el sistema por dentro, módulo por módulo.",
        [
            (
                "schemas.py",
                "src/clinitrace/schemas.py",
                "Contratos Pydantic v2 (ClinicalDocumentRecord, LabResultItem, validadores defensivos).",
            ),
            (
                "ingestion_graph.py",
                "src/clinitrace/pipeline/ingestion_graph.py",
                "Flujo 1: StateGraph LangGraph (route → extract → verify loop ≤2 → interrupt HITL → SQLite).",
            ),
            (
                "baseline.py",
                "src/clinitrace/pipeline/baseline.py",
                "Alternativa simple (Y): prompt zero-shot en 1 sola llamada para contraste de H1.",
            ),
            (
                "verifier.py",
                "src/clinitrace/verifier.py",
                "Sensor determinista Soft 1.0: grounding literal de valores/citas, política HITL y guardrail.",
            ),
            (
                "normalization.py",
                "src/clinitrace/normalization.py",
                "Normalizador canónico bilingüe AR + LOINC/UCUM (TSH, eGFR, Urea, 10*3/uL, µ->u) y flags.",
            ),
            (
                "clinical_agent.py",
                "src/clinitrace/agent/clinical_agent.py",
                "Flujo 2: Agente Longitudinal ReAct en LangGraph con guardrail de salida y aviso legal.",
            ),
            (
                "tools.py",
                "src/clinitrace/agent/tools.py",
                "6 Tools patient-scoped Pydantic (búsqueda, evolución, alertas, agenda .ics, doc original, Skill).",
            ),
            (
                "synthetic.py",
                "src/clinitrace/data/synthetic.py",
                "Generador sintético argentino v2 (70 docs, 9 plantillas, 162 analitos) + auditoría.",
            ),
            (
                "pdf_loader.py & folder_scanner.py",
                "src/clinitrace/data/folder_scanner.py",
                "Lectura PDF página a página y escaneo por carpeta separando soportados vs .zip/.dcm/.jpg.",
            ),
            (
                "metrics.py, judge.py & runner.py",
                "src/clinitrace/evaluation/judge.py",
                "Scoring field-wise, LLM-as-a-Judge binario con cohen_kappa(), tokens/costo y runner MLflow.",
            ),
            (
                "llm.py",
                "src/clinitrace/llm.py",
                "Abstracción dual (Gemini + Ollama json_object), tenacity backoff y caché en disco.",
            ),
            (
                "storage.py",
                "src/clinitrace/storage.py",
                "Base clínica SQLite multi-paciente idempotente (sha256), vault original y exportación .ics.",
            ),
            (
                "ui/app.py & cli.py",
                "src/clinitrace/ui/app.py",
                "UI Streamlit (4 tabs: ingesta/carpeta, tabla+visor, calendario mensual, chat) y CLI Typer.",
            ),
            (
                "eval_meddocan_ood.py",
                "scripts/eval_meddocan_ood.py",
                "Benchmark OOD sobre 15 casos clínicos reales en español (bigbio/meddocan, 0% alucinaciones).",
            ),
            (
                "eval_synthea_longitudinal.py",
                "scripts/eval_synthea_longitudinal.py",
                "Benchmark OOD 10 años MITRE Synthea (18 docs, 144 labs LOINC, Lab F1 1.000, perfil en vivo).",
            ),
            (
                "eval_longitudinal_agent.py",
                "scripts/eval_longitudinal_agent.py",
                "Evaluación end-to-end del Flujo 2 (5/5 escenarios OK: sinónimos, Skill, .ics, guardrail + MLflow).",
            ),
        ],
    ),
]


def build_pdf() -> Path:
    OUT_PDF.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(
        str(OUT_PDF),
        pagesize=A4,
        leftMargin=1.5 * cm,
        rightMargin=1.5 * cm,
        topMargin=1.5 * cm,
        bottomMargin=1.5 * cm,
        title="Mapa Completo del Proyecto CliniTrace (TP IAA UBA 2026)",
        author="Leonardo Iula",
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "CustomTitle",
        parent=styles["Heading1"],
        fontName="Helvetica-Bold",
        fontSize=18,
        leading=22,
        textColor=NAVY,
        spaceAfter=4,
    )
    subtitle_style = ParagraphStyle(
        "CustomSub",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=9.5,
        leading=13,
        textColor=MUTED,
        spaceAfter=10,
    )
    sec_title_style = ParagraphStyle(
        "SecTitle",
        parent=styles["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=12.5,
        leading=16,
        textColor=TEAL,
        spaceBefore=10,
        spaceAfter=2,
    )
    sec_desc_style = ParagraphStyle(
        "SecDesc",
        parent=styles["Normal"],
        fontName="Helvetica-Oblique",
        fontSize=8.5,
        leading=11,
        textColor=MUTED,
        spaceAfter=6,
    )
    cell_bold = ParagraphStyle(
        "CellBold",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=8.3,
        leading=10.5,
        textColor=NAVY,
    )
    cell_text = ParagraphStyle(
        "CellText",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=8.2,
        leading=10.5,
        textColor=SLATE,
    )
    cell_link = ParagraphStyle(
        "CellLink",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=8.0,
        leading=10.5,
        alignment=1,
    )
    header_cell = ParagraphStyle(
        "HeaderCell",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=8.5,
        leading=10.5,
        textColor=colors.white,
    )

    story = []
    story.append(Paragraph("CliniTrace — Mapa Completo del Proyecto", title_style))
    story.append(
        Paragraph(
            "TP Integrador · Inteligencia Artificial Agéntica (UBA, 2026) &nbsp;|&nbsp; "
            'Repositorio: <a href="https://github.com/leonardoiula/clinitrace-iaa" color="#2563EB">'
            "<u>github.com/leonardoiula/clinitrace-iaa</u></a><br/>"
            "Guía navegable de documentación, presentación, artefactos Software 3.0 y código fuente. "
            "Cada fila incluye enlace <b>Local</b> (tu PC) y <b>GitHub</b> (siempre clickeable en cualquier visor).",
            subtitle_style,
        )
    )
    story.append(HRFlowable(width="100%", thickness=1.5, color=TEAL, spaceAfter=8))

    # Resumen compacto de resultados congelados
    summary_box = Table(
        [
            [
                Paragraph(
                    "<b>Resumen rápido de resultados en test congelado (40 docs · MLflow Tracing · 0% alucinación):</b><br/>"
                    "• <b>Baseline Gemini:</b> 85.0% resueltos (score 0.9437, fechas 77.5%) &nbsp;→&nbsp; "
                    "<b>Agente LangGraph Gemini:</b> 95.0% resueltos (score 0.9845, fechas 100.0%).<br/>"
                    "• <b>Agente + HITL:</b> metadata 100.0%, pendientes HITL 32.5% → 0.0% (+$0.000074/doc).<br/>"
                    "• <b>Agente Local Ollama (qwen2.5:7b · Radeon RX 580):</b> 94.9% resueltos sobre válidos "
                    "(score 0.9570, $0.00, 100% privado) — <b>supera al Baseline cloud</b>.<br/>"
                    "• <b>Validación Externa OOD (15 casos reales MEDDOCAN/BSC · MLflow):</b> Agente v3 extrae 88 analitos "
                    "(+29.4% vs 68 baseline), 100% hospital/médico y <b>0.0% alucinaciones</b> (vs 7.35% baseline; 2 retries).",
                    cell_text,
                )
            ]
        ],
        colWidths=[18.0 * cm],
    )
    summary_box.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F0FDFA")),
                ("BOX", (0, 0), (-1, -1), 0.8, TEAL),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
                ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story.append(summary_box)
    story.append(Spacer(1, 6))

    for sec_title, sec_desc, rows in SECTIONS:
        story.append(Paragraph(sec_title, sec_title_style))
        story.append(Paragraph(sec_desc, sec_desc_style))

        data = [
            [
                Paragraph("Archivo / Recurso", header_cell),
                Paragraph("Qué contiene / Para qué sirve", header_cell),
                Paragraph("Abrir", header_cell),
            ]
        ]
        for name, rel_path, desc in rows:
            data.append(
                [
                    Paragraph(f"{name}<br/><font color='#64748B' size='7'>{rel_path}</font>", cell_bold),
                    Paragraph(desc, cell_text),
                    Paragraph(_links_html(rel_path), cell_link),
                ]
            )

        tbl = Table(data, colWidths=[5.4 * cm, 9.7 * cm, 2.9 * cm], repeatRows=1)
        tbl.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), NAVY),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, BG_ROW]),
                    ("GRID", (0, 0), (-1, -1), 0.4, BORDER),
                    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                    ("LEFTPADDING", (0, 0), (-1, -1), 6),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                    ("TOPPADDING", (0, 0), (-1, -1), 4),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                ]
            )
        )
        story.append(tbl)
        story.append(Spacer(1, 6))

    story.append(
        Paragraph(
            "<i>Nota: Todos los archivos privados de pruebas reales con Gmail viven exclusivamente en "
            "<b>data/private/</b> (excluido por .gitignore) y nunca se suben a GitHub.</i>",
            sec_desc_style,
        )
    )

    doc.build(story)
    return OUT_PDF


if __name__ == "__main__":
    out = build_pdf()
    print(f"PDF generado correctamente: {out} ({out.stat().st_size} bytes)")
