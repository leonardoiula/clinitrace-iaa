"""Genera un PDF ejecutivo para adjuntar en el email de entrega a los docentes (solo links GitHub)."""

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
OUT_PDF = ROOT / "docs" / "Resumen_Ejecutivo_CliniTrace_Docentes.pdf"
GH_BASE = "https://github.com/leonardoiula/clinitrace-iaa/blob/main"
GH_REPO = "https://github.com/leonardoiula/clinitrace-iaa"

NAVY = colors.HexColor("#0F172A")
SLATE = colors.HexColor("#334155")
MUTED = colors.HexColor("#64748B")
TEAL = colors.HexColor("#0D9488")
BLUE = colors.HexColor("#2563EB")
BG_ROW = colors.HexColor("#F8FAFC")
BG_TEAL = colors.HexColor("#F0FDFA")
BORDER = colors.HexColor("#CBD5E1")


def _gh_uri(rel_path: str) -> str:
    return f"{GH_BASE}/{quote(rel_path, safe='/')}"


def _gh_link_html(rel_path: str) -> str:
    gh_url = _gh_uri(rel_path)
    return f'<a href="{gh_url}" color="#2563EB"><u>Ver en GitHub</u></a>'


SECTIONS: list[tuple[str, str, list[tuple[str, str, str]]]] = [
    (
        "2. Presentación, Informes y Evidencia Experimental",
        "Material principal de lectura, slides de exposición (12 slides) y reportes de los 4 benchmarks en MLflow.",
        [
            (
                "README.md",
                "README.md",
                "Puerta de entrada del repositorio: instalación, comandos CLI, Streamlit, MLflow UI y resumen de resultados.",
            ),
            (
                "Presentacion_TP_IAA_CliniTrace.pptx",
                "docs/Presentacion_TP_IAA_CliniTrace.pptx",
                "Presentación final (12 slides) con diagramas de Flujo 1 y Flujo 2, 6 Tools, Skill, 4 benchmarks y 2 gráficos.",
            ),
            (
                "GUIA_ESTADO_ACTUAL_CLINITRACE.md",
                "docs/GUIA_ESTADO_ACTUAL_CLINITRACE.md",
                "Guía ejecutiva todo-en-uno: estado final v0.5.2, tabla de benchmarks, conclusiones y espacios de mejora.",
            ),
            (
                "INFORME_TECNICO_CLINITRACE.md",
                "docs/INFORME_TECNICO_CLINITRACE.md",
                "Informe técnico integral: visión, diagramas Mermaid verticales (Flujo 1 y Flujo 2) y metodología completa.",
            ),
            (
                "resultados_experimentos.md",
                "docs/resultados_experimentos.md",
                "Reporte experimental completo: test (40 docs), MEDDOCAN (n=30 Local vs API), Synthea (10 años), Juez y ReAct.",
            ),
            (
                "antecedentes.md",
                "docs/antecedentes.md",
                "Revisión de mercado (portales locales, Apple Health, Guava, chats genéricos) y literatura científica.",
            ),
            (
                "SPEC.md",
                "SPEC.md",
                "Especificación formal: problema, fuera de alcance, contratos, hipótesis H1/H2/H3 y sensores Software 3.0.",
            ),
            (
                "Gráficos de Benchmark (PNG)",
                "docs/assets/benchmark_test_quality.png",
                "Gráficos comparativos de resolución, Weighted Score, trade-off Local (RX 580) vs API Cloud y HITL.",
            ),
        ],
    ),
    (
        "3. Artefactos de Ingeniería Agéntica y Replicabilidad",
        "Reglas, Skill curada, decisiones de arquitectura (ADRs) y entorno replicable/Dockerizado exigidos por la cátedra.",
        [
            (
                "AGENTS.md",
                "AGENTS.md",
                "Reglas cortas y estables para agentes de código: privacidad PHI, seguridad clínica y disciplina Software 3.0.",
            ),
            (
                "ficha-preconsulta/SKILL.md",
                ".agents/skills/ficha-preconsulta/SKILL.md",
                "Skill curada (6 secciones + criterios de verificación + índice de originales), cargada on-demand por el agente.",
            ),
            (
                "ADR 0001 · Dataset Sintético y PHI",
                "docs/adr/0001-synthetic-clinical-dataset.md",
                "Justificación del generador sintético evaluado y aislamiento estricto de datos privados en data/private/.",
            ),
            (
                "ADR 0002 · LangGraph + Verificador + HITL",
                "docs/adr/0002-langgraph-deterministic-verifier-hitl.md",
                "Por qué workflow controlado con sensor de grounding, pausa interrupt() e idempotencia SQLite.",
            ),
            (
                "ADR 0003 · Dual Gemini vs Ollama Local",
                "docs/adr/0003-local-ollama-vs-gemini-api.md",
                "Por qué combinar Gemini Free Tier (benchmarks públicos) + Ollama local (privacidad soberana para PHI).",
            ),
            (
                "Makefile · Dockerfile · run_checks.sh",
                "Makefile",
                "Automatización de entorno, Docker Compose y verificación reproducible (pytest 41/41 + ruff).",
            ),
        ],
    ),
    (
        "4. Mapa del Código Fuente y Scripts de Evaluación",
        "Implementación modular en src/clinitrace/ y scripts reproducibles de los benchmarks en scripts/.",
        [
            (
                "schemas.py",
                "src/clinitrace/schemas.py",
                "Contratos Pydantic v2 (ClinicalDocumentRecord, LabResultItem) con validadores defensivos para modelos 7B.",
            ),
            (
                "ingestion_graph.py & baseline.py",
                "src/clinitrace/pipeline/ingestion_graph.py",
                "Flujo 1: StateGraph LangGraph (route → extract → verify loop ≤2 → interrupt HITL → SQLite) y Baseline zero-shot.",
            ),
            (
                "normalization.py & verifier.py",
                "src/clinitrace/verifier.py",
                "Sensores Software 1.0: sinónimos AR + LOINC/UCUM (micro µ→u), flags matemáticos, grounding literal y guardrail.",
            ),
            (
                "clinical_agent.py & tools.py",
                "src/clinitrace/agent/clinical_agent.py",
                "Flujo 2: Agente ReAct en LangGraph (tope 8 pasos + guardrail) y 6 Tools propias aisladas por patient_id.",
            ),
            (
                "llm.py",
                "src/clinitrace/llm.py",
                "Capa dual de inferencia (Gemini + Ollama json_object, timeout=180s), tenacity backoff y caché en disco.",
            ),
            (
                "storage.py & folder_scanner.py",
                "src/clinitrace/storage.py",
                "SQLite multi-paciente idempotente (sha256), vault de originales, .ics y escaneo de carpetas locales.",
            ),
            (
                "metrics.py, judge.py & runner.py",
                "src/clinitrace/evaluation/judge.py",
                "Scoring field-wise ponderada, LLM-as-a-Judge binario con cohen_kappa(), tokens/costo y runner MLflow.",
            ),
            (
                "ui/app.py & cli.py",
                "src/clinitrace/ui/app.py",
                "UI Streamlit (4 pestañas: ingesta/carpeta + HITL, tabla + visor original, calendario mensual, chat) y CLI Typer.",
            ),
            (
                "eval_meddocan_ood.py",
                "scripts/eval_meddocan_ood.py",
                "Benchmark 2: 30 casos clínicos reales en español (bigbio/meddocan · Baseline vs Ollama GPU vs Agente Gemini).",
            ),
            (
                "eval_synthea_longitudinal.py",
                "scripts/eval_synthea_longitudinal.py",
                "Benchmark 3: 10 años MITRE Synthea (18 encuentros, 144 labs LOINC, Lab F1 1.000, perfil cargado en Streamlit).",
            ),
            (
                "eval_longitudinal_agent.py",
                "scripts/eval_longitudinal_agent.py",
                "Benchmark 4: evaluación E2E del Flujo 2 (5/5 OK sintético + 5/5 OK Synthea externo con las 6 tools).",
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
        topMargin=1.4 * cm,
        bottomMargin=1.4 * cm,
        title="CliniTrace — Resumen Ejecutivo y Mapa de Entrega (TP IAA UBA 2026)",
        author="Leonardo Iula",
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "DocTitle",
        parent=styles["Heading1"],
        fontName="Helvetica-Bold",
        fontSize=17.5,
        leading=21,
        textColor=NAVY,
        spaceAfter=3,
    )
    subtitle_style = ParagraphStyle(
        "DocSub",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=9.2,
        leading=12.8,
        textColor=MUTED,
        spaceAfter=8,
    )
    sec_title_style = ParagraphStyle(
        "SecTitle",
        parent=styles["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=12.0,
        leading=15,
        textColor=TEAL,
        spaceBefore=9,
        spaceAfter=2,
    )
    sec_desc_style = ParagraphStyle(
        "SecDesc",
        parent=styles["Normal"],
        fontName="Helvetica-Oblique",
        fontSize=8.4,
        leading=11,
        textColor=MUTED,
        spaceAfter=5,
    )
    body_style = ParagraphStyle(
        "Body",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=8.8,
        leading=12.2,
        textColor=SLATE,
        spaceAfter=5,
    )
    cell_bold = ParagraphStyle(
        "CellBold",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=8.2,
        leading=10.5,
        textColor=NAVY,
    )
    cell_text = ParagraphStyle(
        "CellText",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=8.1,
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
        fontSize=8.4,
        leading=10.5,
        textColor=colors.white,
    )

    story = []
    story.append(Paragraph("CliniTrace — Resumen Ejecutivo y Mapa de Entrega", title_style))
    story.append(
        Paragraph(
            "<b>Trabajo Práctico Integrador · Inteligencia Artificial Agéntica (UBA, 2026)</b><br/>"
            "Autor: <b>Leonardo Iula</b> (modalidad individual) &nbsp;|&nbsp; "
            "Docentes: Edgar Altszyler, Matías Grinberg, Francis Felici<br/>"
            f'Repositorio público en GitHub: <a href="{GH_REPO}" color="#2563EB"><u>github.com/leonardoiula/clinitrace-iaa</u></a> '
            "&nbsp;|&nbsp; Todos los enlaces de este documento abren directamente en GitHub.",
            subtitle_style,
        )
    )
    story.append(HRFlowable(width="100%", thickness=1.5, color=TEAL, spaceAfter=6))

    # --- SECCIÓN 1: LA IDEA DEL PROYECTO Y LA SOLUCIÓN PRESENTADA ---
    story.append(Paragraph("1. La Idea del Proyecto y la Solución Presentada", sec_title_style))
    story.append(
        Paragraph(
            "<b>El Problema Real:</b> Los pacientes con seguimiento médico complejo (múltiples especialistas) reciben "
            "estudios de laboratorio, informes de imágenes, notas de consulta y turnos por correo electrónico en PDFs "
            "con formatos incompatibles entre laboratorios. En una auditoría exploratoria sobre una bandeja real de "
            "Gmail, <b>8 de cada 10 correos con PDF filtrados por palabras clave médicas resultaron ser ruido</b> "
            "(facturas, trámites) y solo 2 eran estudios clínicos reales. Hoy el paciente pierde trazabilidad temporal, "
            "el médico re-tipea valores a mano en consulta y las soluciones comerciales en la nube obligan a subir "
            "datos médicos sensibles (PHI) a servidores externos sin verificación determinista.",
            body_style,
        )
    )
    story.append(
        Paragraph(
            "<b>La Solución — CliniTrace (Software 3.0):</b> Sistema agéntico <i>Local-First</i> que transforma "
            "documentos clínicos heterogéneos (PDFs, informes o carpetas locales) en una <b>historia clínica "
            "longitudinal estructurada, multi-paciente y 100% trazable al archivo original</b>. Aplica explícitamente "
            "el <b>Gradiente Agéntico</b> en dos flujos complementarios sobre SQLite idempotente (aislado por "
            "<font face='Courier'>patient_id</font>) y un <i>vault</i> local de archivos originales, instrumentados con "
            "<b>MLflow Tracing</b>:",
            body_style,
        )
    )
    story.append(
        Paragraph(
            "• <b>Flujo 1 — Workflow Controlado de Ingesta (LangGraph):</b> secuencia fija por código "
            "(<i>ruteo y descarte de ruido → extracción Pydantic v2 con cita literal → sensores deterministas "
            "Software 1.0 de normalización AR + LOINC/UCUM, flags matemáticos y grounding literal con loop ≤ 2 → "
            "pausa real Human-in-the-Loop <font face='Courier'>interrupt()</font> → persistencia SQLite + Vault</i>).<br/>"
            "• <b>Flujo 2 — Agente Autónomo Longitudinal (ReAct en LangGraph):</b> sobre los datos ya verificados, "
            "el LLM decide dinámicamente qué herramientas combinar entre <b>6 Tools propias</b> aisladas por "
            "paciente y una <b>Skill curada cargada on-demand</b> (<font face='Courier'>ficha-preconsulta/SKILL.md</font>, "
            "6 secciones), cerrando siempre con un <b>guardrail determinista</b> que bloquea diagnósticos y dosis.<br/>"
            "• <b>Capa Dual de Inferencia (<font face='Courier'>llm.py</font>) + UI Streamlit:</b> alterna con un "
            "parámetro entre <b>Gemini API Free Tier</b> (benchmarks públicos) y <b>Ollama local</b> "
            "(<font face='Courier'>qwen2.5:7b</font> en GPU RX 580, costo $0.00 y privacidad soberana total para PHI). "
            "La interfaz incluye selector multi-paciente (2 perfiles precargados: <i>Valeria Mendoza</i> 2 años y "
            "<i>José Luis Barreto — MITRE Synthea</i> 10 años), visor lado a lado del texto médico original, "
            "calendario mensual (.ics) e ingesta por carpeta con inventario de archivos no procesables (.zip/.dcm).",
            body_style,
        )
    )

    # Cuadro compacto de evidencia experimental (4 Benchmarks en MLflow)
    summary_box = Table(
        [
            [
                Paragraph(
                    "<b>Evidencia Experimental Consolidada (4 Benchmarks en MLflow · 41/41 tests pytest en verde):</b><br/>"
                    "• <b>B1 — Split congelado test (40 docs · Local vs API):</b> Baseline Gemini 85.0% (0.9437) → "
                    "<b>Agente Gemini 95.0% (0.9845, fechas 100%)</b> → <b>Agente+HITL 0.9895 (metadata 100%, pendientes 0%)</b> "
                    "→ <b>Agente Local Ollama 7B 94.9% (0.9570, $0.00, 100% privado — supera al Baseline cloud)</b>, 0% alucinación.<br/>"
                    "• <b>B2 — OOD Español Real (bigbio/meddocan, n=30 · Local GPU vs API):</b> Agente Gemini rescata "
                    "<b>202 analitos (+39.3% vs 145 baseline)</b> y baja alucinaciones un <b>92.8% (6.90% → 0.50%)</b>; "
                    "<b>Agente Local 7B (30/30, 154 analitos, 97.28% grounding, 4.55% alucinación)</b> vuelve a superar al Baseline cloud.<br/>"
                    "• <b>B3 — OOD 10 años (MITRE Synthea, 144 labs LOINC) + LLM-as-a-Judge:</b> upgrade LOINC/UCUM + fix "
                    "Unicode micro (µ→u) llevó Lab F1 de 0.677/0.823 a <b>1.000 (144/144)</b>; juez binario confirmó <b>100%</b> fidelidad y seguridad.<br/>"
                    "• <b>B4 — Agente Longitudinal ReAct (doble validación):</b> <b>5/5 OK</b> en historial sintético (63 estudios) "
                    "y <b>5/5 OK</b> en paciente externo Synthea 10 años (orquestando las 6 tools completas, <b>0 violaciones clínicas</b>).",
                    cell_text,
                )
            ]
        ],
        colWidths=[18.0 * cm],
    )
    summary_box.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), BG_TEAL),
                ("BOX", (0, 0), (-1, -1), 0.8, TEAL),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
                ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story.append(Spacer(1, 3))
    story.append(summary_box)
    story.append(Spacer(1, 6))

    # --- SECCIONES 2, 3 y 4: MAPA NAVEGABLE (SOLO GITHUB) ---
    for sec_title, sec_desc, rows in SECTIONS:
        story.append(Paragraph(sec_title, sec_title_style))
        story.append(Paragraph(sec_desc, sec_desc_style))

        table_data = [
            [
                Paragraph("Archivo / Componente", header_cell),
                Paragraph("Qué aporta en el repositorio", header_cell),
                Paragraph("Enlace", header_cell),
            ]
        ]
        for label, rel_path, desc in rows:
            table_data.append(
                [
                    Paragraph(label, cell_bold),
                    Paragraph(desc, cell_text),
                    Paragraph(_gh_link_html(rel_path), cell_link),
                ]
            )

        tbl = Table(table_data, colWidths=[4.7 * cm, 10.6 * cm, 2.7 * cm], repeatRows=1)
        style_cmds = [
            ("BACKGROUND", (0, 0), (-1, 0), NAVY),
            ("GRID", (0, 0), (-1, -1), 0.4, BORDER),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("LEFTPADDING", (0, 0), (-1, -1), 6),
            ("RIGHTPADDING", (0, 0), (-1, -1), 6),
            ("TOPPADDING", (0, 0), (-1, -1), 4),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ]
        for idx in range(1, len(table_data)):
            if idx % 2 == 0:
                style_cmds.append(("BACKGROUND", (0, idx), (-1, idx), BG_ROW))
        tbl.setStyle(TableStyle(style_cmds))
        story.append(tbl)
        story.append(Spacer(1, 6))

    story.append(Spacer(1, 4))
    story.append(HRFlowable(width="100%", thickness=0.6, color=BORDER, spaceAfter=4))
    story.append(
        Paragraph(
            "<b>Aviso de seguridad clínica y privacidad:</b> CliniTrace es una herramienta de organización, "
            "extracción verificada y preparación de consultas; no realiza diagnósticos ni prescribe tratamientos. "
            "Ningún dato clínico privado ni credencial (.env, data/private/) forma parte del repositorio público.",
            sec_desc_style,
        )
    )

    doc.build(story)
    return OUT_PDF


if __name__ == "__main__":
    out = build_pdf()
    print(f"PDF ejecutivo para docentes generado: {out} ({out.stat().st_size} bytes)")
