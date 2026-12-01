"""Genera gráficos de alta resolución y la presentación PowerPoint (.pptx) de CliniTrace."""

from __future__ import annotations

from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt

matplotlib.use("Agg")

ROOT = Path(__file__).resolve().parents[1]
ASSETS_DIR = ROOT / "docs" / "assets"
OUT_PPTX = ROOT / "docs" / "Presentacion_TP_IAA_CliniTrace.pptx"

# Paleta ejecutiva clínica
NAVY = RGBColor(0x0F, 0x17, 0x2A)
SLATE = RGBColor(0x33, 0x41, 0x55)
MUTED = RGBColor(0x64, 0x74, 0x8B)
TEAL = RGBColor(0x0D, 0x94, 0x88)
TEAL_LIGHT = RGBColor(0xCC, 0xFB, 0xF1)
BLUE = RGBColor(0x25, 0x63, 0xEB)
AMBER = RGBColor(0xD9, 0x77, 0x06)
RED_SOFT = RGBColor(0xDC, 0x26, 0x26)
BG_LIGHT = RGBColor(0xF8, 0xFA, 0xFC)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
BORDER = RGBColor(0xCB, 0xD5, 0xE1)


def generate_charts() -> tuple[Path, Path]:
    """Genera los 2 gráficos de resultados congelados de test (40 docs)."""
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)

    # Chart 1: Calidad comparada en split congelado test (40 docs)
    labels = [
        "Baseline\n(Gemini)",
        "Agente\n(Gemini)",
        "Agente + HITL\n(Gemini)",
        "Agente Local\n(Ollama 7B RX580)",
    ]
    resolved = [85.0, 95.0, 95.0, 94.9]
    weighted = [94.37, 98.45, 98.95, 95.70]
    dates = [77.5, 100.0, 100.0, 100.0]

    x = np.arange(len(labels))
    w = 0.25

    fig, ax = plt.subplots(figsize=(8.2, 4.3), dpi=220)
    fig.patch.set_facecolor("#F8FAFC")
    ax.set_facecolor("#FFFFFF")

    b1 = ax.bar(x - w, resolved, w, label="Docs Resueltos (%)", color="#0D9488", edgecolor="none")
    b2 = ax.bar(x, weighted, w, label="Weighted Score (%)", color="#2563EB", edgecolor="none")
    b3 = ax.bar(x + w, dates, w, label="Exactitud Fechas (%)", color="#D97706", edgecolor="none")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.1f}%",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
                fontweight="bold",
                color="#0F172A",
            )

    ax.set_ylim(65, 108)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.5, fontweight="bold", color="#0F172A")
    ax.set_ylabel("Porcentaje (%)", fontsize=10, fontweight="bold", color="#334155")
    ax.set_title(
        "Split Congelado test (40 docs): Calidad y Resolución — 0% Alucinación Numérica",
        fontsize=11,
        fontweight="bold",
        color="#0F172A",
        pad=12,
    )
    ax.grid(axis="y", linestyle="--", alpha=0.35, color="#94A3B8")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower right", frameon=True, facecolor="#FFFFFF", fontsize=8.5)
    plt.tight_layout()
    chart1 = ASSETS_DIR / "benchmark_test_quality.png"
    plt.savefig(chart1, dpi=220)
    plt.close(fig)

    # Chart 2: Trade-off Local vs API (Latencia/Costo) + Efecto HITL
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.6, 3.9), dpi=220)
    fig.patch.set_facecolor("#F8FAFC")

    # Left: Score vs Latencia p50
    ax1.set_facecolor("#FFFFFF")
    systems = ["Baseline\n(Gemini)", "Agente\n(Gemini)", "Agente Local\n(Ollama 7B)"]
    lat_p50 = [3.54, 6.75, 18.96]
    scores = [94.37, 98.45, 95.70]
    colors = ["#64748B", "#2563EB", "#0D9488"]
    sizes = [180, 240, 260]
    ax1.scatter(lat_p50, scores, s=sizes, c=colors, alpha=0.9, edgecolors="#0F172A", linewidth=1.2)
    offsets = [(0.6, -0.7), (0.6, -0.5), (-6.8, 0.45)]
    cost_tags = ["$0.00022/doc\n(API)", "$0.00029/doc\n(API)", "$0.00/doc\n(100% Privado)"]
    for s_name, lx, sy, (ox, oy), ctag in zip(systems, lat_p50, scores, offsets, cost_tags, strict=True):
        ax1.annotate(
            f"{s_name.replace(chr(10), ' ')}\n{ctag}",
            (lx, sy),
            xytext=(lx + ox, sy + oy),
            fontsize=8,
            fontweight="bold",
            color="#0F172A",
        )
    ax1.axhline(94.37, linestyle=":", color="#64748B", alpha=0.7)
    ax1.set_xlim(0, 23)
    ax1.set_ylim(92.8, 100.2)
    ax1.set_xlabel("Latencia p50 por documento (s)", fontsize=9, fontweight="bold", color="#334155")
    ax1.set_ylabel("Weighted Score (%)", fontsize=9, fontweight="bold", color="#334155")
    ax1.set_title("Trade-off Local vs API (RX 580 vs Cloud)", fontsize=10, fontweight="bold", color="#0F172A")
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Right: Efecto del HITL
    ax2.set_facecolor("#FFFFFF")
    hitl_cats = ["Completitud\nMetadata (%)", "Docs con HITL\nPendiente (%)"]
    before_hitl = [96.67, 32.5]
    after_hitl = [100.0, 0.0]
    x2 = np.arange(len(hitl_cats))
    bw = 0.32
    r1 = ax2.bar(x2 - bw / 2, before_hitl, bw, label="Sin HITL (off)", color="#94A3B8")
    r2 = ax2.bar(x2 + bw / 2, after_hitl, bw, label="Con HITL (interrupt)", color="#0D9488")
    for bars in (r1, r2):
        for bar in bars:
            h = bar.get_height()
            ax2.annotate(
                f"{h:.1f}%",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
                color="#0F172A",
            )
    ax2.set_ylim(0, 115)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(hitl_cats, fontsize=9, fontweight="bold", color="#0F172A")
    ax2.set_title("Impacto HITL (+$0.000074/doc)", fontsize=10, fontweight="bold", color="#0F172A")
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper right", fontsize=8)

    plt.tight_layout()
    chart2 = ASSETS_DIR / "benchmark_tradeoff_local_vs_api.png"
    plt.savefig(chart2, dpi=220)
    plt.close(fig)

    return chart1, chart2


def _set_bg(slide, color: RGBColor) -> None:
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = color


def _add_header(slide, title: str, subtitle: str, page_num: int) -> None:
    # Barra superior fina teal
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.33), Inches(0.12))
    bar.fill.solid()
    bar.fill.fore_color.rgb = TEAL
    bar.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(0.6), Inches(0.28), Inches(11.4), Inches(0.55))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = title
    p.font.size = Pt(24)
    p.font.bold = True
    p.font.color.rgb = NAVY

    sb = slide.shapes.add_textbox(Inches(0.6), Inches(0.82), Inches(11.8), Inches(0.35))
    stf = sb.text_frame
    stf.word_wrap = True
    sp = stf.paragraphs[0]
    sp.text = subtitle
    sp.font.size = Pt(12.5)
    sp.font.color.rgb = MUTED

    # Pie de página
    ft = slide.shapes.add_textbox(Inches(0.6), Inches(7.05), Inches(12.1), Inches(0.3))
    ftf = ft.text_frame
    fp = ftf.paragraphs[0]
    fp.text = f"CliniTrace · TP Integrador IA Agéntica (UBA 2026) · Slide {page_num}/12"
    fp.font.size = Pt(9.5)
    fp.font.color.rgb = MUTED
    fp.alignment = PP_ALIGN.RIGHT


def _add_card(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    title: str,
    bullets: list[str],
    accent: RGBColor = TEAL,
    bg_color: RGBColor = WHITE,
    font_size: int = 12,
) -> None:
    card = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height)
    )
    card.fill.solid()
    card.fill.fore_color.rgb = bg_color
    card.line.color.rgb = BORDER
    card.line.width = Pt(1)

    stripe = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(0.08)
    )
    stripe.fill.solid()
    stripe.fill.fore_color.rgb = accent
    stripe.line.fill.background()

    tb = slide.shapes.add_textbox(
        Inches(left + 0.18), Inches(top + 0.16), Inches(width - 0.36), Inches(height - 0.25)
    )
    tf = tb.text_frame
    tf.word_wrap = True
    p0 = tf.paragraphs[0]
    p0.text = title
    p0.font.size = Pt(14)
    p0.font.bold = True
    p0.font.color.rgb = accent
    p0.space_after = Pt(6)

    for b in bullets:
        p = tf.add_paragraph()
        p.text = f"• {b}"
        p.font.size = Pt(font_size)
        p.font.color.rgb = SLATE
        p.space_after = Pt(4)


def build_pptx(chart1: Path, chart2: Path) -> Path:
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # --- SLIDE 1: PORTADA ---
    s1 = prs.slides.add_slide(blank)
    _set_bg(s1, NAVY)
    accent_bar = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(0.35), Inches(7.5))
    accent_bar.fill.solid()
    accent_bar.fill.fore_color.rgb = TEAL
    accent_bar.line.fill.background()

    tb = s1.shapes.add_textbox(Inches(1.0), Inches(1.4), Inches(11.5), Inches(2.2))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = "CliniTrace"
    p.font.size = Pt(54)
    p.font.bold = True
    p.font.color.rgb = WHITE

    p2 = tf.add_paragraph()
    p2.text = "Sistema Agéntico Software 3.0 para Historia Clínica Longitudinal"
    p2.font.size = Pt(24)
    p2.font.color.rgb = TEAL_LIGHT
    p2.space_before = Pt(8)

    p3 = tf.add_paragraph()
    p3.text = (
        "LangGraph · Sensor Determinista de Grounding · Human-in-the-Loop (interrupt) · "
        "MLflow Tracing · Inferencia Local (Ollama) vs API (Gemini)"
    )
    p3.font.size = Pt(14)
    p3.font.color.rgb = RGBColor(0x94, 0xA3, 0xB8)
    p3.space_before = Pt(18)

    meta = s1.shapes.add_textbox(Inches(1.0), Inches(5.3), Inches(11.2), Inches(1.5))
    mtf = meta.text_frame
    mp1 = mtf.paragraphs[0]
    mp1.text = "Trabajo Práctico Integrador — Inteligencia Artificial Agéntica (UBA, 2026)"
    mp1.font.size = Pt(15)
    mp1.font.bold = True
    mp1.font.color.rgb = WHITE
    mp2 = mtf.add_paragraph()
    mp2.text = "Maestría en Explotación de Datos y Descubrimiento del Conocimiento"
    mp2.font.size = Pt(13)
    mp2.font.color.rgb = RGBColor(0xCB, 0xD5, 0xE1)
    mp3 = mtf.add_paragraph()
    mp3.text = "Autor: Leonardo Iula  |  Docentes: Edgar Altszyler, Matías Grinberg, Francis Felici"
    mp3.font.size = Pt(12.5)
    mp3.font.color.rgb = RGBColor(0x94, 0xA3, 0xB8)
    mp3.space_before = Pt(6)

    # --- SLIDE 2: PROBLEMA REAL Y POR QUÉ LLM ---
    s2 = prs.slides.add_slide(blank)
    _set_bg(s2, BG_LIGHT)
    _add_header(
        s2,
        "1. Problema Real, Usuario y Por Qué Software 1.0 No Alcanza",
        "De correos fragmentados con PDFs heterogéneos a una historia clínica longitudinal trazable",
        2,
    )
    _add_card(
        s2,
        0.6,
        1.35,
        5.9,
        5.4,
        "El Dolor Real (Usuario Identificable)",
        [
            "Usuario: paciente con seguimiento médico complejo (múltiples especialistas) y su acompañante; secundariamente el médico en consulta.",
            "Los estudios (sangre, hormonas, orina, patología, imágenes, turnos) llegan por email desde múltiples laboratorios en PDFs incompatibles.",
            "Hoy el paciente pierde trazabilidad y el médico re-tipea valores a mano en consulta (riesgo de error + tiempo perdido).",
            "Validado en bandeja real de Gmail: 8 de cada 10 correos con PDF por keywords médicas son ruido (facturas, trámites, CV) y 2 son estudios clínicos reales.",
        ],
        accent=NAVY,
        font_size=12.5,
    )
    _add_card(
        s2,
        6.8,
        1.35,
        5.9,
        2.55,
        "Por Qué Requiere un LLM (y No Regex / Soft 1.0)",
        [
            "Layouts, columnas partidas, tablas 'Actual vs Anterior' y formatos de fecha distintos en cada laboratorio argentino.",
            "Sinónimos clínicos (TSH / Tirotrofina, HbA1c / Hemoglobina Glicosilada) y texto narrativo libre en imágenes y consultas.",
            "El paciente a menudo desconoce metadata técnica y necesita completarla conversacionalmente.",
        ],
        accent=TEAL,
        font_size=12,
    )
    _add_card(
        s2,
        6.8,
        4.15,
        5.9,
        2.6,
        "Alcance y Guardrails de Seguridad Clínica",
        [
            "FUERA DE ALCANCE: Cero diagnóstico médico y cero prescripción o ajuste de dosis (bloqueo activo en ingesta y chat).",
            "No interpreta imágenes DICOM crudas (solo informes textuales/PDF).",
            "Privacidad PHI: cero datos reales en el repo; opción 100% local con Ollama.",
        ],
        accent=RED_SOFT,
        font_size=12,
    )

    # --- SLIDE 3: ANTECEDENTES E HIPÓTESIS ---
    s3 = prs.slides.add_slide(blank)
    _set_bg(s3, BG_LIGHT)
    _add_header(
        s3,
        "2. Revisión de Antecedentes e Hipótesis Software 3.0",
        "Diferenciación frente al mercado + marco evaluativo Model + Benchmark + Sensor",
        3,
    )
    _add_card(
        s3,
        0.6,
        1.35,
        6.0,
        5.4,
        "Mercado y Literatura (docs/antecedentes.md)",
        [
            "Portales locales (HIBA, OSDE, labs): fragmentados por prestador; no unifican estudios externos ni series cruzadas.",
            "Apple Health / FHIR: interoperabilidad casi nula en laboratorios ambulatorios argentinos.",
            "Apps cloud (Guava, PicnicHealth) y chats genéricos: PHI sale a la nube, sin verificación determinista ni idempotencia.",
            "Literatura base: Clinical IE con LLMs (Agrawal 2022; Keloth 2024), ReAct (Yao 2023), Reflexion (Shinn 2023), Building Effective Agents (Anthropic 2024) y SkillsBench (Li 2026).",
            "Diferenciador CliniTrace: agnóstico de prestador, Local-First (Ollama), cita literal (source_quote) + HITL.",
        ],
        accent=BLUE,
        font_size=12,
    )
    _add_card(
        s3,
        6.9,
        1.35,
        5.8,
        5.4,
        "Hipótesis Medibles (Contrato input::type -> output::type)",
        [
            "Scoring Function field-wise ponderada: Contenido clínico crítico (45%) + Categoría (15%) + Grounding (15%) + Metadata (15%) + Fecha (10%).",
            "H1 (Agente vs Baseline): El grafo LangGraph con ruteo, normalización y verificador supera al Baseline zero-shot en resolución y score en test congelado con alucinación numérica < 2%.",
            "H2 (HITL selectivo): Activar interrupt() solo ante metadata faltante o baja confianza eleva metadata a > 95% con bajo costo marginal.",
            "H3 (Economía y Privacidad): Cuantificar trade-off en test entre Gemini API y Ollama local (qwen2.5:7b) en calidad, latencia y costo por documento resuelto.",
        ],
        accent=TEAL,
        font_size=12,
    )

    # --- SLIDE 4: DATOS VERIFICADOS ---
    s4 = prs.slides.add_slide(blank)
    _set_bg(s4, BG_LIGHT)
    _add_header(
        s4,
        "3. Datos Verificados: 3 Fuentes Complementarias + Validación Real Local",
        "Generador sintético congelado + dos corpus clínicos públicos externos + PDFs reales 100% offline",
        4,
    )
    _add_card(
        s4,
        0.6,
        1.35,
        6.1,
        5.4,
        "1. Generador Sintético Argentino v2 (seed=42)",
        [
            "70 documentos con partición congelada: dev (30, fechas 2025) y test (40, fechas 2026) con 0 solapamiento exacto (auditado automáticamente).",
            "5 categorías: Laboratorio (32), Imagen/Estudio (12), Consulta (10), Turno (9), Ruido/Facturación trampa (7).",
            "9 plantillas heterogéneas: tablas 'Actual vs Anterior', paneles multipágina de 10 analitos, comas decimales y facturas trampa.",
            "162 analitos (37% alterados), 16 docs con ruido OCR y 23 docs con metadata faltante + contexto simulado del paciente para medir HITL.",
        ],
        accent=NAVY,
        font_size=11.8,
    )
    _add_card(
        s4,
        7.0,
        1.35,
        5.7,
        5.4,
        "2. Corpus Públicos Externos + Validación Gmail Local",
        [
            "MEDDOCAN / SPACCC (bigbio/meddocan · BSC/SciELO): 30 casos clínicos reales en español con anotaciones humanas de hospitales y médicos (evaluado Local GPU vs API).",
            "MITRE Synthea (EHR/FHIR LOINC): 18 encuentros reales multi-año (2017–2026, 144 mediciones LOINC con Ground Truth exacto) de José Luis Barreto (2do paciente en vivo).",
            "Validación cualitativa 100% local (data/private/, Ollama 7B): 8/10 mails médicos eran ruido; Patología (3 págs) → grounding 100% + HITL; CentraLab (6 págs) motivó load_raw_document_pages().",
        ],
        accent=TEAL,
        font_size=11.8,
    )

    # --- SLIDE 5: ARQUITECTURA FLUJO 1 (WORKFLOW CONTROLADO) ---
    s5 = prs.slides.add_slide(blank)
    _set_bg(s5, BG_LIGHT)
    _add_header(
        s5,
        "4. Arquitectura — Flujo 1: Workflow Controlado de Ingesta (LangGraph)",
        "Gradiente Agéntico: secuencia fija por código + sensores Software 1.0 + HITL interrupt() para máxima precisión",
        5,
    )

    # Diagrama de flujo visual Flujo 1
    steps = [
        ("1. parse_and_route", "Clasifica 5 cat.\nDescarta ruido", NAVY),
        ("2. extract_structured", "Pydantic v2\n+ source_quote", BLUE),
        ("3. verify_normalize", "Soft 1.0: LOINC\nGrounding + loop≤2", AMBER),
        ("4. human_review", "LangGraph interrupt()\nMetadata / paciente", TEAL),
        ("5. persist_record", "SQLite idempotente\npatient_id + Vault", NAVY),
    ]
    left_x = 0.55
    for idx, (st_title, st_desc, col) in enumerate(steps):
        box = s5.shapes.add_shape(
            MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left_x), Inches(1.45), Inches(2.2), Inches(1.55)
        )
        box.fill.solid()
        box.fill.fore_color.rgb = col
        box.line.fill.background()
        btf = box.text_frame
        btf.word_wrap = True
        p0 = btf.paragraphs[0]
        p0.text = st_title
        p0.font.size = Pt(12)
        p0.font.bold = True
        p0.font.color.rgb = WHITE
        p0.alignment = PP_ALIGN.CENTER
        p1 = btf.add_paragraph()
        p1.text = st_desc
        p1.font.size = Pt(10.5)
        p1.font.color.rgb = TEAL_LIGHT if col != TEAL else WHITE
        p1.alignment = PP_ALIGN.CENTER
        p1.space_before = Pt(6)

        if idx < len(steps) - 1:
            arr = s5.shapes.add_shape(
                MSO_SHAPE.RIGHT_ARROW, Inches(left_x + 2.25), Inches(2.05), Inches(0.28), Inches(0.32)
            )
            arr.fill.solid()
            arr.fill.fore_color.rgb = MUTED
            arr.line.fill.background()
        left_x += 2.52

    _add_card(
        s5,
        0.55,
        3.3,
        6.0,
        3.5,
        "Sensores Deterministas Software 1.0 (0% LLM)",
        [
            "normalization.py: unifica sinónimos AR + LOINC/UCUM (Tirotrofina→TSH, Glomerular filtration rate→eGFR, 10*3/uL→x10^3/uL, µ→u) y recalcula flags matemáticamente.",
            "verifier.py: valida grounding literal de números (regex con bordes de dígitos) y citas source_quote; bloquea diagnóstico/prescripción y dispara loop ≤2 o interrupt() HITL.",
            "storage.py: SQLite multi-paciente idempotente (sha256) + Vault local de archivos originales.",
        ],
        accent=AMBER,
        font_size=11.3,
    )
    _add_card(
        s5,
        6.8,
        3.3,
        5.95,
        3.5,
        "Capa Dual de Inferencia (llm.py) + MLflow Tracing",
        [
            "Desacopla los grafos del motor: un solo flag alterna Gemini API (with_structured_output + tenacity) vs Ollama local (qwen2.5:7b, response_format=json_object, RX 580 Vulkan).",
            "Caché determinista en disco (.cache/llm/) + prefix caching preservado (509/735 tokens cacheados en Ollama).",
            "MLflow Tracing (sqlite:///mlflow.db): spans LangGraph, tokens, latencia p50/p95 y costo por documento resuelto.",
        ],
        accent=BLUE,
        font_size=11.3,
    )

    # --- SLIDE 6 (NUEVA): ARQUITECTURA FLUJO 2 (REACT + 6 TOOLS + SKILL + BENCHMARK 4) ---
    s_f2 = prs.slides.add_slide(blank)
    _set_bg(s_f2, BG_LIGHT)
    _add_header(
        s_f2,
        "5. Arquitectura — Flujo 2: Agente Autónomo ReAct, 6 Tools y Skill",
        "Gradiente Agéntico: en consulta abierta el LLM decide qué tools encadenar (tope 8 pasos) + guardrail obligatorio",
        6,
    )

    # Diagrama de flujo visual Flujo 2
    f2_steps = [
        ("Consulta Usuario", "Sobre patient_id\nactivo en SQLite", NAVY),
        ("1. agent (LLM ReAct)", "Decide tools o\nrespuesta final", BLUE),
        ("2. tools (ToolNode)", "Ejecuta 6 Tools\n(bucle ≤ 8 pasos)", TEAL),
        ("3. guardrail (Soft 1.0)", "Bloqueo clínico +\naviso obligatorio", RED_SOFT),
        ("Respuesta Trazable", "Con doc_id y\narchivos fuente", NAVY),
    ]
    left_x = 0.55
    for idx, (st_title, st_desc, col) in enumerate(f2_steps):
        box = s_f2.shapes.add_shape(
            MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left_x), Inches(1.45), Inches(2.2), Inches(1.55)
        )
        box.fill.solid()
        box.fill.fore_color.rgb = col
        box.line.fill.background()
        btf = box.text_frame
        btf.word_wrap = True
        p0 = btf.paragraphs[0]
        p0.text = st_title
        p0.font.size = Pt(11.8)
        p0.font.bold = True
        p0.font.color.rgb = WHITE
        p0.alignment = PP_ALIGN.CENTER
        p1 = btf.add_paragraph()
        p1.text = st_desc
        p1.font.size = Pt(10.3)
        p1.font.color.rgb = WHITE if col in (TEAL, RED_SOFT) else TEAL_LIGHT
        p1.alignment = PP_ALIGN.CENTER
        p1.space_before = Pt(6)

        if idx < len(f2_steps) - 1:
            arr_shape = MSO_SHAPE.LEFT_RIGHT_ARROW if idx == 1 else MSO_SHAPE.RIGHT_ARROW
            arr = s_f2.shapes.add_shape(
                arr_shape, Inches(left_x + 2.24), Inches(2.05), Inches(0.30), Inches(0.32)
            )
            arr.fill.solid()
            arr.fill.fore_color.rgb = TEAL if idx == 1 else MUTED
            arr.line.fill.background()
        left_x += 2.52

    _add_card(
        s_f2,
        0.55,
        3.3,
        6.1,
        3.5,
        "6 Tools Propias (tools.py) + Skill Curada (SKILL.md)",
        [
            "Todas escritas a medida con contratos Pydantic y patient_id sellado por closure (aislamiento total):",
            "1) buscar_estudios  2) evolucion_biomarcador (sinónimos + deltas)  3) listar_fuera_de_rango  4) gestionar_turnos (agenda + .ics)  5) obtener_documento_original (texto íntegro + vault).",
            "6) leer_skill_ficha_preconsulta: carga on-demand .agents/skills/ficha-preconsulta/SKILL.md (protocolo de 6 secciones sin inflar el prompt base).",
        ],
        accent=TEAL,
        font_size=11.3,
    )
    _add_card(
        s_f2,
        6.9,
        3.3,
        5.85,
        3.5,
        "Benchmark 4 — Validación E2E Doble en MLflow (10/10 OK)",
        [
            "Paciente sintético (Valeria Mendoza · 2 años, 63 estudios): 5/5 escenarios OK, 0 violaciones clínicas (Tirotrofina→TSH, alertas 2026, Skill, .ics, guardrail).",
            "Paciente externo (José Luis Barreto · MITRE Synthea 10 años, 18 estudios): 5/5 escenarios OK, 0 violaciones clínicas.",
            "En S3 (Ficha Cardiología), el agente orquestó autónomamente las 6 tools completas (Skill + obtener_documento_original) en 6 pasos.",
        ],
        accent=NAVY,
        font_size=11.3,
    )

    # --- SLIDE 7: RESULTADOS TEST (CHART 1 + TABLA) ---
    s6 = prs.slides.add_slide(blank)
    _set_bg(s6, BG_LIGHT)
    _add_header(
        s6,
        "6. Benchmark 1 — Split Congelado test (40 docs · MLflow Tracing)",
        "H1, H2 y H3 validadas empíricamente — 0.0% de alucinación numérica en todas las corridas",
        7,
    )
    s6.shapes.add_picture(str(chart1), Inches(0.5), Inches(1.25), width=Inches(7.7))

    _add_card(
        s6,
        8.4,
        1.25,
        4.4,
        5.55,
        "Resultados Clave en test (40 docs)",
        [
            "H1 (+10 pp resolución): Baseline 85.0% (34/40) → Agente LangGraph 95.0% (38/40); Fechas 77.5% → 100.0% (+22.5 pp).",
            "H2 (HITL selectivo): Activa en 32.5% de los docs → Metadata llega a 100.0% y pendientes HITL caen a 0.0%.",
            "H3 (Hallazgo Software 3.0): Agente sobre qwen2.5:7b local (RX 580, $0.00) logra 0.9570 y 94.9% resueltos (37/39) — SUPERA al Baseline zero-shot de Gemini en la nube (0.9437, 85.0%).",
            "0% de alucinación numérica en 100% de las configuraciones evaluadas.",
        ],
        accent=TEAL,
        font_size=11.5,
    )

    # --- SLIDE 8: ECONOMÍA, LOCAL VS API Y HITL (CHART 2) ---
    s7 = prs.slides.add_slide(blank)
    _set_bg(s7, BG_LIGHT)
    _add_header(
        s7,
        "7. Economía del Sistema: Local (RX 580) vs API Cloud y Costo del HITL",
        "Medido en tokens y dólares por documento resuelto (no por llamada aislada)",
        8,
    )
    s7.shapes.add_picture(str(chart2), Inches(0.5), Inches(1.25), width=Inches(8.4))

    _add_card(
        s7,
        9.1,
        1.25,
        3.7,
        5.55,
        "Economía & Decisión Productiva",
        [
            "API Gemini (gemini-3.1-flash-lite): 40 estudios con Agente + HITL = $0.014 USD equivalentes ($0.00036/doc; gratis en Free Tier).",
            "Sobrecosto del HITL: apenas +428 tokens/resuelto (+$0.000074/doc).",
            "Ollama Local (qwen2.5:7b Q4 en Radeon RX 580 8 GB Vulkan, ~21 t/s): $0.00 marginal, p50 = 18.96 s, sin caídas 503 externas.",
            "Estrategia recomendada: Ollama local + HITL para documentos médicos reales (privacidad soberana total).",
        ],
        accent=NAVY,
        font_size=11.5,
    )

    # --- SLIDE 9: VALIDACIÓN EXTERNA OOD (MEDDOCAN + MITRE SYNTHEA) ---
    s_ood = prs.slides.add_slide(blank)
    _set_bg(s_ood, BG_LIGHT)
    _add_header(
        s_ood,
        "8. Benchmarks 2 y 3 — Validación Externa OOD: MEDDOCAN (n=30) + Synthea (10 años)",
        "Dos corpus clínicos públicos independientes + ciclos de Error Analysis (v2→v3, v0→v1) en MLflow",
        9,
    )
    _add_card(
        s_ood,
        0.6,
        1.35,
        5.9,
        5.35,
        "Corpus Real en Español — bigbio/meddocan (n=30 · Local vs API)",
        [
            "30 casos clínicos reales (BSC/SciELO) comparando Baseline Gemini vs Agente Local GPU (qwen2.5:7b RX 580) vs Agente Gemini:",
            "• Analitos reales rescatados: 145 (Baseline) -> 154 (Ollama Local) -> 202 (Agente Gemini, +39.3%).",
            "• Alucinaciones numéricas: 10 (6.90%, Baseline) -> 7 (4.55%, Ollama Local, -34%) -> 1 (0.50%, Agente Gemini, -92.8%).",
            "• Grounding literal: 95.57% -> 97.28% (Ollama) -> 99.17% (Gemini); 5 a 10 autocorrecciones del verificador.",
            "• Hallazgo Software 3.0 repetido en OOD real: Agente 7B local ($0.00, 30/30 OK) supera al Baseline cloud (29/30).",
        ],
        accent=TEAL,
        font_size=11.8,
    )
    _add_card(
        s_ood,
        6.8,
        1.35,
        5.9,
        5.35,
        "EHR Longitudinal 10 Años — MITRE Synthea (n=18, 144 labs)",
        [
            "Paciente crónico real (José Luis Barreto, 2017–2026) con terminología LOINC/UCUM en inglés y Ground Truth exacto.",
            "Error Analysis v0 -> v1: detectó brechas en normalización LOINC (eGFR, Urea nitrogen, Chloride), unidades UCUM (10*3/uL) y bug Unicode micro (µ -> μ).",
            "• Lab F1: 0.677 / 0.823 -> 1.000 / 1.000 (144/144 analitos normalizados).",
            "• UCUM Unit Match: 100.0% | Alucinaciones numéricas: 0.00%.",
            "• Cargado como 2do perfil multi-paciente en vivo en Streamlit (18 estudios, 10 biomarcadores, 37 alertas, 2 turnos).",
        ],
        accent=BLUE,
        font_size=11.8,
    )

    # --- SLIDE 10: ANÁLISIS HONESTO DE FALLAS ---
    s8 = prs.slides.add_slide(blank)
    _set_bg(s8, BG_LIGHT)
    _add_header(
        s8,
        "9. Análisis Honesto de Fallas, LLM-as-a-Judge y Espacios de Mejora",
        "Qué falló en test, MEDDOCAN y Synthea, qué ya corregimos y qué queda por mejorar",
        10,
    )
    _add_card(
        s8,
        0.6,
        1.35,
        3.85,
        5.35,
        "1. Paráfrasis en Consultas Narrativas",
        [
            "Únicos 2 docs < 0.85 en test Gemini (test_cons_028, 031: 0.79) y 4 notas EN->ES en Synthea penalizadas por overlap léxico.",
            "Solución implementada (judge.py): LLM-as-a-Judge binario ciego (completeness, faithfulness, safety) + cohen_kappa() en MLflow.",
            "Resultado: Synthea 77.8% -> 100.0% (0.9583) y test -> 100.0% (0.9838), manteniendo 100% fidelidad y seguridad (reportando ambos scores por transparencia).",
        ],
        accent=BLUE,
        font_size=11.5,
    )
    _add_card(
        s8,
        4.75,
        1.35,
        3.85,
        5.35,
        "2. Columnas Históricas en 7B Local",
        [
            "Ollama qwen2.5:7b obtuvo 0.0% de alucinación literal pero 0.9284 de exactitud numérica (vs 1.00 en Gemini).",
            "En tablas 'Actual vs Anterior', el 7B ocasionalmente tomó el número de la columna anterior.",
            "Como ambos valores existen en el texto, el sensor de grounding literal no lo marca como alucinación -> requiere sensor de columna o HITL selectivo.",
        ],
        accent=AMBER,
        font_size=11.5,
    )
    _add_card(
        s8,
        8.9,
        1.35,
        3.85,
        5.35,
        "3. Quirk JSON Mode en test_lab_005",
        [
            "Único error en 40 docs de Ollama (39/40): en un panel largo de 10 analitos, qwen2.5:7b emitió '\"flag\": null'.",
            "Solución implementada: validador defensivo None -> LabFlag.DESCONOCIDO para que nuestro normalizador determinista calcule el flag desde (value, ref_min, ref_max).",
        ],
        accent=RED_SOFT,
        font_size=11.5,
    )

    # --- SLIDE 11: RELATO DEL DESARROLLO CON AGENTES ---
    s9 = prs.slides.add_slide(blank)
    _set_bg(s9, BG_LIGHT)
    _add_header(
        s9,
        "10. Relato Real del Desarrollo con Agentes (Bloqueos y Pivotes)",
        "Agentic Coding con SPEC.md, AGENTS.md, 3 ADRs, SKILL.md, pytest (41 tests) y ruff en cada commit",
        11,
    )
    blocks = [
        (
            "Bloqueo 1 · Generador v1 demasiado fácil",
            "En dev v1 el baseline sacó 0.96. Endurecimos el generador (v2) con tablas Actual/Anterior, paneles de 10 analitos y facturas médicas trampa → brecha real de +10 a +18 pp.",
            NAVY,
        ),
        (
            "Bloqueo 2 · Scale drift en Ollama 7B",
            "En la 1ra corrida local, 4/5 docs fallaron Pydantic porque qwen2.5:7b devolvió confidence=100 en vez de 0.95. Validador defensivo mode='before' bajó errores a 0.",
            TEAL,
        ),
        (
            "Bloqueo 3 · Picos 503/504 en API Free Tier",
            "En dev (30 docs) hubo 2–6 fallos transitorios 503/504. Sumamos tenacity (backoff exponencial) + caché en disco → 0 errores en las 120 corridas de test.",
            BLUE,
        ),
        (
            "Bloqueo 4 · 'OpenAI-compatible ≠ idéntico'",
            "with_structured_output (function_calling) hacía entrar en loop a qwen2.5:7b en Ollama. Pasar a response_format=json_object + Pydantic lo estabilizó en ~19 s p50.",
            AMBER,
        ),
    ]
    positions = [(0.6, 1.35), (6.8, 1.35), (0.6, 4.15), (6.8, 4.15)]
    for (bt, bd, col), (lx, ty) in zip(blocks, positions, strict=True):
        _add_card(s9, lx, ty, 5.9, 2.55, bt, [bd], accent=col, font_size=12.5)

    # --- SLIDE 12: DEMO EN VIVO Y PRÓXIMOS PASOS ---
    s10 = prs.slides.add_slide(blank)
    _set_bg(s10, BG_LIGHT)
    _add_header(
        s10,
        "11. Demo Reproducible, Ingeniería y Próximos Pasos",
        "Repositorio Dockerizado, CLI + Streamlit (2 pacientes) + MLflow UI (4 benchmarks) listos en README",
        12,
    )
    _add_card(
        s10,
        0.6,
        1.35,
        5.9,
        5.35,
        "Recorrido de Demo en Vivo (Multi-Paciente + Trazabilidad)",
        [
            "1. Streamlit UI (localhost:8501): selector multi-paciente (Valeria Mendoza 63 docs + José Luis Barreto Synthea 18 docs) + ingesta por archivo o carpeta local con inventario de archivos no procesables (.zip/.dcm) e interrupt() HITL.",
            "2. Tabla longitudinal interactiva: analitos vinculados + clic directo para abrir visor lado a lado (datos estructurados + texto original + descarga del archivo fuente).",
            "3. Agenda con Calendario Mensual visual (.ics) + Agente Longitudinal (5/5 OK): Ficha Pre-Consulta por especialidad dinámica (Skill on-demand + guardrail clínico).",
            "4. MLflow UI (localhost:5000): 4 benchmarks trazados (test 40 docs, MEDDOCAN 15 casos, Synthea 10 años v0->v1 y Agente Longitudinal).",
        ],
        accent=TEAL,
        font_size=11.5,
    )
    _add_card(
        s10,
        6.8,
        1.35,
        5.9,
        5.35,
        "Qué Haríamos Distinto y Próximos Pasos",
        [
            "Map-Reduce con Send() en LangGraph: paralelizar extracción página por página en protocolos reales largos (>5 págs) sobre modelos locales 7B.",
            "Visión / VLM local: soportar fotos de órdenes médicas manuscritas y PDFs escaneados sin capa de texto.",
            "Evaluación narrativa: LLM-as-a-Judge calibrado con Kappa de Cohen sobre consultas e informes de imágenes.",
            "Sincronización local cifrada con Gmail y Google Calendar (aprovechando el filtro de ruido ya validado en bandeja real).",
        ],
        accent=NAVY,
        font_size=12,
    )

    OUT_PPTX.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(OUT_PPTX))
    return OUT_PPTX


def main() -> None:
    c1, c2 = generate_charts()
    out = build_pptx(c1, c2)
    print(f"Gráficos generados: {c1}, {c2}")
    print(f"Presentación generada: {out}")


if __name__ == "__main__":
    main()
