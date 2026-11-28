"""Generador sintético reproducible de documentos clínicos argentinos + Ground Truth.

Genera un corpus heterogéneo con partición congelada dev/test, múltiples formatos
de laboratorios y centros ficticios, sinónimos de analitos, ruido tipo OCR,
metadata faltante controlada (con contexto simulado del paciente para evaluar HITL),
documentos irrelevantes (ruido) y opcionalmente PDFs reales con reportlab.
"""

from __future__ import annotations

import hashlib
import json
import random
from collections import Counter
from datetime import date, timedelta
from pathlib import Path
from typing import Any

from clinitrace.normalization import compute_lab_flag
from clinitrace.schemas import (
    ClinicalDocumentRecord,
    DocumentCategory,
    GroundTruthDocument,
    LabFlag,
    LabResultItem,
    RawDocument,
)

PATIENT_NAME = "MENDOZA, VALERIA SOLEDAD"
PATIENT_DNI = "99.111.222"

LAB_PROVIDERS = [
    ("Laboratorio BioSur", "biosur_tabular", "resultados@labbiosur.com.ar"),
    ("Centro Diagnóstico Norte", "norte_compacto", "informes@cdnorte.com.ar"),
    ("Hospital Universitario Central", "hospital_mail", "portalpacientes@huc.edu.ar"),
    ("Instituto Bioquímico Austral", "austral_pipes", "no-reply@bioaustral.com.ar"),
    ("Laboratorio Rossi-Hidalgo (Sintético)", "comparativo_historico", "protocolos@labrh-sintetico.com.ar"),
]

IMAGING_PROVIDERS = [
    ("Instituto de Imágenes Oeste", "imagenes_narrativo", "informes@imagenesoeste.com.ar"),
    ("Centro Diagnóstico Norte", "imagenes_narrativo", "imagenes@cdnorte.com.ar"),
    ("Hospital Universitario Central", "hospital_mail", "diagnostico@huc.edu.ar"),
]

PHYSICIANS = [
    ("Dra. Carolina Gómez", "Endocrinología"),
    ("Dr. Martín Salgado", "Clínica Médica"),
    ("Dra. Luciana Peralta", "Hematología"),
    ("Dr. Esteban Roldán", "Ginecología"),
    ("Dra. Sofía Benítez", "Cardiología"),
]

# Catálogo clínico realista (analito canónico, variantes locales, unidad, ref_min, ref_max, rango normal, rango alterado)
ANALYTE_SPECS: dict[str, dict[str, Any]] = {
    "TSH": {
        "aliases": ["TSH", "Tirotrofina", "TSH Ultrasensible", "Tirotrofina Ultrasensible"],
        "unit": "uUI/mL",
        "ref_min": 0.40,
        "ref_max": 4.00,
        "normal_range": (0.9, 3.6),
        "abnormal_values": [5.45, 6.80, 7.35, 0.18, 4.92],
        "decimals": 2,
    },
    "T4 Libre": {
        "aliases": ["T4 Libre", "Tiroxina Libre (FT4)", "FT4", "T4L"],
        "unit": "ng/dL",
        "ref_min": 0.80,
        "ref_max": 1.80,
        "normal_range": (0.92, 1.55),
        "abnormal_values": [0.64, 0.71, 2.12],
        "decimals": 2,
    },
    "Anti-TPO": {
        "aliases": ["Anti-TPO", "Anticuerpos Antiperoxidasa Tiroidea", "ATPO"],
        "unit": "UI/mL",
        "ref_min": 0.0,
        "ref_max": 34.0,
        "normal_range": (5.0, 22.0),
        "abnormal_values": [145.0, 218.5, 89.2],
        "decimals": 1,
    },
    "Hemoglobina": {
        "aliases": ["Hemoglobina", "Hb", "HGB"],
        "unit": "g/dL",
        "ref_min": 12.0,
        "ref_max": 16.0,
        "normal_range": (12.3, 14.8),
        "abnormal_values": [10.4, 11.1, 11.5],
        "decimals": 1,
    },
    "Hematocrito": {
        "aliases": ["Hematocrito", "Hto", "HCT"],
        "unit": "%",
        "ref_min": 36.0,
        "ref_max": 46.0,
        "normal_range": (37.2, 43.5),
        "abnormal_values": [32.8, 34.1],
        "decimals": 1,
    },
    "Leucocitos": {
        "aliases": ["Leucocitos", "Glóbulos Blancos", "Recuento de Leucocitos"],
        "unit": "/mm3",
        "ref_min": 4000.0,
        "ref_max": 10000.0,
        "normal_range": (4800.0, 8900.0),
        "abnormal_values": [11800.0, 3400.0],
        "decimals": 0,
    },
    "Ferritina": {
        "aliases": ["Ferritina", "Ferritina Sérica"],
        "unit": "ng/mL",
        "ref_min": 15.0,
        "ref_max": 150.0,
        "normal_range": (28.0, 95.0),
        "abnormal_values": [8.4, 11.2, 13.0],
        "decimals": 1,
    },
    "Vitamina D": {
        "aliases": ["Vitamina D", "25-OH Vitamina D", "Vitamina D Total"],
        "unit": "ng/mL",
        "ref_min": 30.0,
        "ref_max": 100.0,
        "normal_range": (34.0, 62.0),
        "abnormal_values": [16.5, 21.3, 24.8],
        "decimals": 1,
    },
    "Vitamina B12": {
        "aliases": ["Vitamina B12", "Cianocobalamina"],
        "unit": "pg/mL",
        "ref_min": 200.0,
        "ref_max": 900.0,
        "normal_range": (310.0, 650.0),
        "abnormal_values": [165.0, 182.0],
        "decimals": 0,
    },
    "Glucemia": {
        "aliases": ["Glucemia", "Glucosa en ayunas", "Glucemia Basal"],
        "unit": "mg/dL",
        "ref_min": 70.0,
        "ref_max": 100.0,
        "normal_range": (78.0, 96.0),
        "abnormal_values": [112.0, 118.0, 64.0],
        "decimals": 0,
    },
    "HbA1c": {
        "aliases": ["HbA1c", "Hemoglobina Glicosilada", "Hemoglobina Glicosilada A1c"],
        "unit": "%",
        "ref_min": 4.0,
        "ref_max": 5.6,
        "normal_range": (4.8, 5.4),
        "abnormal_values": [6.1, 5.9],
        "decimals": 1,
    },
    "Insulina Basal": {
        "aliases": ["Insulina Basal", "Insulinemia Basal", "Insulina"],
        "unit": "uUI/mL",
        "ref_min": 2.6,
        "ref_max": 24.9,
        "normal_range": (6.0, 18.0),
        "abnormal_values": [28.4, 31.2],
        "decimals": 1,
    },
    "Colesterol Total": {
        "aliases": ["Colesterol Total"],
        "unit": "mg/dL",
        "ref_min": 0.0,
        "ref_max": 200.0,
        "normal_range": (155.0, 192.0),
        "abnormal_values": [224.0, 238.0],
        "decimals": 0,
    },
    "Colesterol LDL": {
        "aliases": ["Colesterol LDL", "LDL-Colesterol", "LDL Colesterol"],
        "unit": "mg/dL",
        "ref_min": 0.0,
        "ref_max": 130.0,
        "normal_range": (82.0, 118.0),
        "abnormal_values": [148.0, 162.0],
        "decimals": 0,
    },
    "Creatinina": {
        "aliases": ["Creatinina", "Creatinina Sérica"],
        "unit": "mg/dL",
        "ref_min": 0.55,
        "ref_max": 1.05,
        "normal_range": (0.65, 0.92),
        "abnormal_values": [1.24, 1.31],
        "decimals": 2,
    },
    "Prolactina": {
        "aliases": ["Prolactina", "Prolactina Sérica"],
        "unit": "ng/mL",
        "ref_min": 4.8,
        "ref_max": 23.3,
        "normal_range": (8.5, 19.2),
        "abnormal_values": [34.6, 42.1],
        "decimals": 1,
    },
    "Cortisol Matutino": {
        "aliases": ["Cortisol Matutino", "Cortisol AM", "Cortisol 8 hs"],
        "unit": "ug/dL",
        "ref_min": 6.2,
        "ref_max": 19.4,
        "normal_range": (9.0, 16.8),
        "abnormal_values": [23.8, 4.9],
        "decimals": 1,
    },
    "pH Urinario": {
        "aliases": ["pH Urinario", "pH en orina"],
        "unit": "pH",
        "ref_min": 5.0,
        "ref_max": 7.5,
        "normal_range": (5.5, 6.8),
        "abnormal_values": [8.0],
        "decimals": 1,
    },
}

LAB_PANELS: list[tuple[str, str, list[str]]] = [
    ("Perfil Tiroideo Completo", "Endocrinología", ["TSH", "T4 Libre", "Anti-TPO"]),
    ("Hemograma y Perfil Ferrocinético", "Hematología", ["Hemoglobina", "Hematocrito", "Leucocitos", "Ferritina"]),
    ("Control Metabólico y Vitamínico", "Clínica Médica", ["Glucemia", "HbA1c", "Insulina Basal", "Vitamina D", "Vitamina B12"]),
    ("Perfil Lipídico y Renal", "Cardiología", ["Colesterol Total", "Colesterol LDL", "Creatinina"]),
    ("Perfil Hormonal Basal", "Endocrinología", ["TSH", "Prolactina", "Cortisol Matutino", "Vitamina D"]),
    ("Rutina General y Orina", "Clínica Médica", ["Hemoglobina", "Glucemia", "Creatinina", "pH Urinario"]),
    (
        "Chequeo Integral Multipágina (Endocrino + Hemato + Metabólico)",
        "Clínica Médica",
        [
            "TSH",
            "T4 Libre",
            "Hemoglobina",
            "Hematocrito",
            "Leucocitos",
            "Ferritina",
            "Vitamina D",
            "Glucemia",
            "HbA1c",
            "Creatinina",
        ],
    ),
]

IMAGING_TEMPLATES: list[dict[str, Any]] = [
    {
        "title": "Ecografía Tiroidea con Doppler Color",
        "specialty": "Endocrinología",
        "findings": [
            "Glándula tiroides de tamaño conservado y ecoestructura heterogénea difusa.",
            "En lóbulo derecho se observa nódulo sólido hipoecoico de 7 x 5 mm, bordes regulares, sin microcalcificaciones (TI-RADS 3).",
            "No se evidencian adenopatías cervicales patológicas.",
        ],
        "followups": ["Control ecográfico en 6 meses según criterio de especialista."],
    },
    {
        "title": "Ecografía Abdominal Completa",
        "specialty": "Clínica Médica",
        "findings": [
            "Hígado de tamaño normal con leve incremento difuso de la ecogenicidad.",
            "Vesícula biliar de paredes finas sin imágenes litiásicas.",
            "Riñones de forma, tamaño y relación córtico-medular conservada.",
        ],
        "followups": ["Correlacionar con perfil hepático y metabólico."],
    },
    {
        "title": "Resonancia Magnética de Hipófisis con Contraste",
        "specialty": "Endocrinología",
        "findings": [
            "Hipófisis de dimensiones conservadas, altura glandular de 6 mm.",
            "Tallo hipofisario centrado sin desviaciones.",
            "No se observan lesiones focales intra ni supraselares tras administración de gadolinio.",
        ],
        "followups": ["Evaluación en consulta con Endocrinología junto con perfil hormonal."],
    },
    {
        "title": "Ecocardiograma Doppler Color",
        "specialty": "Cardiología",
        "findings": [
            "Ventrículo izquierdo de diámetros y espesores conservados, FEVI estimada 64%.",
            "Válvulas cardíacas de morfología y apertura normal sin regurgitaciones significativas.",
            "Pericardio libre sin derrame.",
        ],
        "followups": ["Control cardiológico anual."],
    },
]

CONSULTATION_TEMPLATES: list[dict[str, Any]] = [
    {
        "title": "Consulta de Seguimiento Endocrinológico",
        "specialty": "Endocrinología",
        "findings": [
            "Paciente refiere fatiga vespertina leve y caída capilar moderada en los últimos 2 meses.",
            "Examen físico: tiroides palpable no dolorosa, FC 72 lpm, TA 115/70 mmHg.",
            "Se revisan laboratorios previos y ecografía tiroidea.",
        ],
        "followups": [
            "Solicitar nuevo Perfil Tiroideo Completo (TSH, T4 Libre, Anti-TPO) en 8 semanas.",
            "Control con resultados en consultorio de Endocrinología.",
        ],
    },
    {
        "title": "Evaluación Clínica Integral",
        "specialty": "Clínica Médica",
        "findings": [
            "Consulta por controles generales y revisión de valores de ferritina y vitamina D.",
            "Buen estado general, peso estable, sin disnea ni palpitaciones.",
        ],
        "followups": [
            "Repetir Hemograma, Ferritina y 25-OH Vitamina D en 3 meses.",
            "Interconsulta con Hematología si persiste descenso de ferritina.",
        ],
    },
    {
        "title": "Control de Hematología",
        "specialty": "Hematología",
        "findings": [
            "Se evalúa hemograma y reservas de hierro (ferritina sérica).",
            "Sin signos de sangrado activo ni adenomegalias.",
        ],
        "followups": [
            "Laboratorio de control con hemograma y ferritina en 60 días.",
        ],
    },
]

NOISE_EMAILS: list[dict[str, str]] = [
    {
        "subject": "Promoción Chequeo Preventivo 20% OFF - Laboratorio BioSur",
        "sender": "marketing@labbiosur.com.ar",
        "body": (
            "Hola Valeria! Aprovechá este mes un 20% de descuento en chequeos deportivos "
            "y nutricionales particulares. Reservá online en nuestra web. "
            "Este mensaje es publicitario y no contiene resultados médicos."
        ),
    },
    {
        "subject": "Factura Electrónica B 0004-00081922 - Copago Consulta",
        "sender": "facturacion@cdnorte.com.ar",
        "body": (
            "Estimado paciente, adjuntamos comprobante fiscal por copago administrativo "
            "de $18.500 correspondiente al mes en curso. CAE 74918273619283. "
            "No requiere respuesta."
        ),
    },
    {
        "subject": "Encuesta de satisfacción - Tu opinión nos importa",
        "sender": "calidad@huc.edu.ar",
        "body": (
            "Queremos conocer tu experiencia en nuestra sala de espera. "
            "Completá esta breve encuesta de 2 minutos para ayudarnos a mejorar."
        ),
    },
    {
        "subject": "Presupuesto y Factura de Laboratorio - TSH, T4 Libre y Hemograma",
        "sender": "administracion@labbiosur.com.ar",
        "body": (
            "Estimada Valeria Mendoza: enviamos presupuesto administrativo para análisis particulares "
            "de TSH ($9.500), T4 Libre ($11.200) y Hemograma Completo ($8.400). Total: $29.100. "
            "Este correo corresponde únicamente a facturación y no incluye resultados bioquímicos."
        ),
    },
    {
        "subject": "Recordatorio Portal Pacientes - Cómo descargar tu Perfil Hormonal",
        "sender": "soporte@cdnorte.com.ar",
        "body": (
            "Te recordamos que podés ver instructivos de ayuno para Glucemia, Insulina Basal y "
            "Cortisol Matutino (8 hs de ayuno) en nuestra web. No contiene resultados médicos."
        ),
    },
]

MONTHS_ES = [
    "enero", "febrero", "marzo", "abril", "mayo", "junio",
    "julio", "agosto", "septiembre", "octubre", "noviembre", "diciembre",
]


def _format_date(d: date, style: str, rng: random.Random) -> str:
    if style == "biosur_tabular":
        return d.strftime("%d/%m/%Y")
    if style == "norte_compacto":
        return d.strftime("%d-%m-%Y")
    if style == "hospital_mail":
        return f"{d.day} de {MONTHS_ES[d.month - 1]} de {d.year}"
    return rng.choice([d.strftime("%d/%m/%Y"), d.isoformat()])


def _format_num(val: float, decimals: int, use_comma: bool) -> str:
    s = f"{val:.{decimals}f}"
    return s.replace(".", ",") if use_comma else s


def _inject_ocr_noise(text: str, rng: random.Random) -> str:
    """Inyecta ruido realista de extracción PDF/OCR sin destruir los valores numéricos."""
    lines = text.splitlines()
    noisy_lines: list[str] = []
    for idx, line in enumerate(lines):
        if idx > 0 and idx % 9 == 0:
            noisy_lines.append("Pag. 1/2 --- Documento generado electrónicamente ---")
        # Simular espacios irregulares en columnas
        if "  " in line and rng.random() < 0.4:
            line = line.replace("  ", "   ")
        noisy_lines.append(line)
    return "\n".join(noisy_lines)


def _build_lab_doc(
    doc_id: str,
    split: str,
    study_d: date,
    rng: random.Random,
    force_missing_meta: bool,
    force_ocr_noise: bool,
) -> GroundTruthDocument:
    panel_title, default_specialty, analytes = rng.choice(LAB_PANELS)
    provider_name, template_style, sender = rng.choice(LAB_PROVIDERS)
    matching_docs = [p for p in PHYSICIANS if p[1] == default_specialty]
    physician, specialty = rng.choice(matching_docs if matching_docs else PHYSICIANS)
    use_comma = template_style in ("biosur_tabular", "austral_pipes", "comparativo_historico")
    date_str = _format_date(study_d, template_style, rng)
    prev_date = study_d - timedelta(days=rng.randint(90, 180))
    prev_date_str = prev_date.strftime("%d/%m/%Y")

    items: list[LabResultItem] = []
    result_lines: list[str] = []

    for canonical in analytes:
        spec = ANALYTE_SPECS[canonical]
        raw_name = rng.choice(spec["aliases"])
        is_abnormal = rng.random() < 0.35
        if is_abnormal:
            val = float(rng.choice(spec["abnormal_values"]))
        else:
            lo, hi = spec["normal_range"]
            val = round(rng.uniform(lo, hi), spec["decimals"])
            if spec["decimals"] == 0:
                val = float(int(round(val)))

        val_str = _format_num(val, spec["decimals"], use_comma)
        rmin_str = _format_num(spec["ref_min"], spec["decimals"], use_comma)
        rmax_str = _format_num(spec["ref_max"], spec["decimals"], use_comma)
        unit = spec["unit"]
        ref_text = f"{rmin_str} - {rmax_str} {unit}" if spec["ref_min"] > 0 else f"Hasta {rmax_str} {unit}"
        flag = compute_lab_flag(val, spec["ref_min"], spec["ref_max"])
        flag_marker = " (*)" if flag in (LabFlag.ALTO, LabFlag.BAJO) else ""

        if template_style == "comparativo_historico":
            # Valor histórico distractor distinto al actual (típico de laboratorios argentinos reales)
            prev_val = round(val * rng.uniform(0.75, 1.35), spec["decimals"])
            if abs(prev_val - val) < 0.05:
                prev_val = round(val + 0.4, spec["decimals"])
            if spec["decimals"] == 0:
                prev_val = float(int(round(prev_val)))
            prev_val_str = _format_num(prev_val, spec["decimals"], use_comma)
            line = (
                f"{raw_name:<30} | Actual: {val_str}{flag_marker} {unit} "
                f"| Anterior ({prev_date_str}): {prev_val_str} {unit} | VR: {ref_text}"
            )
        elif template_style == "biosur_tabular":
            line = f"{raw_name:<34} {val_str}{flag_marker} {unit}    VR: {ref_text}"
        elif template_style == "norte_compacto":
            line = f"{raw_name}: {val_str} {unit} (Ref: {rmin_str} a {rmax_str}){flag_marker}"
        elif template_style == "austral_pipes":
            line = f"| {raw_name} | {val_str} | {unit} | {ref_text} |"
        else:
            line = f"- {raw_name} -> Resultado: {val_str} {unit} [Valores de referencia: {ref_text}]"

        result_lines.append(line)
        items.append(
            LabResultItem(
                analyte_raw=raw_name,
                analyte_canonical=canonical,
                value=val,
                value_text=val_str,
                unit=unit,
                ref_min=spec["ref_min"],
                ref_max=spec["ref_max"],
                ref_text=ref_text,
                flag=flag,
                source_quote=line,
                confidence=0.95,
            )
        )

    header_lines = [
        f"{provider_name.upper()}",
        f"INFORME DE RESULTADOS - {panel_title}",
        f"Paciente: {PATIENT_NAME} | DNI: {PATIENT_DNI}",
        f"Fecha de extracción: {date_str}",
    ]
    missing_meta: list[str] = []
    expected_physician: str | None = physician
    expected_specialty: str | None = specialty
    sim_context: str | None = None

    if force_missing_meta:
        missing_meta = ["ordering_physician", "specialty"]
        expected_physician = None
        expected_specialty = None
        sim_context = (
            f"Este estudio me lo pidió {physician} de {specialty} para el control periódico."
        )
    else:
        header_lines.append(f"Médico solicitante: {physician} ({specialty})")

    body = "\n".join(header_lines) + "\n\nRESULTADOS:\n" + "\n".join(result_lines)
    body += "\n\nValidado bioquímicamente. Conservar para control con su médico tratante."

    if force_ocr_noise:
        body = _inject_ocr_noise(body, rng)

    out_of_range = [i.analyte_canonical for i in items if i.flag in (LabFlag.ALTO, LabFlag.BAJO)]
    summary = (
        f"{panel_title} realizado el {study_d.isoformat()} en {provider_name}. "
        + (
            f"Valores fuera de rango reportados: {', '.join(out_of_range)}."
            if out_of_range
            else "Todos los analitos reportados dentro de rango de referencia."
        )
    )

    return GroundTruthDocument(
        doc_id=doc_id,
        split=split,  # type: ignore[arg-type]
        template_style=template_style,
        has_ocr_noise=force_ocr_noise,
        has_missing_metadata=force_missing_meta,
        raw_document=RawDocument(
            doc_id=doc_id,
            filename=f"{doc_id}.pdf",
            raw_text=body,
            source_channel="pdf" if template_style != "hospital_mail" else "email_text",
            received_date=(study_d + timedelta(days=1)).isoformat(),
            sender=sender,
        ),
        expected=ClinicalDocumentRecord(
            category=DocumentCategory.LABORATORIO,
            study_date=study_d.isoformat(),
            provider_name=provider_name,
            specialty=expected_specialty,
            ordering_physician=expected_physician,
            study_title=panel_title,
            summary=summary,
            lab_results=items,
            key_findings=[],
            recommended_followups=[],
            missing_metadata=missing_meta,
            overall_confidence=0.95,
            is_relevant_clinical=True,
        ),
        simulated_user_context=sim_context,
    )


def _build_imaging_doc(
    doc_id: str,
    split: str,
    study_d: date,
    rng: random.Random,
    force_missing_meta: bool,
    force_ocr_noise: bool,
) -> GroundTruthDocument:
    tpl = rng.choice(IMAGING_TEMPLATES)
    provider_name, template_style, sender = rng.choice(IMAGING_PROVIDERS)
    matching_docs = [p for p in PHYSICIANS if p[1] == tpl["specialty"]]
    physician, specialty = rng.choice(matching_docs if matching_docs else PHYSICIANS)
    date_str = _format_date(study_d, template_style, rng)

    lines = [
        f"{provider_name.upper()}",
        f"INFORME DE ESTUDIO: {tpl['title']}",
        f"Paciente: {PATIENT_NAME} | DNI: {PATIENT_DNI}",
        f"Fecha del estudio: {date_str}",
    ]
    missing_meta: list[str] = []
    expected_physician: str | None = physician
    expected_specialty: str | None = specialty
    sim_context: str | None = None

    if force_missing_meta:
        missing_meta = ["ordering_physician"]
        expected_physician = None
        sim_context = f"La orden me la hizo {physician} ({specialty})."
    else:
        lines.append(f"Médico derivante: {physician} - Servicio de {specialty}")

    lines.append("\nHALLAZGOS:")
    for f in tpl["findings"]:
        lines.append(f"- {f}")
    lines.append("\nSUGERENCIAS / SEGUIMIENTO:")
    for s in tpl["followups"]:
        lines.append(f"- {s}")

    body = "\n".join(lines)
    if force_ocr_noise:
        body = _inject_ocr_noise(body, rng)

    return GroundTruthDocument(
        doc_id=doc_id,
        split=split,  # type: ignore[arg-type]
        template_style=template_style,
        has_ocr_noise=force_ocr_noise,
        has_missing_metadata=force_missing_meta,
        raw_document=RawDocument(
            doc_id=doc_id,
            filename=f"{doc_id}.pdf",
            raw_text=body,
            source_channel="pdf",
            received_date=(study_d + timedelta(days=2)).isoformat(),
            sender=sender,
        ),
        expected=ClinicalDocumentRecord(
            category=DocumentCategory.IMAGEN_O_ESTUDIO,
            study_date=study_d.isoformat(),
            provider_name=provider_name,
            specialty=expected_specialty,
            ordering_physician=expected_physician,
            study_title=tpl["title"],
            summary=f"{tpl['title']} en {provider_name} ({study_d.isoformat()}).",
            lab_results=[],
            key_findings=list(tpl["findings"]),
            recommended_followups=list(tpl["followups"]),
            missing_metadata=missing_meta,
            overall_confidence=0.92,
            is_relevant_clinical=True,
        ),
        simulated_user_context=sim_context,
    )


def _build_consultation_doc(
    doc_id: str,
    split: str,
    study_d: date,
    rng: random.Random,
    force_missing_meta: bool,
) -> GroundTruthDocument:
    tpl = rng.choice(CONSULTATION_TEMPLATES)
    matching_docs = [p for p in PHYSICIANS if p[1] == tpl["specialty"]]
    physician, specialty = rng.choice(matching_docs if matching_docs else PHYSICIANS)
    provider_name = "Consultorio Integral Belgrano"
    date_str = study_d.strftime("%d/%m/%Y")

    lines = [
        f"{provider_name.upper()} — RESUMEN DE CONSULTA",
        f"Fecha: {date_str}",
        f"Paciente: {PATIENT_NAME}",
        f"Especialidad: {specialty}",
    ]
    missing_meta: list[str] = []
    expected_physician: str | None = physician
    sim_context: str | None = None
    if force_missing_meta:
        missing_meta = ["ordering_physician"]
        expected_physician = None
        sim_context = f"Me atendió {physician} en {provider_name}."
    else:
        lines.append(f"Profesional: {physician}")

    lines.append("\nEVOLUCIÓN:")
    for f in tpl["findings"]:
        lines.append(f"* {f}")
    lines.append("\nINDICACIONES / ESTUDIOS SOLICITADOS:")
    for s in tpl["followups"]:
        lines.append(f"* {s}")

    return GroundTruthDocument(
        doc_id=doc_id,
        split=split,  # type: ignore[arg-type]
        template_style="consultorio_nota",
        has_ocr_noise=False,
        has_missing_metadata=force_missing_meta,
        raw_document=RawDocument(
            doc_id=doc_id,
            filename=f"{doc_id}.txt",
            raw_text="\n".join(lines),
            source_channel="email_text",
            received_date=study_d.isoformat(),
            sender="turnos@consultoriointegral.com.ar",
        ),
        expected=ClinicalDocumentRecord(
            category=DocumentCategory.CONSULTA_MEDICA,
            study_date=study_d.isoformat(),
            provider_name=provider_name,
            specialty=specialty,
            ordering_physician=expected_physician,
            study_title=tpl["title"],
            summary=f"{tpl['title']} ({specialty}, {study_d.isoformat()}).",
            lab_results=[],
            key_findings=list(tpl["findings"]),
            recommended_followups=list(tpl["followups"]),
            missing_metadata=missing_meta,
            overall_confidence=0.92,
            is_relevant_clinical=True,
        ),
        simulated_user_context=sim_context,
    )


def _build_appointment_doc(
    doc_id: str,
    split: str,
    study_d: date,
    rng: random.Random,
) -> GroundTruthDocument:
    physician, specialty = rng.choice(PHYSICIANS)
    hour = rng.choice(["09:30", "11:00", "14:15", "16:30", "18:00"])
    appt_iso = f"{study_d.isoformat()}T{hour}:00"
    provider_name = rng.choice(["Consultorio Integral Belgrano", "Hospital Universitario Central"])

    body = (
        f"Asunto: Confirmación de turno médico - {specialty}\n"
        f"Estimada Valeria Mendoza,\n"
        f"Le confirmamos su turno en {provider_name}:\n"
        f"- Especialidad: {specialty}\n"
        f"- Profesional: {physician}\n"
        f"- Fecha y hora: {study_d.strftime('%d/%m/%Y')} a las {hour} hs\n"
        f"Por favor concurrir 15 minutos antes con estudios previos y credencial."
    )

    return GroundTruthDocument(
        doc_id=doc_id,
        split=split,  # type: ignore[arg-type]
        template_style="turno_email",
        has_ocr_noise=False,
        has_missing_metadata=False,
        raw_document=RawDocument(
            doc_id=doc_id,
            filename=f"{doc_id}.txt",
            raw_text=body,
            source_channel="email_text",
            received_date=(study_d - timedelta(days=7)).isoformat(),
            sender="turnos@saludportal.com.ar",
        ),
        expected=ClinicalDocumentRecord(
            category=DocumentCategory.TURNO_O_ADMINISTRATIVO,
            study_date=study_d.isoformat(),
            provider_name=provider_name,
            specialty=specialty,
            ordering_physician=physician,
            study_title=f"Turno {specialty} - {physician}",
            summary=f"Turno confirmado con {physician} ({specialty}) el {study_d.isoformat()} {hour}.",
            appointment_datetime=appt_iso,
            missing_metadata=[],
            overall_confidence=0.95,
            is_relevant_clinical=True,
        ),
    )


def _build_noise_doc(
    doc_id: str,
    split: str,
    study_d: date,
    rng: random.Random,
) -> GroundTruthDocument:
    noise = rng.choice(NOISE_EMAILS)
    body = f"Asunto: {noise['subject']}\nFecha: {study_d.strftime('%d/%m/%Y')}\n\n{noise['body']}"
    return GroundTruthDocument(
        doc_id=doc_id,
        split=split,  # type: ignore[arg-type]
        template_style="ruido_email",
        has_ocr_noise=False,
        has_missing_metadata=False,
        raw_document=RawDocument(
            doc_id=doc_id,
            filename=f"{doc_id}.txt",
            raw_text=body,
            source_channel="email_text",
            received_date=study_d.isoformat(),
            sender=noise["sender"],
        ),
        expected=ClinicalDocumentRecord(
            category=DocumentCategory.RUIDO_O_IRRELEVANTE,
            study_date=None,
            provider_name=None,
            specialty=None,
            ordering_physician=None,
            study_title=noise["subject"],
            summary="Correo administrativo o promocional sin información clínica relevante.",
            missing_metadata=[],
            overall_confidence=0.95,
            is_relevant_clinical=False,
        ),
    )


def _render_pdf(text: str, out_path: Path) -> None:
    """Genera un PDF real a partir del texto sintético usando reportlab."""
    from reportlab.lib.pagesizes import A4
    from reportlab.pdfgen import canvas

    out_path.parent.mkdir(parents=True, exist_ok=True)
    c = canvas.Canvas(str(out_path), pagesize=A4)
    _, height = A4
    y = height - 45
    c.setFont("Courier", 9)
    for line in text.splitlines():
        if y < 50:
            c.showPage()
            c.setFont("Courier", 9)
            y = height - 45
        c.drawString(40, y, line[:105])
        y -= 13
    c.save()


def generate_split(
    split: str,
    n_labs: int,
    n_imaging: int,
    n_consults: int,
    n_appointments: int,
    n_noise: int,
    rng: random.Random,
    start_date: date,
) -> list[GroundTruthDocument]:
    docs: list[GroundTruthDocument] = []
    counter = 1
    current_date = start_date

    def next_id(prefix: str) -> str:
        nonlocal counter
        did = f"{split}_{prefix}_{counter:03d}"
        counter += 1
        return did

    for i in range(n_labs):
        current_date += timedelta(days=rng.randint(5, 16))
        docs.append(
            _build_lab_doc(
                doc_id=next_id("lab"),
                split=split,
                study_d=current_date,
                rng=rng,
                force_missing_meta=(i % 3 == 0),
                force_ocr_noise=(i % 3 == 1),
            )
        )

    for i in range(n_imaging):
        current_date += timedelta(days=rng.randint(7, 20))
        docs.append(
            _build_imaging_doc(
                doc_id=next_id("img"),
                split=split,
                study_d=current_date,
                rng=rng,
                force_missing_meta=(i % 2 == 0),
                force_ocr_noise=(i % 3 == 0),
            )
        )

    for i in range(n_consults):
        current_date += timedelta(days=rng.randint(7, 18))
        docs.append(
            _build_consultation_doc(
                doc_id=next_id("cons"),
                split=split,
                study_d=current_date,
                rng=rng,
                force_missing_meta=(i % 2 == 1),
            )
        )

    for _ in range(n_appointments):
        current_date += timedelta(days=rng.randint(4, 14))
        docs.append(
            _build_appointment_doc(
                doc_id=next_id("turno"),
                split=split,
                study_d=current_date,
                rng=rng,
            )
        )

    for _ in range(n_noise):
        current_date += timedelta(days=rng.randint(2, 10))
        docs.append(
            _build_noise_doc(
                doc_id=next_id("ruido"),
                split=split,
                study_d=current_date,
                rng=rng,
            )
        )

    rng.shuffle(docs)
    return docs


def audit_dataset(docs: list[GroundTruthDocument]) -> dict[str, Any]:
    """Evalúa calidad, balance y ausencia de fugas del generador sintético."""
    by_split = Counter(d.split for d in docs)
    by_category = Counter(d.expected.category.value for d in docs)
    by_template = Counter(d.template_style for d in docs)

    dev_hashes = {
        hashlib.sha256(d.raw_document.raw_text.encode("utf-8")).hexdigest()
        for d in docs
        if d.split == "dev"
    }
    test_hashes = {
        hashlib.sha256(d.raw_document.raw_text.encode("utf-8")).hexdigest()
        for d in docs
        if d.split == "test"
    }
    overlap = len(dev_hashes & test_hashes)

    total_labs = sum(len(d.expected.lab_results) for d in docs)
    abnormal_labs = sum(
        1
        for d in docs
        for item in d.expected.lab_results
        if item.flag in (LabFlag.ALTO, LabFlag.BAJO)
    )
    ocr_docs = sum(1 for d in docs if d.has_ocr_noise)
    missing_meta_docs = sum(1 for d in docs if d.has_missing_metadata)

    return {
        "total_docs": len(docs),
        "splits": dict(by_split),
        "categories": dict(by_category),
        "templates": dict(by_template),
        "total_lab_analytes": total_labs,
        "abnormal_lab_analytes": abnormal_labs,
        "abnormal_rate": round(abnormal_labs / total_labs, 4) if total_labs else 0.0,
        "ocr_noise_docs": ocr_docs,
        "missing_metadata_docs": missing_meta_docs,
        "dev_test_exact_overlap": overlap,
    }


def generate_and_save_dataset(
    output_dir: Path,
    seed: int = 42,
    render_pdfs: bool = True,
) -> dict[str, Any]:
    """Genera splits congelados dev (30 docs) y test (40 docs) y los guarda en disco."""
    rng_dev = random.Random(seed)
    rng_test = random.Random(seed + 10_000)

    dev_docs = generate_split(
        split="dev",
        n_labs=14,
        n_imaging=5,
        n_consults=4,
        n_appointments=4,
        n_noise=3,
        rng=rng_dev,
        start_date=date(2025, 3, 1),
    )
    test_docs = generate_split(
        split="test",
        n_labs=18,
        n_imaging=7,
        n_consults=6,
        n_appointments=5,
        n_noise=4,
        rng=rng_test,
        start_date=date(2026, 1, 5),
    )

    all_docs = dev_docs + test_docs
    output_dir.mkdir(parents=True, exist_ok=True)

    for split_name, split_docs in (("dev", dev_docs), ("test", test_docs)):
        jsonl_path = output_dir / f"{split_name}.jsonl"
        with jsonl_path.open("w", encoding="utf-8") as fh:
            for d in split_docs:
                fh.write(d.model_dump_json() + "\n")

        if render_pdfs:
            pdf_dir = output_dir / "pdfs" / split_name
            for d in split_docs:
                if d.raw_document.source_channel == "pdf":
                    _render_pdf(d.raw_document.raw_text, pdf_dir / d.raw_document.filename)

    report = audit_dataset(all_docs)
    report["seed"] = seed
    (output_dir / "dataset_audit.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return report


def load_split(dataset_dir: Path, split: str) -> list[GroundTruthDocument]:
    jsonl_path = dataset_dir / f"{split}.jsonl"
    docs: list[GroundTruthDocument] = []
    with jsonl_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                docs.append(GroundTruthDocument.model_validate_json(line))
    return docs
