"""Normalización canónica de analitos, unidades y cálculo determinista de flags."""

from __future__ import annotations

import re
import unicodedata

from clinitrace.schemas import LabFlag

# Mapa canónico de sinónimos habituales en laboratorios clínicos argentinos
ANALYTE_SYNONYMS: dict[str, str] = {
    "tsh": "TSH",
    "tirotrofina": "TSH",
    "tirotrofina ultrasensible": "TSH",
    "tsh ultrasensible": "TSH",
    "tsh (tirotrofina)": "TSH",
    "t4 libre": "T4 Libre",
    "t4l": "T4 Libre",
    "ft4": "T4 Libre",
    "tiroxina libre": "T4 Libre",
    "tiroxina libre (ft4)": "T4 Libre",
    "anti tpo": "Anti-TPO",
    "atpo": "Anti-TPO",
    "anticuerpos antiperoxidasa tiroidea": "Anti-TPO",
    "anticuerpos anti-tpo": "Anti-TPO",
    "hemoglobina": "Hemoglobina",
    "hb": "Hemoglobina",
    "hgb": "Hemoglobina",
    "hematocrito": "Hematocrito",
    "hto": "Hematocrito",
    "hct": "Hematocrito",
    "leucocitos": "Leucocitos",
    "globulos blancos": "Leucocitos",
    "recuento de leucocitos": "Leucocitos",
    "plaquetas": "Plaquetas",
    "recuento de plaquetas": "Plaquetas",
    "ferritina": "Ferritina",
    "ferritina serica": "Ferritina",
    "ferremia": "Ferremia",
    "hierro serico": "Ferremia",
    "vitamina d": "Vitamina D",
    "25-oh vitamina d": "Vitamina D",
    "25 oh vitamina d": "Vitamina D",
    "vitamina d total": "Vitamina D",
    "vitamina b12": "Vitamina B12",
    "cianocobalamina": "Vitamina B12",
    "glucemia": "Glucemia",
    "glucosa": "Glucemia",
    "glucosa en ayunas": "Glucemia",
    "glucemia basal": "Glucemia",
    "hba1c": "HbA1c",
    "hemoglobina glicosilada": "HbA1c",
    "hemoglobina glicosilada a1c": "HbA1c",
    "insulina": "Insulina Basal",
    "insulina basal": "Insulina Basal",
    "insulinemia basal": "Insulina Basal",
    "colesterol total": "Colesterol Total",
    "colesterol ldl": "Colesterol LDL",
    "ldl-colesterol": "Colesterol LDL",
    "ldl colesterol": "Colesterol LDL",
    "colesterol hdl": "Colesterol HDL",
    "hdl-colesterol": "Colesterol HDL",
    "trigliceridos": "Triglicéridos",
    "creatinina": "Creatinina",
    "creatinina serica": "Creatinina",
    "urea": "Urea",
    "uremia": "Urea",
    "tgo": "TGO (AST)",
    "ast": "TGO (AST)",
    "tgo (ast)": "TGO (AST)",
    "aspartato aminotransferasa": "TGO (AST)",
    "tgp": "TGP (ALT)",
    "alt": "TGP (ALT)",
    "tgp (alt)": "TGP (ALT)",
    "alanina aminotransferasa": "TGP (ALT)",
    "prolactina": "Prolactina",
    "prolactina serica": "Prolactina",
    "cortisol": "Cortisol Matutino",
    "cortisol matutino": "Cortisol Matutino",
    "cortisol am": "Cortisol Matutino",
    "cortisol 8 hs": "Cortisol Matutino",
    "ph urinario": "pH Urinario",
    "ph en orina": "pH Urinario",
    "densidad urinaria": "Densidad Urinaria",
    "proteinas en orina": "Proteínas en Orina",
    "proteinuria": "Proteínas en Orina",
    "eritrosedimentacion": "Eritrosedimentación (VSG)",
    "vsg": "Eritrosedimentación (VSG)",
    "pcr ultrasensible": "PCR Ultrasensible",
    "proteina c reactiva": "PCR Ultrasensible",
}

UNIT_SYNONYMS: dict[str, str] = {
    "mui/l": "mUI/L",
    "uiu/ml": "uUI/mL",
    "uui/ml": "uUI/mL",
    "µui/ml": "uUI/mL",
    "ng/dl": "ng/dL",
    "ng/ml": "ng/mL",
    "pg/ml": "pg/mL",
    "mg/dl": "mg/dL",
    "g/dl": "g/dL",
    "g/l": "g/L",
    "ug/dl": "ug/dL",
    "µg/dl": "ug/dL",
    "ui/ml": "UI/mL",
    "u/l": "U/L",
    "ui/l": "UI/L",
    "%": "%",
    "/mm3": "/mm3",
    "x10^3/ul": "x10^3/uL",
    "mm/h": "mm/h",
    "mm/1ra h": "mm/h",
    "mg/l": "mg/L",
}


def strip_accents(text: str) -> str:
    nfkd = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in nfkd if not unicodedata.combining(ch))


def normalize_key(text: str) -> str:
    clean = strip_accents(text).lower().strip()
    clean = re.sub(r"\s+", " ", clean)
    return clean


def canonicalize_analyte(raw_name: str) -> str:
    """Normaliza un nombre crudo de analito a su forma canónica."""
    key = normalize_key(raw_name)
    if key in ANALYTE_SYNONYMS:
        return ANALYTE_SYNONYMS[key]
    # Intentar sin paréntesis
    no_parens = re.sub(r"\s*\([^)]*\)", "", key).strip()
    if no_parens in ANALYTE_SYNONYMS:
        return ANALYTE_SYNONYMS[no_parens]
    # Buscar coincidencia parcial segura en claves largas
    for alias, canonical in sorted(ANALYTE_SYNONYMS.items(), key=lambda x: -len(x[0])):
        if len(alias) >= 4 and alias in key:
            return canonical
    return raw_name.strip()


def canonicalize_unit(raw_unit: str | None) -> str | None:
    if raw_unit is None:
        return None
    cleaned = raw_unit.strip()
    if not cleaned:
        return None
    key = strip_accents(cleaned).lower().replace(" ", "")
    return UNIT_SYNONYMS.get(key, cleaned)


def compute_lab_flag(
    value: float | None,
    ref_min: float | None,
    ref_max: float | None,
) -> LabFlag:
    """Calcula determinísticamente si un valor está alto, bajo o normal."""
    if value is None:
        return LabFlag.DESCONOCIDO
    if ref_min is None and ref_max is None:
        return LabFlag.DESCONOCIDO
    if ref_min is not None and value < ref_min:
        return LabFlag.BAJO
    if ref_max is not None and value > ref_max:
        return LabFlag.ALTO
    return LabFlag.NORMAL
