"""Tests unitarios para normalización canónica bilingüe (AR + LOINC/UCUM)."""

from __future__ import annotations

import pytest

from clinitrace.normalization import canonicalize_analyte, canonicalize_unit


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Tirotrofina Ultrasensible", "TSH"),
        ("Glucose [Mass/volume] in Blood", "Glucemia"),
        ("Glucose [Mass/volume] in Urine by Test strip", "Glucosuria"),
        ("Hemoglobin A1c/Hemoglobin.total in Blood", "HbA1c"),
        ("Hemoglobin [Mass/volume] in Blood", "Hemoglobina"),
        ("Cholesterol in LDL [Mass/volume] in Serum or Plasma by Direct assay", "Colesterol LDL"),
        ("Cholesterol in HDL [Mass/volume] in Serum or Plasma", "Colesterol HDL"),
        ("Cholesterol [Mass/volume] in Serum or Plasma", "Colesterol Total"),
        ("Urea nitrogen [Mass/volume] in Blood", "Urea"),
        ("Nitrógeno ureico", "Urea"),
        ("Chloride [Moles/volume] in Blood", "Cloro"),
        ("Cloruro", "Cloro"),
        ("Tasa de filtración glomerular", "eGFR"),
        (
            "Glomerular filtration rate [Volume Rate/Area] in Serum or Plasma by Creatinine-based formula (MDRD)/1.73 sq M",
            "eGFR",
        ),
        ("Alanine aminotransferase [Enzymatic activity/volume] in Serum or Plasma", "TGP (ALT)"),
        ("Aspartate aminotransferase [Enzymatic activity/volume] in Serum or Plasma", "TGO (AST)"),
    ],
)
def test_canonicalize_analyte_loinc_and_spanish(raw: str, expected: str) -> None:
    assert canonicalize_analyte(raw) == expected


@pytest.mark.parametrize(
    ("raw_unit", "expected"),
    [
        ("10*3/uL", "x10^3/uL"),
        ("10^3/uL", "x10^3/uL"),
        ("mL/min/{1.73_m2}", "mL/min/1.73m2"),
        ("mmol/l", "mmol/L"),
        ("ph", "pH"),
        ("µUI/mL", "uUI/mL"),
    ],
)
def test_canonicalize_unit_ucum(raw_unit: str, expected: str) -> None:
    assert canonicalize_unit(raw_unit) == expected
