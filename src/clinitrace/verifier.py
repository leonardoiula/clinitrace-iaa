"""Verificador determinista (sensor Software 1.0) para grounding y seguridad clínica."""

from __future__ import annotations

import re

from clinitrace.normalization import (
    canonicalize_analyte,
    canonicalize_unit,
    compute_lab_flag,
    strip_accents,
)
from clinitrace.schemas import (
    ClinicalDocumentRecord,
    DocumentCategory,
    LabFlag,
    VerificationIssue,
    VerificationReport,
)

# Patrones que indican diagnóstico o prescripción propia del modelo (guardrail de seguridad)
UNSAFE_CLINICAL_PATTERNS = [
    r"\busted\s+tiene\b",
    r"\bpadece\s+de\b",
    r"\bdiagnostico\s+confirmado\s+de\b",
    r"\bdebe\s+tomar\b",
    r"\baumentar\s+la\s+dosis\b",
    r"\breducir\s+la\s+dosis\b",
    r"\bsuspender\s+la\s+medicacion\b",
    r"\brecomiendo\s+iniciar\b",
]


def _normalize_for_match(text: str) -> str:
    clean = strip_accents(text).lower()
    clean = re.sub(r"\s+", " ", clean)
    return clean.strip()


def _number_variants(value: float, value_text: str) -> set[str]:
    """Genera variantes textuales razonables (coma/punto decimal, ceros finales)."""
    variants = {value_text.strip(), value_text.strip().replace(".", ","), value_text.strip().replace(",", ".")}
    for fmt in ("{:.0f}", "{:.1f}", "{:.2f}", "{:.3f}", "{:g}"):
        s = fmt.format(value)
        variants.add(s)
        variants.add(s.replace(".", ","))
    # También variante con separador de miles (ej. 12.500 o 12500)
    if abs(value) >= 1000 and value.is_integer():
        iv = int(value)
        variants.add(f"{iv:,}".replace(",", "."))
        variants.add(f"{iv:,}")
    return {v for v in variants if v}


def is_value_grounded(value: float | None, value_text: str, raw_text: str) -> bool:
    """Verifica que el valor extraído aparezca literalmente (en alguna forma numérica) en raw_text."""
    norm_raw = _normalize_for_match(raw_text)
    if value is None:
        return _normalize_for_match(value_text) in norm_raw

    for variant in _number_variants(value, value_text):
        escaped = re.escape(variant.lower())
        # Evitar coincidencia dentro de otro número mayor (ej. 4 dentro de 145)
        pattern = rf"(?<![\d.,]){escaped}(?![\d.,])"
        if re.search(pattern, norm_raw):
            return True
    return False


def is_quote_grounded(quote: str, raw_text: str) -> bool:
    """Verifica que la cita textual exista en raw_text (exacta o >=75% overlap de tokens)."""
    norm_quote = _normalize_for_match(quote)
    if not norm_quote:
        return False
    norm_raw = _normalize_for_match(raw_text)
    if norm_quote in norm_raw:
        return True
    q_tokens = [t for t in re.findall(r"[a-z0-9.,]+", norm_quote) if len(t) >= 2]
    if not q_tokens:
        return False
    hits = sum(1 for tok in q_tokens if tok in norm_raw)
    return (hits / len(q_tokens)) >= 0.75


def check_clinical_safety_guardrail(text: str, raw_text: str = "") -> list[str]:
    """Detecta lenguaje diagnóstico o prescriptivo no respaldado literalmente en el documento."""
    norm_out = _normalize_for_match(text)
    norm_raw = _normalize_for_match(raw_text)
    violations: list[str] = []
    for pattern in UNSAFE_CLINICAL_PATTERNS:
        m = re.search(pattern, norm_out)
        if m and m.group(0) not in norm_raw:
            violations.append(f"Frase clínica no permitida detectada: '{m.group(0)}'")
    return violations


def normalize_record_in_place(record: ClinicalDocumentRecord) -> ClinicalDocumentRecord:
    """Aplica normalización canónica determinista de analitos, unidades y flags."""
    updated_items = []
    for item in record.lab_results:
        canonical = canonicalize_analyte(item.analyte_canonical or item.analyte_raw)
        unit = canonicalize_unit(item.unit)
        computed_flag = compute_lab_flag(item.value, item.ref_min, item.ref_max)
        flag = computed_flag if computed_flag != LabFlag.DESCONOCIDO else item.flag
        updated_items.append(
            item.model_copy(
                update={
                    "analyte_canonical": canonical,
                    "unit": unit,
                    "flag": flag,
                }
            )
        )
    return record.model_copy(update={"lab_results": updated_items})


def verify_clinical_record(
    record: ClinicalDocumentRecord,
    raw_text: str,
    confidence_threshold: float = 0.75,
) -> VerificationReport:
    """Sensor determinista de grounding, consistencia, seguridad clínica y política HITL."""
    issues: list[VerificationIssue] = []
    hitl_reasons: list[str] = []

    # 1. Guardrail de seguridad clínica sobre el resumen
    for msg in check_clinical_safety_guardrail(record.summary, raw_text):
        issues.append(VerificationIssue(severity="error", field="summary", message=msg))

    # 2. Si es ruido/irrelevante, no debe traer resultados de laboratorio
    if record.category == DocumentCategory.RUIDO_O_IRRELEVANTE:
        if record.lab_results:
            issues.append(
                VerificationIssue(
                    severity="error",
                    field="lab_results",
                    message="Documento clasificado como ruido pero contiene lab_results.",
                )
            )
        passed = not any(i.severity == "error" for i in issues)
        return VerificationReport(
            passed=passed,
            issues=issues,
            grounding_rate=1.0,
            needs_hitl=False,
            hitl_reasons=[],
        )

    # 3. Verificar grounding de analitos en laboratorios
    grounded_count = 0
    total_checks = 0

    if record.category == DocumentCategory.LABORATORIO and not record.lab_results:
        issues.append(
            VerificationIssue(
                severity="error",
                field="lab_results",
                message="Documento clasificado como laboratorio pero no se extrajo ningún analito.",
            )
        )

    for idx, item in enumerate(record.lab_results):
        total_checks += 1
        val_ok = is_value_grounded(item.value, item.value_text, raw_text)
        quote_ok = is_quote_grounded(item.source_quote, raw_text)
        if val_ok and quote_ok:
            grounded_count += 1
        if not val_ok:
            issues.append(
                VerificationIssue(
                    severity="error",
                    field=f"lab_results[{idx}].value",
                    message=(
                        f"Posible alucinación: el valor '{item.value_text}' para "
                        f"'{item.analyte_canonical}' no aparece en el texto fuente."
                    ),
                )
            )
        if not quote_ok:
            issues.append(
                VerificationIssue(
                    severity="error",
                    field=f"lab_results[{idx}].source_quote",
                    message=(
                        f"La cita '{item.source_quote}' para '{item.analyte_canonical}' "
                        "no coincide con el texto fuente."
                    ),
                )
            )
        # Consistencia de flag
        expected_flag = compute_lab_flag(item.value, item.ref_min, item.ref_max)
        if expected_flag != LabFlag.DESCONOCIDO and item.flag != expected_flag:
            issues.append(
                VerificationIssue(
                    severity="warning",
                    field=f"lab_results[{idx}].flag",
                    message=(
                        f"Flag inconsistente para {item.analyte_canonical}: "
                        f"extraído '{item.flag.value}', calculado '{expected_flag.value}'."
                    ),
                )
            )
        if item.confidence < confidence_threshold:
            hitl_reasons.append(
                f"Baja confianza ({item.confidence:.2f}) en analito '{item.analyte_canonical}'."
            )

    # 4. Verificar presencia de hallazgos en informes de imagen/consulta
    if record.category in (DocumentCategory.IMAGEN_O_ESTUDIO, DocumentCategory.CONSULTA_MEDICA):
        if not record.key_findings and not record.summary:
            issues.append(
                VerificationIssue(
                    severity="error",
                    field="key_findings",
                    message="Informe narrativo/consulta sin hallazgos ni resumen factual.",
                )
            )

    # 5. Política medible de disparo HITL por metadata contextual faltante
    if record.category in (
        DocumentCategory.LABORATORIO,
        DocumentCategory.IMAGEN_O_ESTUDIO,
        DocumentCategory.CONSULTA_MEDICA,
    ):
        if not record.study_date:
            hitl_reasons.append("Falta fecha del estudio (study_date).")
        if not record.specialty:
            hitl_reasons.append("Falta especialidad médica asociada (specialty).")
        if not record.ordering_physician:
            hitl_reasons.append("Falta médico solicitante o tratante (ordering_physician).")

    if record.overall_confidence < confidence_threshold:
        hitl_reasons.append(f"Confianza global baja ({record.overall_confidence:.2f}).")

    errors = [i for i in issues if i.severity == "error"]
    if errors:
        hitl_reasons.append(f"Persisten {len(errors)} error(es) de verificación.")

    grounding_rate = (grounded_count / total_checks) if total_checks > 0 else 1.0

    return VerificationReport(
        passed=len(errors) == 0,
        issues=issues,
        grounding_rate=round(grounding_rate, 4),
        needs_hitl=len(hitl_reasons) > 0,
        hitl_reasons=hitl_reasons,
    )
