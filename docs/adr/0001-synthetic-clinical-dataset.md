# ADR 0001: Generador Sintético Verificado para Benchmark y Protección de PHI

- **Estado:** Aceptado
- **Fecha:** 2026-11-28

## Contexto
El proyecto nace de una necesidad real de organizar estudios médicos heterogéneos recibidos por correo electrónico. Sin embargo, los estudios clínicos contienen información de salud altamente sensible (PHI/PII) que no puede versionarse en GitHub ni enviarse a APIs gratuitas sin consentimiento y controles de privacidad, lo que además impediría la replicabilidad exigida por la cátedra.

## Decisión
Construir un **generador sintético reproducible de documentos clínicos argentinos** (`src/clinitrace/data/synthetic.py`) con semilla fija (`seed=42`) que produzca PDFs reales (`reportlab`) y textos tipo mail con heterogeneidad controlada (5 plantillas de laboratorios/centros ficticios, unidades variadas, sinónimos de analitos, ruido tipo OCR, metadata faltante y documentos de ruido/promocionales), emitiendo simultáneamente el **Ground Truth JSON exacto** con partición congelada `dev` / `test`.

Cualquier prueba exploratoria sobre documentos reales locales (ej. exportados desde Gmail) se restringe estrictamente a `data/private/` (excluido por `.gitignore`).

## Consecuencias
- **Positivas:** 100% privacidad, replicabilidad total en cualquier máquina/Docker, Ground Truth exacto para calcular `scoring_function` field-wise ponderada y tasas reales de alucinación.
- **Negativas / Trade-offs:** El generador pasa a ser parte del sistema y debe auditarse (diversidad, ausencia de fugas de plantillas triviales, cobertura de casos borde) para garantizar que la evaluación no sea artificialmente fácil.
