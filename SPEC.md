# SPEC.md — CliniTrace (TP Integrador IA Agéntica · UBA 2026)

## 1. Problema y Usuario Real

**Usuario identificable:** Paciente con seguimiento médico complejo (múltiples especialistas y estudios periódicos) y su acompañante/cuidador; secundariamente, el médico tratante en consulta.

**Problema:** Los estudios clínicos (sangre, hormonas, orina, informes de imágenes, evoluciones, órdenes médicas) llegan fragmentados por correo electrónico desde distintos laboratorios y centros de salud con formatos heterogéneos (PDFs tabulares rotos, narrativas libres, unidades y sinónimos distintos). Esto dificulta construir una historia clínica longitudinal coherente, vincular estudios con turnos médicos y obliga al profesional a re-tipear datos en consulta con alto riesgo de error.

**Por qué requiere un LLM y no Software 1.0:**
Cada laboratorio/institución usa layouts, encabezados, tablas partidas, siglas (`TSH` vs `Tirotrofina`, `HbA1c` vs `Hemoglobina glicosilada`) y unidades distintas (`ng/dL` vs `nmol/L`), además de informes narrativos libres en imágenes y consultas. Mantener parsers deterministas por proveedor es frágil e inviable. Sin embargo, el dominio salud tiene alto costo de error, por lo que el LLM debe operar rodeado de **sensores deterministas (grounding)**, **esquemas estrictos** y **confirmación humana (HITL)**.

---

## 2. Alcance y Qué Queda Explícitamente Fuera de Alcance

### Dentro del alcance (MVP Verificable)
1. **Ingesta y clasificación** de documentos clínicos heterogéneos (PDF y texto/mail): `laboratorio`, `imagen_o_estudio`, `consulta_medica`, `turno_o_administrativo`, `ruido_o_irrelevante`.
2. **Extracción estructurada y normalización** (analito canónico, valor numérico, unidad, rango de referencia, flag fuera de rango, hallazgos clave, fecha, proveedor) con cita textual obligatoria (`source_quote`) y nivel de confianza.
3. **Verificación automática en loop (LangGraph):** sensor determinista de *grounding* (verifica existencia del valor y cita en el documento fuente, coherencia de rangos y fechas) con tope `MAX_RETRIES = 2`.
4. **Human-in-the-Loop conversacional (`interrupt()` + Checkpointer SQLite):** pausa antes de escribir cuando falta metadata contextual (médico solicitante, especialidad, motivo) o persisten campos con baja confianza, permitiendo completar en lenguaje natural.
5. **Historia Clínica SQLite idempotente + Agenda de Turnos** (exportable a `.ics`) + **Agente Longitudinal ReAct** con tools y **Skill `ficha-preconsulta`**.
6. **Evaluación Software 3.0:** Generador sintético realista evaluado (`dev`/`test` fijos), `scoring_function` field-wise ponderada, comparación vs **Baseline zero-shot**, observabilidad en **MLflow Tracing** (tokens, latencia, costo por documento resuelto) y comparativa **API (Gemini) vs Inferencia Local (Ollama)**.

### Explícitamente FUERA de alcance
- **Cero diagnóstico médico y cero prescripción o ajuste de dosis** (guardrail estricto de seguridad clínica).
- Interpretación directa de imágenes médicas crudas (DICOM, placas, resonancias visuales): se procesan únicamente **informes textuales/PDF**.
- Integración productiva con historias clínicas hospitalarias (HL7/FHIR write-back).
- Subida o versionado de datos médicos reales (PHI/PII) al repositorio público (cualquier prueba con estudios reales de Gmail corre en `data/private/`, excluido por `.gitignore`, preferentemente con inferencia local).

---

## 3. Contratos (`input::type -> output::type`)

- **Flujo 1 (Ingesta):** `RawDocument(doc_id, filename, raw_text, source_channel) -> ExtractionResult(record: ClinicalDocumentRecord, verification_passed: bool, retries_used: int, hitl_triggered: bool, grounding_rate: float)`
- **Flujo 2 (Consulta/Agenda):** `UserQuery + ClinicalDB(SQLite) -> GroundedAnswer(markdown, citations[], guardrails_triggered: bool)`

---

## 4. Hipótesis Medible

> **H1 (Arquitectura Agéntica vs Baseline):** El grafo en LangGraph con ruteo por categoría, normalización canónica y loop verificador de grounding mejora el **Weighted Field-Wise F1** en al menos **+10 puntos porcentuales** y reduce la **tasa de alucinación numérica crítica** a **< 2%** respecto a un **Baseline zero-shot** de una sola llamada sobre el split congelado `test`.
>
> **H2 (HITL):** Activar `interrupt()` de forma selectiva (solo ante baja confianza o metadata faltante) eleva la completitud de metadata clínica de < 50% a > 95% requiriendo intervención en una fracción acotada de los documentos.
>
> **H3 (Economía y Privacidad — Local vs API):** Cuantificar el trade-off en `test` entre un modelo abierto local (`Ollama`) y una API comercial (`Gemini Flash`) en calidad, latencia p50/p95 y costo por documento correctamente resuelto.

---

## 5. Áreas de Profundización (Consigna IAA)

1. **Orquestación en LangGraph + Human-in-the-Loop (`interrupt`) + Tools con contratos e idempotencia.**
2. **Evaluación (Task-Oriented Benchmark propio con Generador Sintético evaluado) + Observabilidad y Guardrails (MLflow Tracing).**
3. **Inferencia Local (Ollama) vs API (Gemini)** justificada por privacidad de datos de salud y economía del sistema.

---

## 6. Riesgo Técnico Principal y Plan B

- **Riesgo principal:** Cuotas/rate-limits de API gratuita o lentitud de inferencia local en CPU/GPU AMD al correr el benchmark completo (`test`).
- **Plan B:** Caché determinista en disco de respuestas LLM por `(modelo, prompt_hash)` para evitar llamadas redundantes, modelos locales cuantizados de 3B–7B (`qwen2.5:7b` / `qwen2.5:3b` vía Ollama) con timeout y fallback controlado, y un modo `mock` determinista para tests unitarios/CI instantáneos.

---

## 7. Comandos de Verificación (Sensores)

```bash
pytest -q
ruff check src tests
python -m clinitrace generate-dataset --seed 42
python -m clinitrace eval --split dev --mode baseline
python -m clinitrace eval --split test --mode agent
```
