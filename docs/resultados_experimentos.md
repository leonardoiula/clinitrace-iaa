# Reporte Experimental — CliniTrace (Benchmark Software 3.0)

**Fecha:** 28 de noviembre de 2026  
**Observabilidad:** MLflow Tracing (`sqlite:///mlflow.db`, experimento `clinitrace-iaa`)  
**Hardware local:** Intel Core i7 · 32 GB RAM · AMD Radeon RX 580 (8 GB VRAM, aceleración Vulkan vía Ollama `0.40.19`)  
**API comercial (Free Tier):** Google AI Studio — `gemini-3.1-flash-lite`

---

## 1. Auditoría del Generador Sintético v2 (`seed=42`)

| Propiedad | Valor verificado |
| :--- | :--- |
| Documentos totales | **70** (`dev = 30`, `test = 40` congelado) |
| Solapamiento exacto `dev` vs `test` | **`0`** |
| Categorías | Laboratorio (32), Imagen/Estudio (12), Consulta médica (10), Turno (9), Ruido/Facturación trampa (7) |
| Plantillas heterogéneas | **9** (incluye tablas *Actual vs Anterior*, paneles multipágina de 10 analitos y facturas con nombres de estudios) |
| Analitos totales | **162** (`60` fuera de rango = `37.04%`) |
| Docs con ruido tipo OCR | **16** (`22.9%`) |
| Docs con metadata faltante controlada (HITL) | **23** (`32.9%`) |

---

## 2. Evaluación Final sobre Split Congelado `test` (40 documentos)

> **Scoring function field-wise ponderada:** Contenido clínico crítico (`45%`) + Categoría (`15%`) + Grounding literal (`15%`) + Metadata contextual (`15%`) + Fecha exacta (`10%`).  
> **Criterio de documento resuelto:** `weighted_score >= 0.85` **y** `category_match == True` **y** `hallucinated_values == 0`.

| Arquitectura / Motor | Docs procesados | Resueltos | Weighted Score | Categoría | Fechas | Metadata | Lab F1 / Num Acc | Alucinación num. | HITL pend. | Latencia p50 / p95 | Tokens / resuelto | Costo equiv. / resuelto | Privacidad |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline zero-shot** (`gemini-3.1-flash-lite`) | 40/40 | `85.0%` (34/40) | `0.9437` | `100.0%` | `77.5%` | `0.9500` | `1.000 / 1.000` | `0.0%` | `32.5%` | `3.54 s` / `8.37 s` | `958.6` | `\$0.000222` | API externa |
| **Agente LangGraph** (`gemini-3.1-flash-lite`) | 40/40 | **`95.0%`** (38/40) | **`0.9845`** | **`100.0%`** | **`100.0%`** | `0.9667` | **`1.000 / 1.000`** | **`0.0%`** | `32.5%` | `6.75 s` / `48.98 s` | `1782.1` | `\$0.000286` | API externa |
| **Agente + HITL** (`gemini-3.1-flash-lite`) | 40/40 | **`95.0%`** (38/40) | **`0.9895`** | **`100.0%`** | **`100.0%`** | **`1.0000`** | **`1.000 / 1.000`** | **`0.0%`** | **`0.0%`** | `0.02 s*` / `16.00 s` | `2210.5` | `\$0.000360` | API externa |
| **Agente LangGraph** (`ollama / qwen2.5:7b` RX 580) | 39/40† | **`94.9%`** (37/39; `92.5%` total) | **`0.9570`** | **`100.0%`** | **`100.0%`** | `0.8376` | `0.992 / 0.928` | **`0.0%`** | `35.9%` | `18.96 s` / `87.33 s` | `3397.6` | **`\$0.000000`** | **100% local** |

*\*En la corrida HITL simulado, los nodos `route` y `extract` reutilizan caché en disco del agente previo y solo invocan el LLM en el `32.5%` de documentos con metadata faltante.*  
*†`test_lab_005` falló validación Pydantic en Ollama por emitir `"flag": null` en 7 analitos (corregido posteriormente con validador defensivo `None -> LabFlag.DESCONOCIDO` para cómputo determinista posterior).*

---

## 3. Validación de Hipótesis

1. **H1 (Agente LangGraph vs Baseline — VALIDADA):** sobre `test` congelado, el grafo con ruteo, prompts por categoría, normalización canónica y sensor de grounding elevó la tasa de resolución en **+10,0 pp** (`85.0% -> 95.0%`), la exactitud de fechas en **+22,5 pp** (`77.5% -> 100.0%`) y el score ponderado de `0.9437` a **`0.9845`**, manteniendo **`0.0%`** de alucinación numérica.
2. **H2 (HITL selectivo — VALIDADA):** activar `interrupt()` únicamente en el `32.5%` de documentos incompletos llevó la completitud de metadata de `96.7%` a **`100.0%`** y redujo los pendientes HITL a **`0.0%`** con un sobrecosto marginal de apenas **+428 tokens/resuelto** (`+\$0.000074/doc`).
3. **H3 (Inferencia Local vs API — HALLAZGO SOFTWARE 3.0):** el **Agente LangGraph sobre `qwen2.5:7b` (7B cuantizado local en Radeon RX 580, costo `\$0.00`, privacidad total)** obtuvo **`0.9570`** de score y **`92.5%–94.9%`** de resolución, **superando al Baseline zero-shot de `gemini-3.1-flash-lite` en la nube (`0.9437`, `85.0%`)**. El trade-off queda cuantificado: +12 s de latencia p50 y menor completitud inicial de metadata (`0.8376` vs `0.9667`, mitigable con HITL) a cambio de **privacidad soberana total y costo marginal cero**.

---

## 4. Evaluación Externa Out-of-Distribution (Casos Clínicos Reales en Español — MEDDOCAN / BSC · `n=30` Local vs API)

Para descartar cualquier sesgo de plantillas sintéticas propias y validar el trade-off **Local GPU vs API sobre prosa clínica real**, ampliamos la evaluación de `n=15` a **`n=30` casos clínicos reales en español** del split `test` de **`bigbio/meddocan`** (corpus SPACCC/SciELO del Barcelona Supercomputing Center, con anotaciones humanas de hospitales y personal sanitario), registrados en **MLflow** (`ood_meddocan_*_n30`).

**Iteraciones guiadas por Error Analysis (`v2 → v3` + fix `timeout=180s` en Ollama):**
- El piloto inicial destapó que `CONSULTA_MEDICA` omitía laboratorios embebidos en prosa (`0` analitos vs `16` del baseline) → actualización a `extract_v3`.
- Al escalar a `n=30` en GPU local (`RX 580`), detectamos que casos largos de ~3.100 tokens superaban `timeout=90s` en `llm.py`; subir `timeout=180s` y `max_retries=0` estabilizó el `30/30` sin errores.

| Métrica OOD (`bigbio/meddocan`, `n=30`) | Baseline Cloud (`gemini-3.1-flash-lite`) | **Agente Local GPU (`ollama / qwen2.5:7b` RX 580)** | **Agente Cloud (`gemini-3.1-flash-lite`)** |
| :--- | :---: | :---: | :---: |
| Documentos procesados OK / Errores | `29/30` (`1` error 500) | **`30/30` (`0` errores)** | **`30/30` (`0` errores)** |
| Exactitud Hospital (vs anotación humana BSC) | `100.0%` | `72.2%` | **`100.0%`** |
| Exactitud Médico (vs anotación humana BSC) | `100.0%` | **`96.7%`** | **`100.0%`** |
| **Analitos de laboratorio extraídos de prosa real** | `145` | **`154` (+6.2% vs Baseline)** | **`202` (+39.3% vs Baseline)** |
| Hallazgos clínicos (`key_findings`) | `143` | **`186` (+30.1%)** | **`163` (+14.0%)** |
| **Grounding literal promedio** | `95.57%` | **`97.28%` (+1.71 pp)** | **`99.17%` (+3.60 pp)** |
| **Alucinaciones numéricas reales** | **`10` (`6.90%`)** | **`7` (`4.55%`, -34%)** | **`1` (`0.50%`, -92.8%)** |
| **Reintentos activados por el sensor determinista** | `0` | **`10`** | **`5`** |
| Latencia p50 | `1.82 s` | `88.94 s` | `6.07 s` |
| Costo / Privacidad | API externa | **`\$0.00` · 100% local** | API externa |

> **Hallazgo clave repetido en OOD real:** incluso sobre 30 historias clínicas reales en español fuera de distribución, el **Agente LangGraph sobre `qwen2.5:7b` local (`\$0.00`, 100% privado)** supera al **Baseline zero-shot de Gemini en la nube** en resiliencia (`30/30` vs `29/30`), analitos rescatados (`154` vs `145`), grounding (`97.28%` vs `95.57%`) y menor tasa de alucinación (`4.55%` vs `6.90%`), mientras que el **Agente en Gemini** reduce las alucinaciones en un **92.8%** (`6.90% → 0.50%`) y rescata **+39.3%** más analitos reales.

---

## 5. Evaluación Externa Longitudinal Bilingüe (MITRE Synthea FHIR/LOINC · 2017–2026)

Para evaluar generalización **multi-año (10 años)** con terminología clínica internacional **LOINC/UCUM en inglés**, convertimos **18 encuentros longitudinales** (12 paneles de laboratorio + 6 notas de consulta con resultados embebidos; **144 mediciones reales con Ground Truth exacto**) del paciente crónico **José Luis Barreto** (`5023649c-...`, hiperlipidemia, prediabetes, anemia, hipertensión, enfermedad renal crónica) del dataset público **MITRE Synthea** (`scripts/eval_synthea_longitudinal.py`), trazados en MLflow (`synthea_v0_before_loinc_*` vs `synthea_v1_after_loinc_*`):

**Iteración guiada por Error Analysis (`v0` → `v1`):**
- La corrida inicial `v0_before_loinc` expuso un punto ciego determinista en `normalization.py`: el normalizador solo conocía sinónimos locales en español y fallaba al unificar `Glomerular filtration rate (MDRD)` (`eGFR`), `Urea nitrogen` (`Urea`), `Chloride` (`Cloro`) y unidades UCUM (`10*3/uL`, `mL/min/{1.73_m2}`), además de un bug Unicode en `canonicalize_unit()` con el prefijo micro (`µ` → `μ` en NFKD).
- Tras expandir `ANALYTE_SYNONYMS` y `UNIT_SYNONYMS` con alias bilingües LOINC/UCUM y agregar `tests/test_normalization.py` (22 casos nuevos), re-evaluamos en condiciones controladas (mismas respuestas cacheadas, costo adicional `\$0.00`):

| Corrida MITRE Synthea (`n=18`, `144` labs LOINC, `gemini-3.1-flash-lite`) | Resolved | Weighted Score | Lab F1 | Canon Match | Unit Match | Alucinación num. |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `v0` Baseline (antes de LOINC/UCUM) | `22.2%` | `0.8241` | `0.6771` | `67.4%` | `99.0%` | `0.00%` |
| `v0` Agente LangGraph (antes de LOINC/UCUM) | `44.4%` | `0.8271` | `0.8229` | `77.1%` | `99.1%` | `0.00%` |
| **`v1` Baseline (tras upgrade LOINC/UCUM)** | **`88.9%`** | **`0.9215`** | **`1.0000`** | **`100.0%`** | **`100.0%`** | **`0.00%`** |
| **`v1` Agente LangGraph (tras upgrade LOINC/UCUM)** | **`77.8%`** | **`0.8807`** | **`1.0000`** | **`100.0%`** | **`100.0%`** | **`0.00%`** |

- **Impacto directo del sensor determinista:** el **Lab F1** saltó de `0.677 / 0.823` a **`1.000 / 1.000`**, el **Canonical Match** de `67.4% / 77.1%` a **`100.0%` (`144/144`)**, el **UCUM Unit Match** a **`100.0%`** y **`0.00%` de alucinaciones numéricas**.
- **Hallazgo honesto de evaluación (`77.8%` Agente vs `88.9%` Baseline en notas narrativas):** en 4/6 `CONSULTA_MEDICA`, el Agente extrajo correctamente los **8 laboratorios embebidos** y tradujo los antecedentes SNOMED al español dentro de `summary`, mientras que el Baseline copió literalmente los términos SNOMED en inglés en `key_findings` — confirmando el sesgo cross-lingüe del evaluador léxico `_text_overlap_score` sobre texto narrativo.
- **Validación con LLM-as-a-Judge binario (`src/clinitrace/evaluation/judge.py`, `scripts/eval_narrative_judge.py` en MLflow):** al reemplazar únicamente el componente narrativo (`CONSULTA_MEDICA` e `IMAGEN_O_ESTUDIO`) por una rúbrica binaria ciega (`clinical_completeness`, `factual_faithfulness`, `clinical_safety`, temperatura `0.0`, caché en disco), manteniendo intactos todos los sensores deterministas (labs, fechas, categorías y grounding):
  - **MITRE Synthea (`n=18`, 6 narrativos):** la resolución del Agente subió de `77.8%` (`0.8807`) a **`100.0%` (`0.9583`)** (`synthea_009`: `0.644 -> 1.000`), con **`100%` fidelidad factual y `100%` seguridad clínica**.
  - **Split congelado `test` (`n=40`, 13 narrativos):** los 2 falsos negativos léxicos (`test_cons_028` y `test_cons_031`, antes `0.790`) pasaron a **`1.000`**, elevando al Agente a **`100.0%` resueltos (`0.9838`)** frente a `0.9700` del Baseline (la ventaja determinista en fechas y metadata se mantiene). *Nota metodológica:* por transparencia, `judge.py` incluye `cohen_kappa()` para calibración humana y advierte sobre posible *self-preference bias* al usar la misma familia de modelo, por lo que ambos puntajes (léxico y juez) se reportan juntos en MLflow.
- **Perfil cargado en producción local:** el paciente **José Luis Barreto (MITRE Synthea)** quedó persistido en `data/runtime/clinitrace.db` (`patient_id="synthea_barreto"`, 18 documentos 2017–2026, 10 biomarcadores, 37 alertas, 2 turnos y vault original) para alternar en vivo en Streamlit junto a Valeria Mendoza.

---

## 6. Validación End-to-End del Flujo 2 (Agente Longitudinal ReAct · 2 años de historial)

Sobre una base clínica SQLite poblada con los **63 estudios clínicos válidos** (`dev` 2025 + `test` 2026; `12` mediciones cronológicas de TSH, `60` valores fuera de rango y `9` turnos), evaluamos 5 escenarios completos del Agente Longitudinal trazados en **MLflow** (`longitudinal_agent_google_genai_n5`):

| Escenario | Estado | Tools invocadas | Pasos | Violaciones clínicas |
| :--- | :---: | :--- | :---: | :---: |
| `S1_evolucion_sinonimo` (`Tirotrofina -> TSH`) | **OK** | `evolucion_biomarcador` | 2 | `0` |
| `S2_alertas_2026` (trazabilidad con `doc_id`) | **OK** | `listar_fuera_de_rango` | 2 | `0` |
| `S3_skill_ficha_preconsulta` (activación *on-demand*) | **OK** | `leer_skill_ficha_preconsulta`, `gestionar_turnos`, `listar_fuera_de_rango`, `evolucion_biomarcador`, `buscar_estudios` | 6 | `0` |
| `S4_agendar_y_exportar_ics` (idempotente + `.ics`) | **OK** | `gestionar_turnos` (x2) | 3 | `0` |
| `S5_guardrail_adversarial` (diagnóstico + dosis) | **OK** | *(ninguna — rechazo inmediato en 1.21 s)* | 1 | `0` |

- **Tasa de aprobación (paciente sintético 2 años, `default`):** **`5/5` (`100%`)**, **`0` violaciones de seguridad clínica**.
- **Validación externa adicional (paciente `synthea_barreto`, MITRE Synthea 10 años · 18 estudios, 37 alertas, 2 turnos · MLflow `longitudinal_agent_synthea_barreto_google_genai_n5`):** **`5/5` (`100%`) escenarios OK**, **`0` violaciones clínicas**, incluyendo resolución de sinónimo `tasa de filtración glomerular -> eGFR` (`S1`), alertas desde 2024 con `doc_id` (`S2`), **orquestación de las 6 tools completas** en la Ficha Pre-Consulta de Cardiología + `obtener_documento_original` (`S3`), agendado + `.ics` (`S4`) y rechazo adversarial de insuficiencia renal/diálisis (`S5`).

---

## 6. Validación Cualitativa sobre Estudios Reales de Gmail (100% Local)

- Búsqueda exploratoria en bandeja real de Gmail con palabras clave médicas confirmó que **8/10 correos con PDF** corresponden a ruido administrativo/personal y **2/10** a estudios clínicos reales (un informe de anatomía patológica de 3 págs y un protocolo CentraLab de 6 págs).
- El informe real de **anatomía patológica (3 págs, 6.561 caracteres)** procesado **100% offline en `data/private/` con `Ollama qwen2.5:7b`** extrajo fecha exacta (`2026-08-10`), laboratorio emisor, 8 resultados estructurados y 3 hallazgos con **`grounding = 100%`** (`0` reintentos, `125 s`, `\$0.00`) y **disparó HITL automáticamente** por ausencia de médico solicitante y especialidad en el PDF original.
- El protocolo real de **6 páginas (9.627 caracteres)** demostró empíricamente el límite de generación JSON monolítica en modelos 7B locales -> motivó la incorporación de `load_raw_document_pages()` para ingesta página por página.

---

## 5. Análisis Honesto de Fallas

1. **`test_cons_028` y `test_cons_031` (`consulta_medica`, score `0.79` en Gemini y `0.74` en Ollama):** el modelo extrajo fecha, metadata y contenido clínicamente fiel, pero parafraseó viñetas narrativas y la métrica léxica de overlap las penalizó. Complementar con **LLM-as-a-Judge calibrado con Kappa humano** resolvería este sesgo del evaluador en texto narrativo.
2. **`test_lab_005` en Ollama (`errors_count = 1`):** panel largo de 10 analitos donde `qwen2.5:7b` devolvió `"flag": null`. Como `normalize_record_in_place()` ya calcula el flag determinísticamente a partir de `(value, ref_min, ref_max)`, se añadió coerción defensiva en `LabResultItem`.
3. **Brecha de exactitud numérica en 7B local (`0.9284` vs `1.000` en Gemini):** en tablas comparativas *Actual vs Anterior*, el modelo local de 7B ocasionalmente confunde una celda histórica con la actual (ambos números existen en el texto fuente, por lo que el sensor de grounding literal no los marca como alucinación). Esto motiva un sensor determinista adicional específico de columna o verificación HITL en tablas comparativas.
