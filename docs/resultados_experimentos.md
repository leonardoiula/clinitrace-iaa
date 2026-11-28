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

## 4. Validación Cualitativa sobre Estudios Reales de Gmail (100% Local)

- Búsqueda exploratoria en bandeja real de Gmail con palabras clave médicas confirmó que **8/10 correos con PDF** corresponden a ruido administrativo/personal y **2/10** a estudios clínicos reales (un informe de anatomía patológica de 3 págs y un protocolo CentraLab de 6 págs).
- El informe real de **anatomía patológica (3 págs, 6.561 caracteres)** procesado **100% offline en `data/private/` con `Ollama qwen2.5:7b`** extrajo fecha exacta (`2026-08-10`), laboratorio emisor, 8 resultados estructurados y 3 hallazgos con **`grounding = 100%`** (`0` reintentos, `125 s`, `\$0.00`) y **disparó HITL automáticamente** por ausencia de médico solicitante y especialidad en el PDF original.
- El protocolo real de **6 páginas (9.627 caracteres)** demostró empíricamente el límite de generación JSON monolítica en modelos 7B locales -> motivó la incorporación de `load_raw_document_pages()` para ingesta página por página.

---

## 5. Análisis Honesto de Fallas

1. **`test_cons_028` y `test_cons_031` (`consulta_medica`, score `0.79` en Gemini y `0.74` en Ollama):** el modelo extrajo fecha, metadata y contenido clínicamente fiel, pero parafraseó viñetas narrativas y la métrica léxica de overlap las penalizó. Complementar con **LLM-as-a-Judge calibrado con Kappa humano** resolvería este sesgo del evaluador en texto narrativo.
2. **`test_lab_005` en Ollama (`errors_count = 1`):** panel largo de 10 analitos donde `qwen2.5:7b` devolvió `"flag": null`. Como `normalize_record_in_place()` ya calcula el flag determinísticamente a partir de `(value, ref_min, ref_max)`, se añadió coerción defensiva en `LabResultItem`.
3. **Brecha de exactitud numérica en 7B local (`0.9284` vs `1.000` en Gemini):** en tablas comparativas *Actual vs Anterior*, el modelo local de 7B ocasionalmente confunde una celda histórica con la actual (ambos números existen en el texto fuente, por lo que el sensor de grounding literal no los marca como alucinación). Esto motiva un sensor determinista adicional específico de columna o verificación HITL en tablas comparativas.
