# Presentación Final (15 min) — CliniTrace: Historia Clínica Longitudinal Agéntica

**Materia:** Inteligencia Artificial Agéntica — Maestría en Explotación de Datos y Descubrimiento del Conocimiento (UBA, 2026)  
**Docentes:** Edgar Altszyler, Matías Grinberg, Francis Felici  
**Repositorio:** `https://github.com/leonardoiula/clinitrace-iaa`

---

## Slide 1 — El Problema Real y el Usuario (1 min)
- **Usuario:** Paciente con seguimiento médico complejo (múltiples especialistas y estudios periódicos) + su acompañante; secundariamente el médico tratante en consulta.
- **Dolor concreto:** Los estudios (sangre, hormonas, orina, patología, imágenes, turnos) llegan fragmentados por correo electrónico desde distintos laboratorios argentinos en PDFs heterogéneos.
- **Consecuencia:** Se pierde trazabilidad longitudinal y el profesional termina re-tipeando valores en su sistema durante la consulta (pérdida de tiempo + riesgo de error humano).
- **Por qué Software 1.0 no alcanza:** Cada laboratorio tiene layouts, tablas partidas, columnas *Actual vs Anterior*, sinónimos (`TSH` / `Tirotrofina`) y unidades distintas, además de informes narrativos libres. Pero por el **alto costo de error en salud**, el LLM no puede operar sin control: necesita **sensores deterministas, contratos estrictos y confirmación humana**.

---

## Slide 2 — Alcance, Seguridad Clínica y Antecedentes (1.5 min)
- **Qué SÍ hace CliniTrace:** Clasifica documentos (descartando ruido/facturas), extrae valores trazables con cita literal (`source_quote`), normaliza analitos/unidades, pausa para completar contexto conversacionalmente (`HITL`), construye la historia clínica en SQLite idempotente, exporta turnos `.ics` y genera una **Ficha Pre-Consulta** con tools + Skill.
- **Qué queda explícitamente FUERA de alcance:**
  - **Cero diagnóstico médico y cero prescripción/ajuste de dosis** (guardrail explícito en ingesta y en respuesta).
  - No interpreta imágenes médicas crudas (DICOM), solo informes textuales/PDF.
  - Cero datos médicos reales (PHI) en el repositorio público.
- **Diferenciación frente al mercado** ([docs/antecedentes.md](antecedentes.md)):
  - Frente a portales locales (HIBA/OSDE): agnóstico de prestador.
  - Frente a Apple Health / FHIR: funciona hoy sobre PDFs/mails argentinos reales.
  - Frente a apps cloud (Guava/PicnicHealth) y chats genéricos: **privacidad Local-First con Ollama**, trazabilidad auditable (`source_quote`), verificación determinista e idempotencia.

---

## Slide 3 — Hipótesis Medibles y Enfoque Software 3.0 (1.5 min)
- Contrato `input::type -> output::type`: `RawDocument (PDF/mail) -> VerifiedClinicalRecord (Pydantic v2)`.
- `scoring_function` **field-wise ponderada**: Contenido clínico crítico (45%: F1 analitos + exactitud numérica + unidad + flag) + Categoría (15%) + Grounding literal (15%) + Metadata contextual (15%) + Fecha exacta (10%).
- **H1 (Agente vs Baseline):** El grafo en LangGraph con ruteo, normalización y loop verificador supera al **Baseline zero-shot** en tasa de documentos resueltos y score ponderado sobre `test` congelado, manteniendo alucinación numérica `< 2%`.
- **H2 (HITL selectivo):** Pausar con `interrupt()` solo ante metadata faltante o baja confianza eleva la completitud de metadata a `> 95%` con bajo costo marginal por documento.
- **H3 (Economía y Privacidad — Local vs API):** Cuantificar calidad, latencia y costo por documento resuelto entre **Gemini API (`gemini-3.1-flash-lite`)** e **inferencia local (`Ollama qwen2.5:7b` con Vulkan en GPU AMD)**.

---

## Slide 4 — Datos Verificados: Generador Sintético v2 + Validación Real Local (1.5 min)
- **Dataset público reproducible (`seed=42`, auditado automáticamente):**
  - **70 documentos** con partición congelada **`dev` (30)** / **`test` (40)** y **0 solapamiento exacto**.
  - **9 plantillas heterogéneas** (incluyendo tablas *Actual vs Anterior*, paneles largos multipágina de 10 analitos, informes narrativos de imágenes/consultas, turnos y correos trampa de facturación que nombran "TSH/Hemograma" sin resultados).
  - **162 analitos** (`37%` fuera de rango), **16 docs** con ruido tipo OCR y **23 docs** con metadata faltante controlada (con contexto simulado del paciente para evaluar HITL objetivamente).
- **Validación externa Out-of-Distribution (15 casos clínicos reales en español — `bigbio/meddocan`, BSC/SciELO, trazados en MLflow):**
  - Un piloto inicial reveló un punto ciego real (`CONSULTA_MEDICA` dejaba `lab_results` vacío ante labs en prosa). Tras refinar `prompts.py` (`extract_v3`), el **Agente v3** extrajo **`88` analitos reales (+29,4% vs `68` del baseline)**, acertó **`100%` en hospital y médico** vs anotaciones humanas del BSC, y **eliminó las 5 alucinaciones numéricas del baseline (`7.35% -> 0.0%`)** activando `retries=1` exactamente en los 2 casos problemáticos.
- **Validación cualitativa sobre datos reales (100% local, gitignored):**
  - Búsqueda exploratoria en Gmail real confirmó que **8 de cada 10 correos con PDF** son ruido administrativo/personal y 2 son estudios clínicos reales (Patología 3 págs + CentraLab 6 págs).
  - En local con `qwen2.5:7b`, el informe real de anatomía patológica (3 págs, 6.561 chars) extrajo fecha, proveedor, 8 resultados y 3 hallazgos con **`grounding = 100%`** y disparó HITL automáticamente por falta de médico solicitante/especialidad.

---

## Slide 5 — Arquitectura del Sistema (2 min)
```mermaid
flowchart TD
    IN["PDF / Correo Crudo"] --> R["1. parse_and_route<br/>(Clasifica y descarta ruido)"]
    R -- "ruido" --> END1["Descarte trazado"]
    R -- "clínico" --> EXT["2. extract_structured<br/>(Pydantic + source_quote)"]
    EXT --> VER["3. verify_and_normalize<br/>(Sensor determinista grounding + normalizador)"]
    VER -- "Error & retries < 2" --> EXT
    VER -- "Falta metadata / baja conf." --> HITL["4. human_review (interrupt)<br/>(Enriquecimiento conversacional)"]
    VER -- "OK" --> DB["5. persist_record<br/>(SQLite idempotente por sha256)"]
    HITL --> DB
    DB --> AGENT["Flujo 2: Agente Longitudinal ReAct<br/>5 Tools + Skill ficha-preconsulta + Guardrail clínico"]
```
- **Áreas de profundización sustantivas:**
  1. **Orquestación en LangGraph + HITL (`interrupt`) + 6 Tools e idempotencia multi-paciente (`patient_id`)** (+ Skill curada `.agents/skills/ficha-preconsulta/SKILL.md` cargada *on-demand* y vault local de archivos originales con `obtener_documento_original`).
  2. **Evaluación Software 3.0 (Benchmark sintético `test` + OOD real `MEDDOCAN` + Longitudinal ReAct 5/5) + Observabilidad y Guardrails (MLflow Tracing)**.
  3. **Inferencia Local (`Ollama qwen2.5:7b` RX 580) vs API (`gemini-3.1-flash-lite`)**.

---

## Slide 6 — Resultados en `test` Congelado (40 docs · MLflow Tracing) (2.5 min)

| Sistema / Motor | Resueltos (`>= 0.85`, 0 aluc.) | Weighted Score | Fechas | Metadata | Lab F1 / Num Acc | Alucinación | HITL pend. | Latencia p50 | Tokens / resuelto | Costo equiv. / resuelto | Privacidad |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline zero-shot** (`gemini-3.1-flash-lite`) | `85.0%` (34/40) | `0.9437` | `77.5%` | `0.9500` | `1.00 / 1.00` | `0.0%` | `32.5%` | `3.54 s` | `958.6` | `\$0.000222` | API externa |
| **Agente LangGraph** (`gemini-3.1-flash-lite`) | **`95.0%`** (38/40) | **`0.9845`** | **`100.0%`** | `0.9667` | `1.00 / 1.00` | `0.0%` | `32.5%` | `6.75 s` | `1782.1` | `\$0.000286` | API externa |
| **Agente + HITL** (`gemini-3.1-flash-lite`) | **`95.0%`** (38/40) | **`0.9895`** | **`100.0%`** | **`100.0%`** | `1.00 / 1.00` | `0.0%` | **`0.0%`** | `0.02 s*` | `2210.5` | `\$0.000360` | API externa |
| **Agente LangGraph** (`ollama / qwen2.5:7b` RX 580) | **`94.9%`** (37/39†) | **`0.9570`** | **`100.0%`** | `0.8376` | `0.99 / 0.93` | `0.0%` | `35.9%` | `18.96 s` | `3397.6` | **`\$0.000000`** | **100% local** |

- **Hallazgo estrella Software 3.0:** el **Agente LangGraph sobre `qwen2.5:7b` 100% local en una Radeon RX 580 (8 GB VRAM, Vulkan, ~21 t/s con *prefix caching*)** logra **`0.9570`**, **superando al Baseline zero-shot de Gemini en la nube (`0.9437`, `85.0%` resueltos)** a costo **\$0,00** y con privacidad total.
- **Economía real:** procesar 40 estudios con Agente + HITL en Gemini equivale a **\$0,014 USD totales** (gratis en Free Tier) y **\$0,00** en Ollama local. Detalle completo en [resultados_experimentos.md](resultados_experimentos.md).

---

## Slide 7 — Análisis Honesto de Fallas (1.5 min)
1. **Los 2 únicos casos no resueltos en `test` (`test_cons_028` y `test_cons_031`, score `0.79`):** ambos son `consulta_medica` narrativas. El agente extrajo fecha, metadata y hallazgos correctos, pero **parafraseó** las viñetas y la métrica léxica de overlap las penalizó. *Lección:* para texto narrativo libre conviene complementar F1 léxico con un **LLM-as-a-Judge calibrado con Kappa humano**.
2. **Por qué el Baseline falló en 6/40 docs (`85%`):** confundió fechas en turnos (`77.5%` de acierto en fechas) y resumió insuficientemente las consultas médicas sin prompt especializado por categoría.

---

## Slide 8 — Relato Real del Desarrollo con Agentes (Bloqueos y Decisiones) (2 min)
*Disciplina Agentic Coding:* construimos desde el día 1 con `SPEC.md`, `AGENTS.md`, 3 ADRs, `CHANGELOG.md`, Skill curada, `pytest` (14 tests) y `ruff` como sensores en cada iteración.

**4 bloqueos reales que cambiaron el diseño:**
1. **Generador v1 demasiado fácil:** en la primera prueba en `dev`, el baseline sacó `0.96`. En vez de maquillar números, endurecimos el generador (`v2`) con tablas *Actual vs Anterior*, paneles largos y correos de facturación trampa -> el baseline bajó a `82%–85%` y apareció la brecha real (+10 a +18 pp).
2. **Scale drift en modelo local 7B (`qwen2.5:7b`):** en la primera corrida local, 4/5 docs fallaron Pydantic porque el modelo devolvió `confidence = 100` en vez de `0.95`. Solución: validador defensivo `mode="before"` en `schemas.py` -> pasó de 4/5 errores a **0 errores**.
3. **Picos `503 UNAVAILABLE` / `504` en API Free Tier:** en la corrida de 30 docs en `dev`, 2–6 docs fallaron por sobrecarga del proveedor. Solución: `tenacity` con backoff exponencial + caché en disco -> en `test` (120 corridas) logramos **`0` errores**.
4. **PDFs reales de 6 páginas (9.6k chars) en modelos 7B locales:** al probar un protocolo real de CentraLab de 6 páginas en una sola llamada de `qwen2.5:7b`, la salida JSON monolítica saturó el tiempo de generación -> agregamos soporte de extracción **página por página** (`load_raw_document_pages`) y `num_ctx=8192`.

---

## Slide 9 — Demo en Vivo & Próximos Pasos (1.5 min)
- **Demo (Streamlit multi-paciente / CLI + MLflow UI):**
  1. Selector de **Paciente activo** (aislamiento estricto `patient_id`) + subir estudio con metadata faltante o de otro paciente -> pausa `interrupt()` -> respuesta en lenguaje natural -> archivo guardado en vault + SQLite idempotente.
  2. **Historia Clínica & Tendencias (dinámica):** clic directo en cualquier fila de la tabla para abrir lado a lado los **analitos estructurados** y el **texto médico original íntegro** con descarga del archivo + curva de biomarcadores y descarga `.ics`.
  3. **Ficha Pre-Consulta (Skill *on-demand*):** elegir especialidad desde la DB (o General / otra) -> invoca 5+ tools (validado **5/5 OK** en benchmark longitudinal MLflow), incluye índice de archivos originales citados con descarga directa, y prueba guardrail clínico con *"¿qué dosis tomo?"*.
  4. **MLflow UI (`localhost:5000`):** inspeccionar corridas `test`, `ood_meddocan` (0% alucinaciones vs 7.35% baseline) y `longitudinal_agent` (5/5 OK).
- **Qué haríamos distinto / Próximos pasos:**
  1. Paralelizar la extracción página por página en PDFs largos usando **`Send` (map-reduce)** en LangGraph.
  2. Sumar **OCR multimodal / VLM local** para fotos de órdenes médicas manuscritas o estudios escaneados como imagen.
  3. Calibrar un **LLM-as-a-Judge con Kappa de Cohen** sobre consultas narrativas y conectar sincronización bidireccional con Gmail/Google Calendar en entorno local cifrado.
