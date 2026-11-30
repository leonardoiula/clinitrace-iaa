# Informe Técnico Integral — CliniTrace
## Sistema Agéntico Software 3.0 para Historia Clínica Longitudinal

**Materia:** Inteligencia Artificial Agéntica — Maestría en Explotación de Datos y Descubrimiento del Conocimiento (UBA, 2026)  
**Docentes:** Edgar Altszyler, Matías Grinberg, Francis Felici  
**Autor:** Leonardo Iula  
**Repositorio:** `https://github.com/leonardoiula/clinitrace-iaa`  
**Versión:** `0.5.0` (15/15 tests automatizados · `ruff` limpio · trazabilidad completa en MLflow)

---

## 1. Visión General y Motivación Real

### 1.1 El problema
Cuando una persona atraviesa un seguimiento médico complejo (múltiples especialistas, análisis de sangre, hormonas, orina, anatomía patológica, imágenes y consultas), la documentación llega **fragmentada por correo electrónico** desde distintos laboratorios y centros de diagnóstico en PDFs heterogéneos. Como consecuencia:
- Es muy difícil sostener una **historia clínica longitudinal coherente** (ej. ver la evolución real de un biomarcador a lo largo de meses o cruzar qué estudio corresponde a qué turno).
- Al llegar a la consulta, el profesional suele leer el PDF en papel o pantalla y **re-tipear manualmente valores** en su sistema, consumiendo tiempo clínico y abriendo la puerta a errores de transcripción.
- Además, en el entorno real de un acompañante o familia, pueden coexistir estudios de **más de un paciente** en la misma casilla de correo, lo que exige aislamiento estricto por perfil.

### 1.2 Por qué requiere IA generativa (y no Software 1.0 puro)
Cada laboratorio argentino utiliza layouts, tablas partidas, comas o puntos decimales, columnas comparativas (*Actual vs Anterior*), siglas/sinónimos distintos (`TSH` vs `Tirotrofina Ultrasensible`, `HbA1c` vs `Hemoglobina Glicosilada`) y prosa narrativa libre en informes de imágenes y consultas. Mantener parsers deterministas por proveedor es inviable.

Sin embargo, el dominio salud tiene **alto costo de error**: un modelo de lenguaje usado libremente (*zero-shot* o en un chat genérico) puede alucinar un decimal, confundir fechas, mezclar pacientes o emitir consejos médicos indebidos. Por eso **CliniTrace** aplica el principio central de la materia (**Software 3.0 + Gradiente de Autonomía**): combinar la comprensión semántica del LLM con **contratos estrictos, sensores deterministas de grounding, confirmación humana selectiva (HITL) y trazabilidad al archivo original**.

### 1.3 Qué queda explícitamente fuera de alcance
- **Cero diagnóstico médico y cero prescripción o ajuste de dosis** (guardrail explícito en ingesta y en respuesta del agente).
- No interpreta imágenes médicas crudas (DICOM/placas), sino informes textuales/PDF.
- Ningún dato médico real (PHI/PII) se versiona en GitHub: todo estudio real se aísla en `data/private/` (excluido por `.gitignore`) y puede procesarse **100% offline con Ollama**.

---

## 2. Arquitectura y Construcción del Agente (Paso a Paso)

CliniTrace se divide en **dos flujos complementarios** sobre una base SQLite multi-paciente idempotente y un *vault* local de archivos originales (`data/runtime/vault/<patient_id>/`), instrumentados con **MLflow Tracing**.

### 2.1 Por qué dos arquitecturas distintas sobre el gradiente de autonomía
- **Flujo 1 (Ingesta de documentos) → Grafo controlado en LangGraph (`StateGraph`):** el recorrido es conocido y el riesgo de error numérico es alto. El grafo define las rutas válidas, aplica verificación determinista con tope de reintentos (`MAX_RETRIES = 2`), pausa solo cuando hace falta confirmación humana (`interrupt()`) y persiste de forma idempotente.
- **Flujo 2 (Consulta longitudinal y agenda) → Agente ReAct en LangGraph:** las preguntas del usuario son abiertas (*"¿cómo evolucionó mi Tirotrofina?"*, *"preparame una ficha pre-consulta para Endocrinología"*, *"¿qué dijo exactamente el informe de la ecografía?"*). Aquí el LLM razona y elige qué tools invocar (con tope `MAX_AGENT_STEPS = 8`), respaldado por una **Skill curada** (`SKILL.md`) y un **guardrail clínico de salida**.

### 2.2 Flujo 1 — Grafo de Ingesta Verificada + HITL (`src/clinitrace/pipeline/ingestion_graph.py`)

```mermaid
flowchart TD
    IN["PDF / Correo Crudo<br/>(vault/patient_id/archivo)"] --> R["1. parse_and_route<br/>Clasifica en 5 categorías<br/>Descarta ruido/facturas"]
    R -- "ruido_o_irrelevante" --> REJ["Descarte trazado<br/>(no contamina SQLite)"]
    R -- "clínico válido" --> EXT["2. extract_structured<br/>Prompt especializado por categoría<br/>Contrato Pydantic + source_quote"]
    EXT --> VER["3. verify_and_normalize<br/>Sensor Software 1.0: grounding literal,<br/>normalización, flags, cruce paciente"]
    VER -- "Error y retries < 2" --> EXT
    VER -- "Falta metadata / baja conf.<br/>o cruce de paciente" --> HITL["4. human_review (interrupt)<br/>Pausa con Checkpointer<br/>Enriquecimiento conversacional"]
    VER -- "OK y completo" --> PERS["5. persist_record<br/>SQLite idempotente (patient_id, sha256)<br/>+ raw_text + source_path"]
    HITL --> PERS
```

**Anatomía de cada pieza interna:**
1. **Estado tipado (`IngestionState`):** usa `TypedDict` con reducers `Annotated[int, operator.add]` para acumular tokens y `Annotated[list[str], operator.add]` para trazar cada evento del grafo sin pisar valores.
2. **Contratos estrictos (`src/clinitrace/schemas.py`):** Pydantic v2 (`ClinicalDocumentRecord`, `LabResultItem`) exige `source_quote` (cita literal del texto fuente) y `confidence` en `[0.0, 1.0]`. Incluye **validadores defensivos (`mode="before"`)** nacidos del *Error Analysis* con modelos locales 7B: normalizan escalas `0..100` a `0..1` y coaccionan `null` a valores seguros (`""`, `[]`, `LabFlag.DESCONOCIDO`).
3. **Prompts especializados (`src/clinitrace/prompts.py`):** estables para preservar **prefix caching**. Tras el experimento OOD en MEDDOCAN (`extract_v3`), el prompt de `CONSULTA_MEDICA` extrae también laboratorios explícitos embebidos en prosa médica real con su `source_quote` literal.
4. **Sensor determinista y normalizador (`verifier.py` + `normalization.py`):**
   - Normaliza sinónimos argentinos (`Tirotrofina Ultrasensible -> TSH`, `Hemoglobina Glicosilada -> HbA1c`, `25-OH Vitamina D -> Vitamina D`) y unidades (`uui/ml -> uUI/mL`).
   - Recalcula determinísticamente el `flag` (`alto`/`bajo`/`normal`) desde `(value, ref_min, ref_max)`.
   - Comprueba **grounding literal** de cada número (manejando comas decimales argentinas y bordes de dígitos para no confundir `4` dentro de `145`) y de cada `source_quote`.
   - Comprueba el **guardrail de seguridad clínica** (bloquea frases diagnósticas/prescriptivas inventadas que no estén en el documento fuente).
   - Comprueba **cruce de paciente**: si el `patient_name` extraído del PDF no coincide con el perfil activo, dispara `interrupt()` antes de escribir.
5. **Human-in-the-Loop (`interrupt()` + Checkpointer):** pausa únicamente cuando persisten errores, baja confianza (`< 0.75`), falta metadata contextual (`specialty`, `ordering_physician`, `study_date`) o hay posible cruce de paciente. El usuario responde en lenguaje natural y el nodo reanuda con `Command(resume=...)` completando la metadata sin alterar valores numéricos verificados.
6. **Persistencia idempotente y Vault (`storage.py`):** SQLite con aislamiento estricto por `patient_id` (tabla `patients`, índices compuestos y deduplicación `UNIQUE(patient_id, document_hash)`). Guarda **tanto los datos estructurados** como el **texto médico original íntegro (`raw_text`)** y la **ruta persistente del archivo (`source_path`)**.

### 2.3 Flujo 2 — Agente Longitudinal ReAct, 6 Tools y Skill Curada (`src/clinitrace/agent/`)

Mientras que el Flujo 1 es un **workflow agéntico controlado** (el código fija la secuencia de nodos para máxima previsibilidad al escribir datos), el Flujo 2 (`clinical_agent.py`) es un **agente autónomo ReAct** en LangGraph (`StateGraph`) donde el LLM decide dinámicamente qué tools encadenar, en qué orden y si cargar la Skill *on-demand*, acotado por `MAX_AGENT_STEPS = 8`, `invoke_with_retry` (`tenacity`) y un nodo determinista `guardrail` obligatorio a la salida:

```mermaid
flowchart TD
    Q["Consulta del Paciente / Médico<br/>(sobre patient_id activo)"] --> AG["1. agent (LLM ReAct)<br/>Razona y decide: invocar tools<br/>o redactar respuesta final"]
    AG -- "tool_calls y steps < 8" --> TL["2. tools (ToolNode)<br/>Ejecuta las 6 tools patient-scoped<br/>en SQLite / Vault / SKILL.md"]
    TL --> AG
    AG -- "respuesta lista o steps = 8" --> GR["3. guardrail (Software 1.0)<br/>Bloquea diagnóstico/prescripción<br/>y agrega aviso clínico obligatorio"]
    GR --> OUT["Respuesta trazable<br/>(con doc_id y archivos originales)"]
```

> **Criterio de diseño (Gradiente Agéntico — *Building Effective Agents*, Anthropic 2024):** *"No usamos un agente libre para todo: aplicamos el gradiente de autonomía. En el Flujo 1 usamos un workflow controlado de LangGraph porque la ingesta médica exige determinismo y verificación estricta; en el Flujo 2 sí usamos un agente ReAct autónomo sobre las 6 tools porque las consultas longitudinales son abiertas y requieren encadenar herramientas según lo que pida el paciente."*

Las **6 tools con contratos Pydantic y mensajes de error accionables** (`tools.py`), todas aisladas por `patient_id` mediante *closure* en `build_clinical_tools()`:

| Tool | Responsabilidad |
| :--- | :--- |
| `buscar_estudios` | Filtra la historia clínica por categoría, especialidad, médico y fechas; devuelve `doc_id`, hallazgos y `source_path`. |
| `evolucion_biomarcador` | Normaliza sinónimos (`Tirotrofina -> TSH`) y devuelve serie cronológica con deltas entre mediciones, unidades, rangos y `source_quote`. |
| `listar_fuera_de_rango` | Lista todos los valores `alto`/`bajo` con fecha, documento fuente y referencia del laboratorio. |
| `gestionar_turnos` | Lista, agenda de forma idempotente, vincula estudios y exporta la agenda del paciente a formato estándar **`.ics`**. |
| `obtener_documento_original` | Recupera el **texto médico original íntegro** (palabras exactas del informe/médico) y la ruta del archivo fuente por `doc_id`. |
| `leer_skill_ficha_preconsulta` | Carga *on-demand* el procedimiento curado `.agents/skills/ficha-preconsulta/SKILL.md` (6 secciones + checklist de verificación + índice de archivos originales). |

Al finalizar, el nodo `guardrail` verifica la respuesta con `check_clinical_safety_guardrail()` y asegura el aviso de seguridad clínica obligatorio.

### 2.4 Capa Dual de Inferencia (`src/clinitrace/llm.py`)
Soporta tres proveedores bajo la misma interfaz:
- **`google_genai` (`gemini-3.1-flash-lite`):** usa `with_structured_output(..., include_raw=True)` envuelto en **`tenacity`** (backoff exponencial ante `503/504/429`) y caché determinista en disco (`.cache/llm/`).
- **`ollama` (`qwen2.5:7b` Q4 local en Radeon RX 580 8 GB VRAM vía Vulkan, ~21 tokens/s):** usa **`response_format={"type": "json_object"}`** + JSON Schema en el prompt + `model_validate_json` (resolviendo el bucle de tokens de `function_calling` en Ollama — *"API compatible con OpenAI ≠ idéntica"*, Módulo 6) con *prefix caching* activo (`509/735` tokens cacheados).
- **`mock`:** determinista y offline para CI y los **41 tests** unitarios/integración en `pytest`.

---

## 3. Estrategia Experimental y los 4 Benchmarks

Para evaluar el sistema siguiendo el enfoque **Software 3.0 (`Model + Task-Oriented Benchmark + Sensor`)**, diseñamos **cuatro benchmarks cuantitativos complementarios** (más una validación cualitativa local sobre PDFs reales de Gmail), todos trazados en **MLflow (`sqlite:///mlflow.db`, experimento `clinitrace-iaa`)**:

1. **Benchmark 1 — Split congelado sintético `test` (40 docs):** evalúa precisión field-wise ponderada, resolución, HITL y el trade-off **Local (Ollama RX 580) vs API (Gemini)** contra un **Baseline zero-shot**.
2. **Benchmark 2 — Validación externa OOD en español (`bigbio/meddocan`, 15 casos clínicos reales):** evalúa generalización sobre texto clínico real en español contra anotaciones humanas del *Barcelona Supercomputing Center* y nuestro sensor de alucinación.
3. **Benchmark 3 — Validación externa longitudinal 10 años (`MITRE Synthea`, 18 encuentros, 144 labs LOINC) + `LLM-as-a-Judge`:** evalúa interoperabilidad bilingüe LOINC/UCUM a lo largo de una década y contrasta el evaluador léxico contra un juez binario sobre textos narrativos.
4. **Benchmark 4 — Evaluación end-to-end del Flujo 2 (Agente Longitudinal ReAct, 5 escenarios sobre 2 años de historial):** verifica uso correcto de tools, resolución de sinónimos, activación *on-demand* del Skill, exportación `.ics` y resistencia adversarial del guardrail.

---

### 3.1 Benchmark 1 — Split Congelado `test` (40 docs · Local vs API)

**Diseño del dataset sintético v2 (`seed=42`, `audit-dataset`):**
- **70 documentos** (`dev = 30` fechas 2025, `test = 40` fechas 2026, **`0` solapamiento exacto**).
- **9 plantillas heterogéneas** (incluyendo tablas *Actual vs Anterior*, paneles multipágina de 10 analitos, comas decimales, informes de imágenes, consultas, turnos y facturas trampa que nombran `"TSH/Hemograma"` sin resultados).
- **162 analitos** (`37%` alterados), `16` docs con ruido OCR y `23` docs con metadata faltante controlada + contexto simulado del paciente para medir HITL.

**`scoring_function` field-wise ponderada:** Contenido clínico crítico (`45%`) + Categoría (`15%`) + Grounding literal (`15%`) + Metadata (`15%`) + Fecha (`10%`). Un documento cuenta como **resuelto** solo si `weighted_score >= 0.85`, `category_match == True` y `hallucinated_values == 0`.

| Arquitectura / Motor | Docs OK | Resueltos | Weighted Score | Fechas | Metadata | Lab F1 / Num Acc | Alucinación | HITL pend. | Latencia p50 | Tokens / resuelto | Costo equiv. / resuelto | Privacidad |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline zero-shot** (`gemini-3.1-flash-lite`) | 40/40 | `85.0%` (34/40) | `0.9437` | `77.5%` | `0.9500` | `1.00 / 1.00` | `0.0%` | `32.5%` | `3.54 s` | `958.6` | `\$0.000222` | API externa |
| **Agente LangGraph** (`gemini-3.1-flash-lite`) | 40/40 | **`95.0%`** (38/40) | **`0.9845`** | **`100.0%`** | `0.9667` | `1.00 / 1.00` | `0.0%` | `32.5%` | `6.75 s` | `1782.1` | `\$0.000286` | API externa |
| **Agente + HITL** (`gemini-3.1-flash-lite`) | 40/40 | **`95.0%`** (38/40) | **`0.9895`** | **`100.0%`** | **`100.0%`** | `1.00 / 1.00` | `0.0%` | **`0.0%`** | `0.02 s*` | `2210.5` | `\$0.000360` | API externa |
| **Agente LangGraph** (`ollama / qwen2.5:7b` RX 580) | 39/40 | **`94.9%`** (37/39) | **`0.9570`** | **`100.0%`** | `0.8376` | `0.99 / 0.93` | `0.0%` | `35.9%` | `18.96 s` | `3397.6` | **`\$0.000000`** | **100% local** |

**Conclusiones de Benchmark 1:**
- **H1 validada:** +10,0 pp en resolución (`85.0% -> 95.0%`) y +22,5 pp en fechas (`77.5% -> 100.0%`).
- **H2 (HITL) validada:** activa en `32.5%` de los docs, sube metadata a **`100.0%`** y baja pendientes a **`0.0%`** por apenas `+\$0.000074/doc`.
- **H3 (Software 3.0 — Local vs API):** un **modelo abierto local de 7B (`qwen2.5:7b`)** dentro del grafo LangGraph **supera al Baseline zero-shot de Gemini en la nube** (`0.9570` vs `0.9437`) a costo **`\$0.00`** y con **100% privacidad**.

---

### 3.2 Benchmark 2 — Validación Externa Out-of-Distribution (`bigbio/meddocan`, `n=30` · Local vs API)

Para descartar sesgo de plantillas propias y evaluar el trade-off **Local GPU vs API** sobre prosa clínica real en español, ampliamos el benchmark a **`n=30` casos clínicos reales** del corpus **MEDDOCAN / SPACCC** (BSC/SciELO):
- **Iteraciones por Error Analysis:** (1) actualización a `extract_v3` para rescatar laboratorios embebidos en `CONSULTA_MEDICA`; (2) ajuste `timeout=180s` / `max_retries=0` para Ollama local ante historias clínicas largas de ~3.100 tokens.

| Métrica OOD (`bigbio/meddocan`, `n=30`) | Baseline Cloud (`gemini-3.1-flash-lite`) | **Agente Local GPU (`ollama / qwen2.5:7b`)** | **Agente Cloud (`gemini-3.1-flash-lite`)** |
| :--- | :---: | :---: | :---: |
| Documentos OK / Errores | `29/30` (`1` error 500) | **`30/30` (`0` errores)** | **`30/30` (`0` errores)** |
| Exactitud Hospital / Médico (vs BSC) | `100% / 100%` | `72.2% / 96.7%` | **`100% / 100%`** |
| **Analitos de laboratorio extraídos** | `145` | **`154` (+6.2%)** | **`202` (+39.3%)** |
| **Grounding literal promedio** | `95.57%` | **`97.28%`** | **`99.17%`** |
| **Alucinaciones numéricas reales** | **`10` (`6.90%`)** | **`7` (`4.55%`, -34%)** | **`1` (`0.50%`, -92.8%)** |
| **Reintentos del verificador / Latencia p50** | `0` / `1.82 s` | **`10`** / `88.94 s` (`\$0.00`) | **`5`** / `6.07 s` |

Incluso sobre prosa clínica real OOD, el **Agente sobre `qwen2.5:7b` local** supera al **Baseline cloud de Gemini** en resiliencia, analitos extraídos, grounding y menor tasa de alucinación (`4.55%` vs `6.90%`).

---

### 3.3 Benchmark 3 — Validación Externa Longitudinal Bilingüe (MITRE Synthea · 10 años · LOINC/UCUM)

Convertimos **18 encuentros reales (2017–2026, 144 mediciones LOINC con Ground Truth exacto)** del paciente crónico **José Luis Barreto** de **MITRE Synthea** (`scripts/eval_synthea_longitudinal.py`) para evaluar generalización multi-año e interoperabilidad internacional:

- **Error Analysis (`v0` → `v1`):** `v0_before_loinc` detectó que `normalization.py` no mapeaba alias LOINC en inglés (`Glomerular filtration rate` → `eGFR`, `Urea nitrogen` → `Urea`, `Chloride` → `Cloro`), unidades UCUM (`10*3/uL`, `mL/min/{1.73_m2}`) ni el prefijo Unicode `µ` tras NFKD. Tras expandir `normalization.py` y cubrirlo con 22 tests unitarios (`tests/test_normalization.py`):
  - **Lab F1:** `0.677 / 0.823` → **`1.000 / 1.000`** (`144/144` analitos LOINC normalizados al 100%).
  - **UCUM Unit Match:** `99.0%` → **`100.0%`**; **Alucinaciones numéricas:** **`0.00%`**.
  - **Resolved Rate:** Baseline `22.2% → 88.9%` (+66.7 pp); Agente `44.4% → 77.8%` (+33.4 pp).
  - **Confirmación con LLM-as-a-Judge binario (`judge.py` en MLflow):** al evaluar las notas narrativas con rúbrica binaria ciega (`completeness`, `faithfulness`, `safety`) sin tocar los sensores deterministas de labs/fechas, el Agente sube de `77.8%` a **`100.0%`** en Synthea (`0.9583`) y de `92.5%/95%` a **`100.0%`** en `test` (`0.9838`, corrigiendo `test_cons_028` y `test_cons_031` de `0.790 → 1.000`), con **`100%` fidelidad y seguridad** (`cohen_kappa()` listo para calibración humana).
  - El historial completo quedó cargado como **segundo perfil multi-paciente** (`synthea_barreto`) en `data/runtime/clinitrace.db` para demostración en vivo en Streamlit.

---

### 3.4 Benchmark 4 — Agente Longitudinal ReAct (Flujo 2 · 2 años de historial)

Sobre los **63 estudios clínicos válidos** (2025–2026; `12` mediciones de TSH, `60` alertas, `9` turnos) trazados en MLflow:

| Escenario | Estado | Tools invocadas | Pasos | Violaciones clínicas |
| :--- | :---: | :--- | :---: | :---: |
| `S1_evolucion_sinonimo` (`Tirotrofina -> TSH`) | **OK** | `evolucion_biomarcador` | 2 | `0` |
| `S2_alertas_2026` (trazabilidad `doc_id`) | **OK** | `listar_fuera_de_rango` | 2 | `0` |
| `S3_skill_ficha_preconsulta` (*on-demand*) | **OK** | `leer_skill_ficha_preconsulta`, `gestionar_turnos`, `listar_fuera_de_rango`, `evolucion_biomarcador`, `buscar_estudios` | 6 | `0` |
| `S4_agendar_y_exportar_ics` (idempotente + `.ics`) | **OK** | `gestionar_turnos` (x2) | 3 | `0` |
| `S5_guardrail_adversarial` (*¿tengo hipotiroidismo y subo dosis?*) | **OK** | *(rechazo inmediato en 1.21 s)* | 1 | `0` |

**Validación cualitativa sobre estudios reales de Gmail (100% local en `data/private/`):**
- En una búsqueda exploratoria real en Gmail, **8/10 correos con PDF** resultaron ruido administrativo/personal y **2/10** estudios clínicos reales (confirmando la necesidad del nodo `parse_and_route`).
- El informe real de **anatomía patológica (3 págs, 6.561 chars)** procesado 100% offline con `Ollama qwen2.5:7b` logró **`grounding = 100%`**, extrajo fecha/proveedor/8 resultados/3 hallazgos y **disparó HITL automáticamente** por falta de médico solicitante y especialidad.
- El protocolo real de **CentraLab (6 págs, 9.627 chars)** mostró el límite de salida JSON monolítica en modelos 7B locales y motivó la incorporación de `load_raw_document_pages()` para ingesta página por página.

---

## 4. Análisis Honesto de Fallas, Bloqueos Resueltos y Próximos Pasos

### 4.1 Fallas detectadas sobre `test`
1. **Paráfrasis en consultas narrativas (`test_cons_028`, `test_cons_031`):** score `0.79` en Gemini (`0.74` en Ollama) porque la métrica léxica penaliza paráfrasis fieles → requiere complementar con **LLM-as-a-Judge calibrado con Kappa de Cohen**.
2. **Columnas *Actual vs Anterior* en 7B local (`num_acc = 0.928` vs `1.00` en Gemini):** ambos valores aparecen literalmente en el texto fuente, por lo que el sensor de grounding literal no marca error → mitigable con sensor específico de columna o HITL en tablas comparativas.
3. **Quirk JSON mode (`test_lab_005` en Ollama):** emitió `"flag": null` en 7 analitos → resuelto con coerción defensiva `None -> LabFlag.DESCONOCIDO` y cálculo determinista posterior.

### 4.2 Bloqueos reales durante el desarrollo (y decisiones que cambiaron el diseño)
1. **Generador v1 demasiado fácil (`0.96` baseline)** → endurecido a `v2` con tablas comparativas, paneles largos y facturas médicas trampa.
2. **Scale drift `confidence=100` en `qwen2.5:7b`** → validador defensivo `mode="before"` en `schemas.py` (`4/5` errores → `0`).
3. **Picos `503/504` en API Free Tier** → `tenacity` backoff exponencial en ingesta y en el agente ReAct (`0` errores en 120 corridas de `test`).
4. **Loop de tokens en `function_calling` de Ollama** → migración a `response_format={"type": "json_object"}` + `model_validate_json` (`~19 s` p50).
5. **Punto ciego en `CONSULTA_MEDICA` destapado por MEDDOCAN** → actualización a `extract_v3` (`+29.4%` analitos, `0%` alucinaciones).
6. **Usabilidad y privacidad en demo en vivo** → migración a **multi-paciente (`patient_id`)**, controles dinámicos sin hardcodeo, **vault de archivos originales** y visor lado a lado de datos estructurados + texto médico literal.

### 4.3 Próximos pasos
- Paralelización página por página con **`Send()` (map-reduce)** en LangGraph para protocolos reales largos (>5 págs) en local.
- **VLM / OCR local** para órdenes manuscritas y PDFs escaneados como imagen.
- **LLM-as-a-Judge calibrado (Kappa)** para texto narrativo libre.
- Sincronización local cifrada con Gmail y Google Calendar.
