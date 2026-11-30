# Guía de Defensa Oral (15 min + Preguntas) — CliniTrace

Preparación táctica para preguntas individuales y técnicas de los docentes (**Edgar Altszyler, Matías Grinberg, Francis Felici**) alineada con el programa de **IA Agéntica (UBA 2026)**.

---

## 1. Guion Sugerido de Tiempo (15 minutos exactos)

| Bloque | Slides | Tiempo | Foco principal |
| :--- | :---: | :---: | :--- |
| Problema real, usuario y por qué LLM (no Software 1.0) | 1–2 | 2.5 min | Dolor concreto, alcance y qué queda afuera (cero diagnóstico). |
| Enfoque Software 3.0, hipótesis y dataset sintético v2 | 3–4 | 3.0 min | `scoring_function` ponderada, split `dev`/`test` 0 overlap, validación real local en Gmail. |
| Arquitectura (LangGraph + Sensor + HITL + Agente ReAct + Skill) | 5 | 3.0 min | Gradiente de autonomía, `interrupt()`, idempotencia SQLite, Skill `ficha-preconsulta`. |
| Resultados congelados en `test`, Economía y Local vs API | 6–7 | 3.0 min | H1/H2/H3 validadas con MLflow; hallazgo estrella (`qwen2.5:7b` local > Baseline Gemini); análisis honesto de fallas. |
| Relato real del desarrollo con agentes + Demo rápida / Próximos pasos | 8–10 | 3.5 min | 4 bloqueos reales y cómo se resolvieron; artefactos (`SPEC.md`, `AGENTS.md`, ADRs, `SKILL.md`). |

---

## 2. Banco de 12 Preguntas Difíciles de la Cátedra (y Cómo Responderlas)

### Q1. ¿Por qué usaron un grafo controlado en LangGraph para ingesta en vez de un agente ReAct libre?
> **Respuesta (Módulo 5 — Gradiente de Autonomía):** En salud el costo de error es alto y el flujo de ingesta tiene pasos previsibles (`clasificar → extraer → verificar → pausar si falta contexto → guardar`). Como recomienda *Building Effective Agents*, si el camino puede escribirse de antemano, un grafo controlado con topes (`MAX_RETRIES=2`) es más predecible, más barato en tokens y evita que el modelo decida saltarse la verificación o escribir registros duplicados. Reservamos **ReAct** únicamente para el **Flujo 2** (consultas abiertas longitudinales y armado de ficha pre-consulta), donde las tools necesarias dependen de la pregunta del usuario.

### Q2. ¿Por qué un Baseline zero-shot ya sacó `0.9437`? ¿No es demasiado fácil el dataset?
> **Respuesta honesta (Módulo 6 — Error Analysis):** Justamente detectamos eso en la primera iteración sobre `dev` (`v1`, donde el baseline sacó `0.96`). En lugar de conformarnos, endurecimos el generador (`v2`) agregando **tablas comparativas *Actual vs Anterior***, **paneles multipágina de 10 analitos** y **correos trampa de facturación que mencionan "TSH/Hemograma" sin resultados**. Con eso el baseline cayó a **`85.0%` de documentos resueltos** (`77.5%` en fechas y `0/6` consultas resueltas), mientras el agente subió a **`95.0%`** (+10 pp) y **`100%` en fechas** (+22.5 pp). Además, el verdadero diferencial del grafo se ve en **modelos locales 7B**, donde `qwen2.5:7b` local dentro del grafo superó al baseline cloud de Gemini (`0.9570` vs `0.9437`).

### Q3. Si usan datos sintéticos, ¿cómo garantizan que no hay fuga (*leakage*) ni sobreajuste al generador?
> **Respuesta (Consigna + ADR 0001 + Validación Externa MEDDOCAN):** Tres capas de evidencia: (1) `dev` (30 docs, 2025) y `test` (40 docs, 2026) usan semillas separadas y `audit-dataset` verifica **`dev_test_exact_overlap == 0`**; (2) validamos **Out-of-Distribution sobre 15 casos clínicos reales en español de `bigbio/meddocan` (BSC/SciELO)** trazados en MLflow, donde el Agente v3 acertó `100%` en hospital y médico vs anotaciones humanas, extrajo **+29,4% más analitos reales (`88` vs `68`)** y **bajó las alucinaciones reales de `7.35%` (5/68 en baseline) a `0.0%` (0/88)** activando `retries=1` exactamente en los 2 casos difíciles; y (3) validamos cualitativamente **100% local con Ollama** sobre un PDF real de anatomía patológica de Gmail (`grounding = 100%`, HITL activado).

### Q4. ¿Cómo funciona exactamente el sensor determinista de grounding y cuál es su límite?
> **Respuesta:** `verify_clinical_record()` comprueba que cada número extraído aparezca literalmente en `raw_text` (manejando coma/punto decimal argentino y evitando falsos positivos como `4` dentro de `145` mediante bordes de dígitos) y que `source_quote` tenga coincidencia literal o `>= 75%` de tokens. **Límite honesto (demostrado en `test` con Ollama):** si un informe tiene columna *Actual* y *Anterior*, ambos números existen literalmente en el texto fuente; por eso `qwen2.5:7b` tuvo `0.0%` alucinación numérica pero `0.928` de exactitud numérica al confundir ocasionalmente una celda histórica con la actual.

### Q5. ¿Por qué fallaron `test_cons_028` y `test_cons_031` incluso en Gemini?
> **Respuesta (Módulo 4 y 6 — Deriva/sesgo del evaluador):** En ambos casos (`consulta_medica`) el agente extrajo fecha, metadata y hallazgos correctos, pero **parafraseó** las viñetas narrativas y nuestra métrica léxica de overlap (`>= 50%` de tokens) las penalizó con `0.79`. Es una limitación conocida de métricas léxicas en texto libre: el siguiente paso natural es evaluar esos campos narrativos con un **LLM-as-a-Judge calibrado con Kappa de Cohen contra anotación humana**.

### Q6. ¿Qué pasa con el *Prefix Caching* y el costo cuadrático en sus loops?
> **Respuesta (Módulo 5):** Mantenemos **inmutables** el system prompt y el catálogo de tools durante toda la corrida, y ponemos topes explícitos (`MAX_RETRIES=2` en ingesta y `MAX_AGENT_STEPS=8` en ReAct). De hecho, los logs reales de `ollama serve` en nuestra Radeon RX 580 confirmaron el *prefix caching* activo (`509/735` tokens cacheados en el prompt). Y reportamos siempre **tokens y costo por documento resuelto**, no por llamada aislada.

### Q7. ¿Cómo justifican la economía del sistema y la elección de infraestructura?
> **Respuesta:** En API comercial (`gemini-3.1-flash-lite`), procesar 40 estudios con Agente + HITL cuesta **\$0,014 USD equivalentes** (`\$0.00036/doc`, gratis en Free Tier). En inferencia local (`qwen2.5:7b` Q4 en Radeon RX 580 8 GB VRAM vía Vulkan a ~21 t/s), el costo marginal es **\$0,00** con latencia p50 de `18.96 s` — totalmente aceptable para ingesta asíncrona de correos médicos, eliminando además picos `503 UNAVAILABLE` de APIs externas y garantizando **privacidad soberana de PHI**.

### Q8. ¿Qué diferencia real encontraron entre API OpenAI-compatible de Ollama y Gemini al implementar?
> **Respuesta (Módulo 6 — "Compatible ≠ idéntico"):** Tres hallazgos empíricos reales:
> 1. *Scale drift:* `qwen2.5:7b` devolvió `confidence = 100` (escala 0–100) en 4/5 docs de `dev`, lo que resolvimos con un `@field_validator(mode="before")`.
> 2. *Tool-calling loop:* `with_structured_output` por defecto (`function_calling`) hacía que `qwen2.5:7b` entrara en bucles de tokens en esquemas Pydantic anidados; cambiar a **`response_format={"type": "json_object"}`** + validación Pydantic bajó la latencia de timeout (>120 s) a `~19 s` p50.
> 3. *Null coercion:* en JSON mode, modelos 7B emiten `null` en campos string/enum opcionales (`summary`, `flag`), resuelto con coerción defensiva y cálculo determinista posterior del `flag`.

### Q9. ¿Por qué `ficha-preconsulta` es un Skill (`SKILL.md`) y no parte del System Prompt o una Tool?
> **Respuesta (Módulo 5 — Tabla System Prompt vs Tool vs Skill):** El System Prompt entra en **cada turno** (desperdicia contexto si el usuario solo pregunta por un turno). Una Tool ejecuta código fijo. La Ficha Pre-Consulta es un **procedimiento complejo en 5 pasos con ramas y criterios de verificación por paso** que solo se usa a demanda; al implementarlo como Skill curada por humanos (`.agents/skills/ficha-preconsulta/SKILL.md`) cargada *on-demand* por `leer_skill_ficha_preconsulta`, ahorramos tokens en consultas simples y seguimos la evidencia de *SkillsBench* (Li et al., 2026).

### Q10. ¿Cómo implementaron Human-in-the-Loop y cómo midieron su costo/beneficio?
> **Respuesta (Módulo 6 — `interrupt` + Checkpointer):** El nodo `human_review` usa `interrupt()` de LangGraph con checkpointer, pausando **solo** cuando el verificador marca metadata faltante (`specialty`, `ordering_physician`, `study_date`) o baja confianza (`< 0.75`), antes de `persist_record`. En `test` (40 docs), se activó en `32.5%` de los casos, subió la completitud de metadata de `96.7%` a **`100.0%`**, bajó los pendientes HITL a **`0.0%`**, con un costo marginal de solo **+428 tokens/doc** (`+\$0.000074/doc`).

### Q11. ¿Cómo manejan la idempotencia si un usuario sube el mismo PDF dos veces o reintenta tras un error?
> **Respuesta (Módulo 5 — Diseño de Tools):** Cada documento se hashea con `sha256(raw_text)` y se guarda con índice `UNIQUE(document_hash)` en SQLite (`upsert_document`). Re-ingestar el mismo PDF actualiza metadata/analitos sin duplicar filas. Lo mismo ocurre con turnos (`UNIQUE(datetime_iso, specialty, physician)`). Esto está cubierto por tests automatizados (`test_idempotent_upsert_and_queries` y `test_agent_persists_to_sqlite_idempotently`).

### Q12. ¿Cómo usaron asistentes de IA durante el desarrollo y qué control humano mantuvieron?
> **Respuesta (Consigna + Módulo 5 — Agentic Coding):** Trabajamos siguiendo el flujo *Explorar → Planificar (`SPEC.md`, ADRs) → Implementar → Verificar (`pytest` + `ruff` + MLflow) → Commitear*. Escribimos `AGENTS.md` con reglas explícitas de privacidad y seguridad clínica, definimos los contratos Pydantic y los sensores deterministas primero, y **ningún cambio en prompts o arquitectura se aceptó "a ojo"**: cada ajuste se midió en `dev`, se diagnosticó por *Error Analysis* y se validó finalmente en `test` congelado.

---

### 13. ¿Por qué el Flujo 1 es un grafo fijo y el Flujo 2 un agente ReAct? (Gradiente Agéntico)
> **Respuesta:** Aplicamos el gradiente de autonomía de *Building Effective Agents* (Anthropic, 2024): **no usamos un agente libre para todo**. En el **Flujo 1 (Ingesta)** usamos un *workflow controlado* (`StateGraph`: ruteo → extracción → verificador determinista con loop ≤ 2 → `interrupt()` HITL → SQLite) porque escribir en una historia clínica exige máxima previsibilidad y cero improvisación. En el **Flujo 2 (Consulta Longitudinal)** sí usamos un *agente autónomo ReAct* (`agent ↔ tools → guardrail`, tope 8 pasos) sobre 6 tools aisladas por `patient_id` porque las preguntas del paciente son abiertas y requieren encadenar herramientas dinámicamente (validado `5/5 OK` tanto en el historial sintético de 2 años como en el paciente externo **MITRE Synthea de 10 años**).

---

### 14. ¿Qué pasó al escalar la validación externa MEDDOCAN a `n=30` comparando Gemini vs GPU local?
> **Respuesta:** El hallazgo Software 3.0 se repitió sobre prosa clínica real en español: **Agente LangGraph sobre `qwen2.5:7b` local (`\$0.00`, RX 580, 100% privado)** volvió a superar al **Baseline zero-shot de Gemini en la nube** en resiliencia (`30/30` vs `29/30`), analitos rescatados (`154` vs `145`), grounding (`97.28%` vs `95.57%`) y menor tasa de alucinación (`4.55%` vs `6.90%`, 10 autocorrecciones). Y el **Agente en Gemini** bajó las alucinaciones un **92.8%** (`6.90% → 0.50%`) rescatando **+39.3%** más analitos (`202`). Al mismo tiempo, la corrida expuso honestamente los espacios de mejora en 7B local: `timeout=180s` (ya aplicado), latencia en textos de ~3.100 tokens (`p50 = 88.94 s`, mitigable con *Map-Reduce* `Send()`), y menor precisión en `Hospital` (`72.2%`, mitigable con mejor ruteo + HITL).
