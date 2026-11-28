# Revisión de Antecedentes — CliniTrace

## 1. Revisión de Mercado (Productos y Herramientas Existentes)

| Producto / Servicio | Qué resuelve hoy | Limitaciones para nuestro usuario objetivo | Diferenciación de CliniTrace |
| :--- | :--- | :--- | :--- |
| **Portales de Pacientes locales** (ej. Portal HIBA, Swiss Medical, OSDE, laboratorios individuales) | Permiten descargar PDFs de resultados propios de *esa* institución. | Fragmentados por prestador; no unifican estudios externos llegados por email de múltiples laboratorios/médicos ni generan series longitudinales cruzadas. | **Agnóstico de prestador:** ingesta PDFs y correos heterogéneos de múltiples centros en una única historia clínica local. |
| **Apple Health Records / Google Health Connect** | Agregan registros clínicos vía estándares HL7/FHIR en EE. UU. y algunos sistemas compatibles. | Adopción prácticamente nula de interoperabilidad FHIR directa en laboratorios ambulatorios argentinos; atados a un ecosistema móvil propietario. | Funciona sobre el formato real que hoy recibe el paciente argentino (**PDF/mail heterogéneo**), sin esperar integración hospitalaria FHIR. |
| **Guava Health / PicnicHealth / CareClinic** | Apps comerciales para subir estudios, extraer laboratorios y llevar seguimiento de salud. | Servicios pagos/suscripción en la nube donde **datos médicos sensibles (PHI) salen del control del usuario**; pensados principalmente para inglés/EE. UU. | **Privacidad por diseño (Local-First con Ollama)** + trazabilidad auditable (`source_quote`) + confirmación humana conversacional (`HITL`) en español rioplatense. |
| **Chats genéricos con LLM** (ChatGPT / Claude / Gemini web subiendo PDFs) | Pueden resumir un PDF puntual en una sesión conversacional. | Sin esquema persistente longitudinal, sin verificación determinista de números (riesgo de alucinación/omisión), sin idempotencia ni agenda vinculada, y riesgo de privacidad en planes gratuitos. | **Grafo agéntico controlado (LangGraph)** con sensor determinista de *grounding*, normalización canónica de analitos, SQLite idempotente, agenda `.ics` y guardrails clínicos explícitos. |

---

## 2. Revisión de Literatura Científica y Técnica

### A. Extracción de Información Clínica con LLMs y Verificación de Grounding
- **Agrawal et al. (2022) — *Large Language Models are Few-Shot Clinical Information Extractors* (EMNLP):** demostraron que LLMs instructivos superan baselines supervisados en extracción de entidades y relaciones clínicas con pocos ejemplos, pero destacan la sensibilidad al formato de salida y la necesidad de esquemas estructurados y normalización posterior.
- **Goel et al. (2023) / Keloth et al. (2024) — *Clinical Information Extraction & LLM Hallucination Mitigation*:** muestran que en extracción estructurada desde textos clínicos, las métricas estándar son **F1 a nivel campo/entidad** (*field-wise / entity-level F1*), **exact match numérico** y **tasa de alucinación / atribución a fuente (*grounding*)**, y evidencian que combinar LLM con validación determinista (*hybrid verification*) reduce significativamente los errores críticos.
- **Paradigma Software 3.0 & Task-Oriented Benchmarks (Karpathy 2025; cátedra IAA UBA 2026):** plantea evaluar sistemas con IA mediante contratos `input::type -> output::type` y una `scoring_function` **field-wise ponderada** (donde los campos críticos —valor numérico, unidad, fecha y flag clínico— pesan más que metadatos secundarios), midiendo siempre contra un baseline simple y reportando **costo por tarea resuelta**.

### B. Sistemas Agénticos, Orquestación y Human-in-the-Loop
- **Yao et al. (2023) — *ReAct: Synergizing Reasoning and Acting in Language Models*:** base del ciclo *Thought → Action → Observation* que usamos en el Agente Longitudinal para consultar la base clínica con tools con contratos estrictos.
- **Anthropic Engineering (2024–2025) — *Building Effective Agents* y *Writing Effective Tools for Agents*:** recomiendan elegir la arquitectura más simple sobre el gradiente de autonomía; usar workflows/grafos controlados con verificadores y topes cuando el costo del error es alto (como salud) en lugar de agentes completamente libres.
- **Shinn et al. (2023) — *Reflexion*:** muestra que retroalimentar errores verificables como observación en un ciclo iterativo mejora sustancialmente la precisión sin reentrenar pesos; principio aplicado en nuestro loop `extract -> verify_and_normalize -> retry` con sensor determinista.
- **SkillsBench (Li et al., 2026):** evidencia que *skills* procedimentales curadas por humanos con criterios de verificación por paso (`SKILL.md`, como nuestra `ficha-preconsulta`) mejoran el desempeño entre +18 y +25 puntos frente a prompts ad-hoc o skills autogeneradas.

---

## 3. Posicionamiento de CliniTrace
CliniTrace combina lo mejor de ambos mundos: **flexibilidad semántica de LLMs** para leer documentos clínicos argentinos sin parsers frágiles por laboratorio, rodeada de **ingeniería determinista y observabilidad** (sensor de *grounding* literal, normalización canónica, tope de reintentos, pausa HITL selectiva con `interrupt()` en LangGraph, trazas en MLflow y opción de inferencia 100% local con Ollama para privacidad médica).
