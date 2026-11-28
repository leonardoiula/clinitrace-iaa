# ADR 0002: Grafo LangGraph con Verificador Determinista y HITL (`interrupt`)

- **Estado:** Aceptado
- **Fecha:** 2026-11-28

## Contexto
En extracción clínica, un agente ReAct totalmente libre incurre en más tokens, menor previsibilidad y riesgo de alucinar valores numéricos o duplicar registros. Por otro lado, un prompt *zero-shot* simple falla ante layouts heterogéneos, omite normalización de sinónimos y no interactúa con el paciente cuando falta contexto fuera del PDF.

## Decisión
Adoptar **Graph Engineering en LangGraph** para el flujo de ingesta (`parse_and_route -> extract_structured -> verify_and_normalize -> [loop MAX_RETRIES=2] -> human_review (interrupt) -> persist_record`):
1. Un **sensor determinista** verifica que cada valor numérico y cita (`source_quote`) exista en el documento fuente y valida coherencia de rangos/fechas antes de aceptar la extracción.
2. El nodo `human_review` usa `interrupt()` con checkpointer SQLite **solo** ante baja confianza persistente o metadata contextual faltante.
3. La persistencia en SQLite es **idempotente** mediante `sha256` del documento.

## Consecuencias
- **Positivas:** Control determinista de errores críticos, trazabilidad de cada dato a su texto fuente, costo acotado por tope de reintentos y pausa humana medible.
- **Negativas / Trade-offs:** Mayor complejidad de estado y pruebas respecto a un encadenamiento lineal; requiere mantener coherente el esquema Pydantic y las reglas de normalización.
