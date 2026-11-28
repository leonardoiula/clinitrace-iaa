# ADR 0003: Inferencia Dual — Gemini API (Free Tier) vs Ollama Local

- **Estado:** Aceptado
- **Fecha:** 2026-11-28

## Contexto
El desarrollo no debe incurrir en costos de API pagos innecesarios, y el dominio clínico exige una alternativa viable para procesar estudios reales sin exponer datos personales a servidores de terceros. Se dispone de una estación de trabajo local (Intel i7, 32 GB RAM, GPU AMD) y acceso a Google AI Studio (Gemini API free tier).

## Decisión
Abstraer la capa de modelos (`src/clinitrace/llm.py`) para soportar `google_genai` (Gemini Flash), `ollama` (modelos abiertos locales cuantizados como `qwen2.5:7b` vía endpoint OpenAI-compatible) y `mock` (para CI/tests deterministas), registrando todas las ejecuciones en **MLflow Tracing** y usando caché local de respuestas para proteger cuotas.

## Consecuencias
- **Positivas:** Cero costo en API durante el desarrollo, privacidad total al correr sobre documentos reales en local, y evidencia experimental directa para la consigna comparando modelo abierto local vs API comercial en calidad, latencia y costo por documento resuelto.
- **Negativas / Trade-offs:** Los modelos locales de 7B pueden requerir prompts más estructurados y tener mayor latencia por documento que APIs cloud; el caché debe invalidarse explícitamente al cambiar prompts o versiones de modelo.
