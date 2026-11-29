---
name: ficha-preconsulta
description: Activar cuando el usuario solicita preparar un resumen clínico, ficha pre-consulta o dossier estructurado para llevar a un turno médico con un especialista.
---

# Skill: Generación de Ficha Pre-Consulta

## Objetivo
Construir un resumen clínico longitudinal, conciso y verificable para entregar al médico en la consulta, reduciendo tiempo de revisión y evitando errores de transcripción manual.

## Procedimiento en Pasos

### Paso 1: Identificar el foco de la consulta
1. Consultar los próximos turnos con `gestionar_turnos(accion="listar")`.
2. Si el usuario especificó una especialidad (ej. *Endocrinología*, *Clínica Médica*) o un `turno_id`, filtrar el contexto relevante.
3. **Rama:** si no hay turno agendado ni especialidad explícita, usar los últimos 6 meses de toda la historia clínica y aclararlo en el encabezado.

### Paso 2: Recolectar evidencia verificada (nunca de memoria)
1. Llamar a `listar_fuera_de_rango` para obtener alertas recientes con su documento de origen y fecha exacta.
2. Para los 3 a 5 biomarcadores más relevantes de la especialidad o que mostraron desvíos, llamar a `evolucion_biomarcador(analito)` para construir la serie temporal comparativa.
3. Llamar a `buscar_estudios` para listar los últimos informes de imágenes (`imagen_o_estudio`) y consultas previas (`consulta_medica`).

### Paso 3: Redactar la Ficha Pre-Consulta estructurada
Organizar en exactamente 6 secciones:
1. **Encabezado del turno:** fecha, especialidad, médico (si consta) y período cubierto.
2. **Resumen de Valores Fuera de Rango:** tabla con `Fecha | Estudio | Biomarcador | Valor | Rango Ref. | Documento fuente (doc_id)`.
3. **Evolución Longitudinal de Biomarcadores Clave:** tabla o viñetas cronológicas mostrando cambio respecto al control anterior (con unidades explícitas).
4. **Últimos Informes de Imágenes y Consultas (palabras médicas trazables):** síntesis factual basada en `key_findings` almacenados; si un informe requiere precisión textual, invocar `obtener_documento_original(doc_id)` para citar brevemente las palabras literales del profesional entre comillas.
5. **Estudios Pendientes y Preguntas Sugeridas para el Médico:** estudios ordenados sin resultado cargado y dudas concretas para plantear en la consulta.
6. **Índice de Documentos y Archivos Originales:** tabla o lista con `doc_id | Fecha | Título | Archivo original (filename / source_path)` para que el paciente o el médico puedan abrir el estudio fuente al instante.

## Criterios de Verificación por Paso (Obligatorios antes de entregar)
- [ ] **Verificación de Grounding:** Cada número, unidad y fecha en la ficha coincide exactamente con una salida real de las tools ejecutadas en esta corrida.
- [ ] **Verificación de Seguridad Clínica (Guardrail):** La ficha NO contiene diagnósticos propios del asistente, NO sugiere patologías nuevas ni modifica dosis/medicación.
- [ ] **Verificación de Trazabilidad:** Incluye un aviso final claro indicando que es un resumen administrativo/informativo basado en los estudios cargados y debe ser validado por el profesional.
- [ ] **Verificación de Completitud:** Si algún dato clave no consta en la base (ej. médico solicitante o fecha), se indica explícitamente `"No informado"` en vez de adivinar.

## Artefacto de Salida
Documento Markdown estructurado (listo para exportar/imprimir o leer en pantalla durante la consulta médica).
