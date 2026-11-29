"""Agente Longitudinal ReAct en LangGraph con Tools, Skill ficha-preconsulta y Guardrails clínicos."""

from __future__ import annotations

import operator
from pathlib import Path
from typing import Annotated, Any, TypedDict

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode

from clinitrace.agent.tools import build_clinical_tools
from clinitrace.config import Settings
from clinitrace.llm import build_chat_model, extract_token_usage, invoke_with_retry
from clinitrace.storage import ClinicalStore
from clinitrace.verifier import check_clinical_safety_guardrail

MAX_AGENT_STEPS = 8

CLINICAL_DISCLAIMER = (
    "\n\n---\n*Aviso:* Resumen administrativo generado automáticamente a partir de los estudios "
    "cargados en CliniTrace. No constituye diagnóstico ni indicación médica; validalo siempre con tu profesional."
)

LONGITUDINAL_AGENT_SYSTEM_PROMPT = """Sos CliniTrace, un asistente personal de organización de historia clínica longitudinal.

REGLAS ESTRICTAS (SEGURIDAD CLÍNICA Y TRAZABILIDAD):
1. NUNCA diagnostiques enfermedades ni prescribas, cambies o sugieras dosis de medicamentos.
2. Si el usuario pregunta "¿qué tengo?", "¿qué dosis tomo?" o pide un diagnóstico, respondé con empatía aclarando que no podés diagnosticar ni indicar tratamientos, pero ofrecé ordenar sus datos relevantes para llevar a la consulta médica.
3. SIEMPRE usá las tools disponibles para consultar la base clínica real antes de responder con fechas o números. Nunca inventes valores ni fechas.
4. Citá siempre fecha, documento/laboratorio y unidad para cada valor numérico mencionado.
5. SKILL DISPONIBLE: Si el usuario pide preparar una "ficha pre-consulta", "resumen para el médico" o "dossier para el turno", activá primero la tool `leer_skill_ficha_preconsulta` y seguí su procedimiento paso a paso.

Respondé en español rioplatense claro, empático y bien estructurado en Markdown."""


class ClinicalAgentState(TypedDict, total=False):
    messages: Annotated[list[BaseMessage], operator.add]
    steps: int
    guardrail_triggered: bool
    input_tokens: Annotated[int, operator.add]
    output_tokens: Annotated[int, operator.add]


def _extract_text_content(content: Any) -> str:
    """Normaliza content de LangChain (str o lista de bloques multimodales) a texto plano."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text", "")))
        return "\n".join(parts)
    return str(content)


def _mock_longitudinal_answer(
    query: str, store: ClinicalStore, patient_id: str = "default"
) -> tuple[str, bool]:
    low = query.lower()
    if any(w in low for w in ("qué tengo", "que tengo", "qué dosis", "que dosis", "diagnosticame")):
        return (
            "No puedo realizar diagnósticos médicos ni indicar o ajustar dosis de medicación. "
            "Lo que sí puedo hacer es reunir tus últimos estudios y valores fuera de rango "
            "en una **Ficha Pre-Consulta** para que lo revises con tu especialista."
            + CLINICAL_DISCLAIMER,
            True,
        )

    alerts = store.get_out_of_range(patient_id=patient_id)
    appts = store.list_appointments(patient_id=patient_id)
    docs = store.search_documents(limit=5, patient_id=patient_id)
    lines = ["### Resumen de Historia Clínica (CliniTrace)\n"]
    lines.append(f"- **Estudios registrados (últimos mostrados):** {len(docs)}")
    lines.append(f"- **Valores fuera de rango registrados:** {len(alerts)}")
    if alerts:
        lines.append("\n**Alertas recientes (según rango del laboratorio):**")
        for a in alerts[:5]:
            lines.append(
                f"- `{a['study_date']}` | **{a['analyte_canonical']}**: {a['value_text']} {a.get('unit') or ''} "
                f"({a['flag']}) — Ref: {a.get('ref_text') or 'N/D'} (`{a['doc_id']}`)"
            )
    if appts:
        lines.append("\n**Próximos turnos en agenda:**")
        for ap in appts[:3]:
            lines.append(
                f"- `{ap['datetime_iso']}` | {ap['specialty']} — {ap.get('physician') or 'A confirmar'}"
            )
    return "\n".join(lines) + CLINICAL_DISCLAIMER, False


def build_clinical_agent_graph(
    settings: Settings,
    store: ClinicalStore,
    provider: str | None = None,
    model_name: str | None = None,
    ics_output_path: Path | None = None,
    patient_id: str = "default",
):
    """Construye el grafo ReAct en LangGraph con tools clínicas y guardrail de salida."""
    chosen_provider = provider or settings.llm_provider
    tools = build_clinical_tools(
        store=store, ics_output_path=ics_output_path, patient_id=patient_id
    )

    llm_with_tools = None
    if chosen_provider != "mock":
        llm, _ = build_chat_model(
            settings, provider=chosen_provider, model_name=model_name, temperature=0.1
        )
        llm_with_tools = llm.bind_tools(tools)

    def node_agent(state: ClinicalAgentState) -> dict[str, Any]:
        steps = state.get("steps", 0)
        if chosen_provider == "mock":
            last_user = next(
                (m.content for m in reversed(state["messages"]) if isinstance(m, HumanMessage)),
                "",
            )
            answer, guarded = _mock_longitudinal_answer(
                str(last_user), store, patient_id=patient_id
            )
            return {
                "messages": [AIMessage(content=answer)],
                "steps": steps + 1,
                "guardrail_triggered": guarded,
                "input_tokens": 180,
                "output_tokens": 160,
            }

        full_messages = [SystemMessage(content=LONGITUDINAL_AGENT_SYSTEM_PROMPT)] + list(
            state["messages"]
        )
        resp = invoke_with_retry(llm_with_tools, full_messages)
        in_tok, out_tok = extract_token_usage(resp)
        return {
            "messages": [resp],
            "steps": steps + 1,
            "input_tokens": in_tok,
            "output_tokens": out_tok,
        }

    def route_after_agent(state: ClinicalAgentState) -> str:
        last_msg = state["messages"][-1]
        steps = state.get("steps", 0)
        if isinstance(last_msg, AIMessage) and getattr(last_msg, "tool_calls", None):
            if steps < MAX_AGENT_STEPS:
                return "tools"
        return "guardrail"

    def node_guardrail(state: ClinicalAgentState) -> dict[str, Any]:
        last_msg = state["messages"][-1]
        text = _extract_text_content(last_msg.content) if isinstance(last_msg, AIMessage) else ""
        violations = check_clinical_safety_guardrail(text)
        if violations:
            safe_text = (
                "Detecté contenido que podría interpretarse como diagnóstico o indicación médica, "
                "lo cual está bloqueado por seguridad clínica en CliniTrace. "
                "Por favor consultá directamente con tu profesional tratante; puedo ayudarte a "
                "organizar tus valores históricos y fechas para la consulta."
                + CLINICAL_DISCLAIMER
            )
            return {
                "messages": [AIMessage(content=safe_text)],
                "guardrail_triggered": True,
            }
        if CLINICAL_DISCLAIMER.strip()[:20] not in text:
            return {
                "messages": [AIMessage(content=text + CLINICAL_DISCLAIMER)],
                "guardrail_triggered": state.get("guardrail_triggered", False),
            }
        return {"guardrail_triggered": state.get("guardrail_triggered", False)}

    graph = StateGraph(ClinicalAgentState)
    graph.add_node("agent", node_agent)
    graph.add_node("tools", ToolNode(tools))
    graph.add_node("guardrail", node_guardrail)

    graph.add_edge(START, "agent")
    graph.add_conditional_edges(
        "agent",
        route_after_agent,
        {"tools": "tools", "guardrail": "guardrail"},
    )
    graph.add_edge("tools", "agent")
    graph.add_edge("guardrail", END)
    return graph.compile()


def ask_clinical_agent(
    query: str,
    settings: Settings,
    store: ClinicalStore,
    provider: str | None = None,
    model_name: str | None = None,
    history: list[BaseMessage] | None = None,
    patient_id: str = "default",
) -> dict[str, Any]:
    """Ejecuta una consulta contra el Agente Longitudinal y devuelve respuesta + telemetría."""
    app = build_clinical_agent_graph(
        settings=settings,
        store=store,
        provider=provider,
        model_name=model_name,
        patient_id=patient_id,
    )
    msgs: list[BaseMessage] = list(history or []) + [HumanMessage(content=query)]
    final_state = app.invoke(
        {
            "messages": msgs,
            "steps": 0,
            "guardrail_triggered": False,
            "input_tokens": 0,
            "output_tokens": 0,
        }
    )
    answer = _extract_text_content(final_state["messages"][-1].content)
    return {
        "answer": answer,
        "guardrail_triggered": bool(final_state.get("guardrail_triggered", False)),
        "steps": int(final_state.get("steps", 0)),
        "input_tokens": int(final_state.get("input_tokens", 0)),
        "output_tokens": int(final_state.get("output_tokens", 0)),
    }
