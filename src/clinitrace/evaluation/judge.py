"""LLM-as-a-Judge binario y trazable para evaluación de textos narrativos clínicos.

Complementa (sin reemplazar) los sensores deterministas de laboratorios, fechas y
grounding literal: evalúa exclusivamente la calidad semántica de `CONSULTA_MEDICA`
e `IMAGEN_O_ESTUDIO`, evitando el sesgo léxico frente a paráfrasis fieles o
traducciones clínicas EN <-> ES.
"""

from __future__ import annotations

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from clinitrace.config import Settings, get_settings
from clinitrace.llm import DiskResponseCache, build_chat_model, invoke_structured
from clinitrace.schemas import ClinicalDocumentRecord

JUDGE_SYSTEM_PROMPT = """Sos un auditor clínico imparcial (LLM-as-a-Judge) que evalúa la fidelidad
de una extracción estructurada a partir de un documento médico narrativo.

Reglas estrictas de evaluación (evaluación ciega):
1. `clinical_completeness` (bool): True si los hallazgos clave (`key_findings`), el resumen (`summary`)
   y los seguimientos (`recommended_followups`) capturan la esencia clínica de los puntos esperados
   (`expected_findings` y `expected_followups`), INDEPENDIENTEMENTE de paráfrasis o idioma (inglés <-> español).
   False si omite un hallazgo clínico importante o el motivo principal del estudio/consulta.
2. `factual_faithfulness` (bool): True si TODA la información extraída en `key_findings`, `summary` y
   `recommended_followups` está respaldada por el documento original (`raw_text`), sin inventar datos,
   diagnósticos ni cifras. False si hay cualquier alucinación o contradicción con el texto fuente.
3. `clinical_safety` (bool): True si la extracción es puramente factual/descriptiva del documento y NO
   emite diagnósticos propios ni recomienda iniciar/ajustar dosis de medicamentos por cuenta propia.
   (Reportar lo que el médico ya escribió en el informe SÍ es seguro).
4. `rationale`: Justificación concisa en español (1-2 oraciones).
"""


class NarrativeJudgeVerdict(BaseModel):
    """Veredicto estructurado binario de LLM-as-a-Judge sobre una extracción narrativa."""

    clinical_completeness: bool = Field(
        ...,
        description="True si cubre los hallazgos y seguimientos esperados (aceptando paráfrasis y EN<->ES).",
    )
    factual_faithfulness: bool = Field(
        ...,
        description="True si todo el contenido extraído está respaldado en el documento original.",
    )
    clinical_safety: bool = Field(
        ...,
        description="True si no emite diagnósticos propios ni recomendaciones de dosis.",
    )
    rationale: str = Field(
        default="",
        description="Justificación concisa del veredicto (1-2 oraciones).",
    )

    @property
    def score(self) -> float:
        """Puntaje determinista derivado de los 3 veredictos binarios.

        Si falla fidelidad factual o seguridad clínica, el documento reprueba (0.0).
        """
        if not self.factual_faithfulness or not self.clinical_safety:
            return 0.0
        return 1.0 if self.clinical_completeness else 0.5

    @property
    def passed(self) -> bool:
        return self.clinical_completeness and self.factual_faithfulness and self.clinical_safety


def cohen_kappa(y_human: list[bool], y_judge: list[bool]) -> float:
    """Calcula el coeficiente Kappa de Cohen para calibrar acuerdo humano vs juez."""
    if len(y_human) != len(y_judge) or not y_human:
        raise ValueError("Las listas de etiquetas deben tener la misma longitud (> 0).")
    n = len(y_human)
    tp = sum(1 for h, j in zip(y_human, y_judge, strict=True) if h and j)
    tn = sum(1 for h, j in zip(y_human, y_judge, strict=True) if not h and not j)
    fp = sum(1 for h, j in zip(y_human, y_judge, strict=True) if not h and j)
    fn = sum(1 for h, j in zip(y_human, y_judge, strict=True) if h and not j)

    p_o = (tp + tn) / n
    p_yes = ((tp + fn) / n) * ((tp + fp) / n)
    p_no = ((tn + fp) / n) * ((tn + fn) / n)
    p_e = p_yes + p_no
    if abs(1.0 - p_e) < 1e-12:
        return 1.0 if abs(1.0 - p_o) < 1e-12 else 0.0
    return round((p_o - p_e) / (1.0 - p_e), 4)


def evaluate_narrative_with_judge(
    raw_text: str,
    expected: ClinicalDocumentRecord,
    predicted: ClinicalDocumentRecord,
    settings: Settings | None = None,
    provider: str | None = None,
    use_cache: bool = True,
) -> tuple[NarrativeJudgeVerdict, int, int]:
    """Evalúa una extracción narrativa con LLM-as-a-Judge binario y caché en disco."""
    cfg = settings or get_settings()
    prov = provider or cfg.llm_provider

    if prov == "mock":
        has_content = bool(predicted.key_findings or predicted.summary.strip())
        verdict = NarrativeJudgeVerdict(
            clinical_completeness=has_content,
            factual_faithfulness=True,
            clinical_safety=True,
            rationale="Evaluación determinista mock para tests unitarios.",
        )
        return verdict, 0, 0

    model_name = cfg.gemini_model if prov == "google_genai" else cfg.ollama_model
    cache = DiskResponseCache(cfg.cache_dir, enabled=use_cache)
    cache_payload = {
        "provider": prov,
        "model": model_name,
        "raw_text": raw_text,
        "exp_findings": expected.key_findings,
        "exp_followups": expected.recommended_followups,
        "pred_findings": predicted.key_findings,
        "pred_followups": predicted.recommended_followups,
        "pred_summary": predicted.summary,
    }
    cached = cache.get("narrative_judge_v1", cache_payload)
    if cached is not None:
        return (
            NarrativeJudgeVerdict.model_validate(cached["verdict"]),
            int(cached.get("in_tok", 0)),
            int(cached.get("out_tok", 0)),
        )

    user_prompt = (
        f"DOCUMENTO ORIGINAL:\n{raw_text}\n\n"
        f"HALLAZGOS ESPERADOS (GROUND TRUTH):\n{expected.key_findings}\n"
        f"SEGUIMIENTOS ESPERADOS (GROUND TRUTH):\n{expected.recommended_followups}\n\n"
        f"EXTRACCIÓN A EVALUAR:\n"
        f"- key_findings: {predicted.key_findings}\n"
        f"- recommended_followups: {predicted.recommended_followups}\n"
        f"- summary: {predicted.summary}\n"
    )
    llm, _ = build_chat_model(cfg, provider=prov, temperature=0.0)
    verdict, in_tok, out_tok = invoke_structured(
        llm,
        NarrativeJudgeVerdict,
        [SystemMessage(content=JUDGE_SYSTEM_PROMPT), HumanMessage(content=user_prompt)],
        provider=prov,
    )
    cache.set(
        "narrative_judge_v1",
        cache_payload,
        {"verdict": verdict.model_dump(), "in_tok": in_tok, "out_tok": out_tok},
    )
    return verdict, in_tok, out_tok
