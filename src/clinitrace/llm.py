"""Capa de abstracción LLM (Gemini API, Ollama local y Mock) con caché y telemetría de costos."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from clinitrace.config import Settings

# Tarifas de referencia comercial (USD por millón de tokens) para análisis económico del TP.
# Nota: Gemini AI Studio ofrece Free Tier (USD 0), y Ollama local tiene costo marginal USD 0.
MODEL_PRICING_USD_PER_1M: dict[str, tuple[float, float]] = {
    "gemini-3.1-flash-lite": (0.075, 0.30),
    "gemini-3-flash-preview": (0.15, 0.60),
    "gemini-2.5-flash": (0.15, 0.60),
    "gemini-2.0-flash": (0.10, 0.40),
    "gemini-2.5-pro": (1.25, 10.00),
    "qwen2.5:7b": (0.0, 0.0),
    "qwen2.5:3b": (0.0, 0.0),
    "llama3.1:8b": (0.0, 0.0),
    "llama3.2:3b": (0.0, 0.0),
    "mock": (0.0, 0.0),
}


def estimate_cost_usd(model_name: str, input_tokens: int, output_tokens: int) -> float:
    """Estima el costo equivalente en USD dado el modelo y los tokens consumidos."""
    in_price, out_price = MODEL_PRICING_USD_PER_1M.get(model_name, (0.0, 0.0))
    return round((input_tokens * in_price + output_tokens * out_price) / 1_000_000, 6)


def extract_token_usage(message: Any) -> tuple[int, int]:
    """Extrae (input_tokens, output_tokens) de una respuesta LangChain de forma segura."""
    usage = getattr(message, "usage_metadata", None)
    if isinstance(usage, dict):
        in_tok = int(usage.get("input_tokens") or 0)
        out_tok = int(usage.get("output_tokens") or 0)
        if in_tok or out_tok:
            return in_tok, out_tok

    resp_meta = getattr(message, "response_metadata", None)
    if isinstance(resp_meta, dict):
        token_usage = resp_meta.get("token_usage") or resp_meta.get("usage") or {}
        if isinstance(token_usage, dict):
            in_tok = int(
                token_usage.get("prompt_tokens")
                or token_usage.get("input_tokens")
                or token_usage.get("prompt_token_count")
                or 0
            )
            out_tok = int(
                token_usage.get("completion_tokens")
                or token_usage.get("output_tokens")
                or token_usage.get("candidates_token_count")
                or 0
            )
            return in_tok, out_tok
    return 0, 0


class DiskResponseCache:
    """Caché determinista en disco para proteger cuotas de API y acelerar iteraciones."""

    def __init__(self, cache_dir: Path, enabled: bool = True) -> None:
        self.cache_dir = Path(cache_dir)
        self.enabled = enabled
        if self.enabled:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _key_path(self, namespace: str, payload: dict[str, Any]) -> Path:
        raw = json.dumps(payload, sort_keys=True, ensure_ascii=False)
        digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()
        return self.cache_dir / f"{namespace}_{digest}.json"

    def get(self, namespace: str, payload: dict[str, Any]) -> dict[str, Any] | None:
        if not self.enabled:
            return None
        path = self._key_path(namespace, payload)
        if not path.exists():
            return None
        return json.loads(path.read_text(encoding="utf-8"))

    def set(self, namespace: str, payload: dict[str, Any], value: dict[str, Any]) -> None:
        if not self.enabled:
            return
        path = self._key_path(namespace, payload)
        path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def build_chat_model(
    settings: Settings,
    provider: str | None = None,
    model_name: str | None = None,
    temperature: float = 0.0,
) -> tuple[Any, str]:
    """Construye el modelo de chat LangChain según el proveedor elegido.

    Retorna (chat_model, resolved_model_name).
    """
    chosen_provider = provider or settings.llm_provider

    if chosen_provider == "google_genai":
        from langchain_google_genai import ChatGoogleGenerativeAI

        if not settings.google_api_key:
            raise ValueError(
                "Falta GOOGLE_API_KEY en el archivo .env. "
                "Generá una clave gratuita en https://aistudio.google.com/apikey"
            )
        resolved = model_name or settings.gemini_model
        llm = ChatGoogleGenerativeAI(
            model=resolved,
            google_api_key=settings.google_api_key,
            temperature=temperature,
            timeout=45,
            max_retries=2,
        )
        return llm, resolved

    if chosen_provider == "ollama":
        from langchain_openai import ChatOpenAI

        resolved = model_name or settings.ollama_model
        llm = ChatOpenAI(
            model=resolved,
            base_url=settings.ollama_base_url,
            api_key="ollama",
            temperature=temperature,
            timeout=120,
        )
        return llm, resolved

    raise ValueError(
        f"Proveedor '{chosen_provider}' no requiere cliente ChatModel externo "
        "(use 'google_genai' u 'ollama')."
    )
