"""Cliente mínimo del servidor local de LM Studio (API compatible con OpenAI, de PromptCut).

Solo biblioteca estándar. La respuesta se pide en streaming para poder
cancelarla entre fragmentos y con ``response_format`` de tipo ``json_schema``,
que LM Studio impone con una gramática: el contenido siempre es JSON del
esquema pedido (o nada, si el modelo agota los tokens razonando).
"""

from __future__ import annotations

import json
import os
import socket
import threading
import urllib.error
import urllib.request
from collections.abc import Mapping
from dataclasses import dataclass

DEFAULT_BASE_URL = "http://localhost:1234/v1"
# Elegido tras probarlo en un RTX 3050 de 6 GB: cabe en la VRAM, no razona
# (responde en ~5 s) y acertó las instrucciones de prueba. Los Qwen3.5
# razonan sin límite por esta API y no llegan a contestar.
DEFAULT_MODEL = "qwen2.5-7b-instruct"


class LLMError(Exception):
    """Fallo al obtener una respuesta utilizable del modelo."""


class LLMCancelled(LLMError):
    pass


class LLMTruncated(LLMError):
    """La respuesta se cortó al agotar ``max_tokens``: hay que pedir menos de una vez."""


@dataclass(frozen=True, slots=True)
class LLMConfig:
    base_url: str = DEFAULT_BASE_URL
    model: str = DEFAULT_MODEL
    # Incluye la carga del modelo si LM Studio lo carga bajo demanda.
    timeout_s: float = 180.0
    max_tokens: int = 768

    @classmethod
    def from_env(cls, model: str | None = None) -> LLMConfig:
        return cls(
            base_url=os.environ.get("MEETIA_LLM_URL", DEFAULT_BASE_URL).rstrip("/"),
            model=model or os.environ.get("MEETIA_LLM_MODEL", DEFAULT_MODEL),
        )


def _open(request: urllib.request.Request, config: LLMConfig):
    try:
        return urllib.request.urlopen(request, timeout=config.timeout_s)
    except urllib.error.HTTPError as exc:
        detail = exc.read(2000).decode("utf-8", "replace")
        try:
            detail = json.loads(detail)["error"]["message"]
        except (ValueError, KeyError, TypeError):
            pass
        raise LLMError(f"LM Studio respondió {exc.code}: {detail}") from exc
    except (urllib.error.URLError, socket.timeout, ConnectionError) as exc:
        raise LLMError(
            f"No se pudo conectar con LM Studio en {config.base_url} ({exc}). "
            "Comprueba que el servidor local está iniciado (pestaña Developer → Start Server)."
        ) from exc


def list_models(config: LLMConfig) -> list[str]:
    """Modelos de chat disponibles (descarta los de embeddings)."""
    request = urllib.request.Request(f"{config.base_url}/models")
    with _open(request, LLMConfig(config.base_url, config.model, timeout_s=5.0)) as response:
        data = json.load(response)
    ids = [item.get("id") for item in data.get("data", []) if isinstance(item, Mapping)]
    return [i for i in ids if isinstance(i, str) and "embed" not in i.lower()]


def chat_json(
    config: LLMConfig,
    messages: list[dict[str, str]],
    schema: Mapping[str, object],
    cancel: threading.Event,
) -> dict:
    """Envía la conversación y devuelve el objeto JSON de la respuesta."""
    body = {
        "model": config.model,
        "messages": messages,
        "temperature": 0,
        "max_tokens": config.max_tokens,
        "stream": True,
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "respuesta", "strict": True, "schema": schema},
        },
    }
    request = urllib.request.Request(
        f"{config.base_url}/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
    )
    content: list[str] = []
    reasoning_chars = 0
    finish_reason = None
    with _open(request, config) as response:
        try:
            for raw_line in response:
                if cancel.is_set():
                    raise LLMCancelled("Cancelado")
                line = raw_line.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    break
                try:
                    chunk = json.loads(payload)
                except ValueError as exc:
                    raise LLMError(f"Fragmento de respuesta ilegible: {payload[:200]}") from exc
                if "error" in chunk:
                    raise LLMError(f"Error de LM Studio: {chunk['error']}")
                for choice in chunk.get("choices", []):
                    delta = choice.get("delta") or {}
                    content.append(delta.get("content") or "")
                    reasoning_chars += len(delta.get("reasoning_content") or "")
                    finish_reason = choice.get("finish_reason") or finish_reason
        except (socket.timeout, ConnectionError) as exc:
            raise LLMError(f"Se perdió la conexión con LM Studio: {exc}") from exc

    text = "".join(content).strip()
    if not text:
        hint = (" Parece un modelo con razonamiento; usa uno sin razonamiento "
                f"(p. ej. {DEFAULT_MODEL}).") if reasoning_chars else ""
        raise LLMError(f"El modelo «{config.model}» no devolvió ninguna respuesta.{hint}")
    try:
        result = json.loads(text)
    except ValueError as exc:
        if finish_reason == "length":
            raise LLMTruncated("La respuesta del modelo se cortó (se agotaron los tokens)") from exc
        raise LLMError(f"La respuesta del modelo no es JSON válido: {text[:300]}") from exc
    if not isinstance(result, dict):
        raise LLMError(f"La respuesta del modelo no es un objeto JSON: {text[:300]}")
    return result
