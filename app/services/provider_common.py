import base64
import json
import mimetypes
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import httpx
from loguru import logger

from app.config import get_settings
from app.constants import defaults, prompts
from app.schemas.chat import ChatRequest, ChatResponse
from app.services.chroma.chroma_service import ChromaService


Path("logs").mkdir(parents=True, exist_ok=True)
logger.add("logs/ai-service.log", rotation="1 MB", level="INFO", backtrace=True, diagnose=False)

_chroma_service = ChromaService()


@dataclass(slots=True)
class AIUsage:
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0


@dataclass(slots=True)
class AIResult:
    data: Any
    provider: str
    model: str
    raw_content: str
    usage: AIUsage = field(default_factory=AIUsage)
    context_documents: list[dict[str, Any]] = field(default_factory=list)


class AIProvider(Protocol):
    provider_name: str
    default_model: str

    async def diagnose(self, request: ChatRequest) -> AIResult:
        ...

    async def analyze(self, request_data: dict, provider_override: str | None = None, model_override: str | None = None) -> AIResult:
        ...


def build_diagnosis_system_prompt(request: ChatRequest) -> str:
    title_field = prompts.TITULO_FIELD + ",\n  " if not request.message_history else ""
    return prompts.DIAGNOSIS_SYSTEM_PROMPT.format(titulo=title_field).strip()


def build_analysis_system_prompt() -> str:
    return prompts.ANALYSIS_SYSTEM_PROMPT.strip()


def build_context_documents(request: ChatRequest) -> list[dict[str, Any]]:
    if not request.use_context:
        return []
    return _chroma_service.build_context(request.message, n_results=get_settings().rag_default_results)


def format_context_message(context_documents: list[dict[str, Any]]) -> str:
    if not context_documents:
        return ""

    lines = ["Contexto técnico recuperado da base vetorial:"]
    for item in context_documents:
        source = item.get("metadata", {}).get("source", "fonte_desconhecida")
        distance = item.get("distance")
        score_text = f" | distancia={distance:.4f}" if isinstance(distance, (int, float)) else ""
        lines.append(f"- Fonte: {source}{score_text}")
        lines.append(item["document"])
    return "\n".join(lines)


def extract_json_payload(raw_content: str) -> dict[str, Any]:
    cleaned = raw_content.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```[a-zA-Z0-9_-]*\n", "", cleaned)
        cleaned = re.sub(r"\n```$", "", cleaned)

    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if not match:
            raise
        return json.loads(match.group(0))


def parse_chat_response(raw_content: str) -> ChatResponse:
    try:
        return ChatResponse(**extract_json_payload(raw_content))
    except Exception:
        logger.warning("Nao foi possivel converter a resposta do provedor em JSON valido.")
        if raw_content.strip():
            return ChatResponse(categoria="Informativo", mensagem=raw_content.strip())
        return ChatResponse(**defaults.FALLBACK_RESPONSE)


def get_request_image_reference(request: ChatRequest) -> str | None:
    if request.image_data_url:
        return request.image_data_url
    if request.image_url:
        return str(request.image_url)
    return None


def split_data_url(data_url: str) -> tuple[str, str]:
    if not data_url.startswith("data:") or ";base64," not in data_url:
        raise ValueError("image_data_url deve estar no formato data:<mime>;base64,<dados>.")
    header, encoded = data_url.split(",", 1)
    mime_type = header[5:].split(";")[0]
    return mime_type, encoded


async def resolve_image_for_binary_provider(request: ChatRequest) -> tuple[str, str] | None:
    image_reference = get_request_image_reference(request)
    if not image_reference:
        return None

    if image_reference.startswith("data:"):
        return split_data_url(image_reference)

    async with httpx.AsyncClient(timeout=30.0) as client:
        response = await client.get(image_reference)
        response.raise_for_status()
        mime_type = response.headers.get("content-type") or mimetypes.guess_type(image_reference)[0] or "image/jpeg"
        encoded = base64.b64encode(response.content).decode("utf-8")
        return mime_type, encoded


def dump_analysis_payload(data: dict[str, Any]) -> str:
    return json.dumps(data, ensure_ascii=False, indent=2)
