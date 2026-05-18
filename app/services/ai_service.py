from fastapi import HTTPException

from app.config import get_settings
from app.schemas.analysis import AnalysisRequest
from app.schemas.chat import ChatRequest
from app.services.anthropic_service import AnthropicService
from app.services.gemini_service import GeminiService
from app.services.openai_service import OpenAIService
from app.services.provider_common import AIResult


_settings = get_settings()
_providers = {
    "openai": OpenAIService(),
    "anthropic": AnthropicService(),
    "gemini": GeminiService(),
}


def _resolve_provider_name(provider_name: str | None) -> str:
    resolved = (provider_name or _settings.default_ai_provider).strip().lower()
    if resolved not in _providers:
        available = ", ".join(sorted(_providers))
        raise HTTPException(status_code=400, detail=f"Provider '{resolved}' nao suportado. Disponiveis: {available}.")
    return resolved


def get_response_headers(result: AIResult) -> dict[str, str]:
    return {
        "X-AI-Provider": result.provider,
        "X-AI-Model": result.model,
        "X-Input-Tokens": str(result.usage.input_tokens),
        "X-Output-Tokens": str(result.usage.output_tokens),
        "X-Total-Tokens": str(result.usage.total_tokens),
    }


async def ask_ai(request: ChatRequest) -> AIResult:
    provider = _providers[_resolve_provider_name(request.provider)]
    return await provider.diagnose(request)


async def analyze(request: AnalysisRequest) -> AIResult:
    provider = _providers[_resolve_provider_name(request.provider)]
    return await provider.analyze(request.data, provider_override=request.provider, model_override=request.model)
