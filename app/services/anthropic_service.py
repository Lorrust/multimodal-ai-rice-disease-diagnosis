import httpx

from app.config import get_settings
from app.schemas.analysis import AnalysisResponse
from app.schemas.chat import ChatRequest
from app.services.provider_common import (
    AIResult,
    AIUsage,
    build_analysis_system_prompt,
    build_context_documents,
    build_diagnosis_system_prompt,
    dump_analysis_payload,
    format_context_message,
    parse_chat_response,
    resolve_image_for_binary_provider,
)


class AnthropicService:
    provider_name = "anthropic"
    base_url = "https://api.anthropic.com/v1/messages"

    def __init__(self) -> None:
        self.settings = get_settings()
        self.default_model = self.settings.anthropic_model

    def _headers(self) -> dict[str, str]:
        if not self.settings.anthropic_api_key:
            raise RuntimeError("ANTHROPIC_API_KEY nao configurada.")
        return {
            "x-api-key": self.settings.anthropic_api_key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        }

    async def _post(self, payload: dict) -> dict:
        async with httpx.AsyncClient(timeout=120.0) as client:
            response = await client.post(self.base_url, headers=self._headers(), json=payload)
            try:
                response.raise_for_status()
            except httpx.HTTPStatusError as exc:
                response_text = exc.response.text.strip()
                model_name = payload.get("model", self.default_model)

                if exc.response.status_code == 404 and "model" in response_text.lower():
                    raise RuntimeError(
                        "Modelo Anthropic nao encontrado: "
                        f"'{model_name}'. Atualize ANTHROPIC_MODEL no .env para um id valido, "
                        "ou um snapshot suportado pela sua conta. "
                        f"Resposta da API: {response_text}"
                    ) from exc

                raise RuntimeError(
                    "Falha ao consultar a Anthropic API. "
                    f"Status={exc.response.status_code}. Resposta: {response_text}"
                ) from exc

            return response.json()

    async def diagnose(self, request: ChatRequest) -> AIResult:
        model = request.model or self.default_model
        context_documents = build_context_documents(request)
        system_parts = [build_diagnosis_system_prompt(request)]

        context_message = format_context_message(context_documents)
        if context_message:
            system_parts.append(context_message)

        messages: list[dict] = []
        for message in request.message_history or []:
            messages.append({"role": message.role, "content": message.content})

        user_content: list[dict] = [{"type": "text", "text": request.message}]
        image_payload = await resolve_image_for_binary_provider(request)
        if image_payload:
            mime_type, encoded = image_payload
            user_content.append(
                {
                    "type": "image",
                    "source": {"type": "base64", "media_type": mime_type, "data": encoded},
                }
            )
        messages.append({"role": "user", "content": user_content})

        payload = {
            "model": model,
            "system": "\n\n".join(system_parts),
            "messages": messages,
            "temperature": 0.2,
            "max_tokens": 1024,
        }
        response_data = await self._post(payload)
        raw_content = "".join(block.get("text", "") for block in response_data.get("content", []))
        usage_data = response_data.get("usage", {})
        usage = AIUsage(
            input_tokens=usage_data.get("input_tokens", 0),
            output_tokens=usage_data.get("output_tokens", 0),
            total_tokens=usage_data.get("input_tokens", 0) + usage_data.get("output_tokens", 0),
        )
        return AIResult(
            data=parse_chat_response(raw_content),
            provider=self.provider_name,
            model=model,
            raw_content=raw_content,
            usage=usage,
            context_documents=context_documents,
        )

    async def analyze(self, request_data: dict, provider_override: str | None = None, model_override: str | None = None) -> AIResult:
        model = model_override or self.default_model
        payload = {
            "model": model,
            "system": build_analysis_system_prompt(),
            "messages": [
                {
                    "role": "user",
                    "content": f"Analise os seguintes dados:\n```json\n{dump_analysis_payload(request_data)}\n```",
                }
            ],
            "temperature": 0.2,
            "max_tokens": 1024,
        }
        response_data = await self._post(payload)
        raw_content = "".join(block.get("text", "") for block in response_data.get("content", []))
        usage_data = response_data.get("usage", {})
        usage = AIUsage(
            input_tokens=usage_data.get("input_tokens", 0),
            output_tokens=usage_data.get("output_tokens", 0),
            total_tokens=usage_data.get("input_tokens", 0) + usage_data.get("output_tokens", 0),
        )
        return AIResult(
            data=AnalysisResponse(analysis=raw_content),
            provider=self.provider_name,
            model=model,
            raw_content=raw_content,
            usage=usage,
        )
