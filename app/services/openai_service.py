from openai import AsyncOpenAI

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
    get_request_image_reference,
    parse_chat_response,
)


class OpenAIService:
    provider_name = "openai"

    def __init__(self) -> None:
        self.settings = get_settings()
        self.default_model = self.settings.openai_model
        self._client: AsyncOpenAI | None = None

    def _get_client(self) -> AsyncOpenAI:
        if self._client is None:
            if not self.settings.openai_api_key:
                raise RuntimeError("OPENAI_API_KEY nao configurada.")
            self._client = AsyncOpenAI(api_key=self.settings.openai_api_key)
        return self._client

    def _build_user_content(self, request: ChatRequest) -> list[dict]:
        content = [{"type": "text", "text": request.message}]
        image_reference = get_request_image_reference(request)
        if image_reference:
            content.append({"type": "image_url", "image_url": {"url": image_reference}})
        return content

    async def diagnose(self, request: ChatRequest) -> AIResult:
        client = self._get_client()
        model = request.model or self.default_model
        context_documents = build_context_documents(request)

        messages: list[dict] = [{"role": "system", "content": build_diagnosis_system_prompt(request)}]

        context_message = format_context_message(context_documents)
        if context_message:
            messages.append({"role": "system", "content": context_message})

        for message in request.message_history or []:
            messages.append({"role": message.role, "content": message.content})

        messages.append({"role": "user", "content": self._build_user_content(request)})

        response = await client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=0.2,
        )

        raw_content = response.choices[0].message.content or ""
        usage = AIUsage(
            input_tokens=response.usage.prompt_tokens if response.usage else 0,
            output_tokens=response.usage.completion_tokens if response.usage else 0,
            total_tokens=response.usage.total_tokens if response.usage else 0,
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
        client = self._get_client()
        model = model_override or self.default_model
        messages = [
            {"role": "system", "content": build_analysis_system_prompt()},
            {"role": "user", "content": f"Analise os seguintes dados:\n```json\n{dump_analysis_payload(request_data)}\n```"},
        ]

        response = await client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=0.2,
        )

        raw_content = response.choices[0].message.content or ""
        usage = AIUsage(
            input_tokens=response.usage.prompt_tokens if response.usage else 0,
            output_tokens=response.usage.completion_tokens if response.usage else 0,
            total_tokens=response.usage.total_tokens if response.usage else 0,
        )
        return AIResult(
            data=AnalysisResponse(analysis=raw_content),
            provider=self.provider_name,
            model=model,
            raw_content=raw_content,
            usage=usage,
        )
