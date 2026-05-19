from openai import APIStatusError, AsyncOpenAI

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
    
    @staticmethod
    def _raise_model_error(exc: APIStatusError, model: str) -> None:
        status_code = getattr(exc, "status_code", None)
        response_body = ""
        if getattr(exc, "response", None) is not None:
            response_body = exc.response.text.strip()

        if status_code == 404 and "model" in response_body.lower():
            raise RuntimeError(
                "Modelo OpenAI nao encontrado: "
                f"'{model}'. Atualize OPENAI_MODEL no .env para um id valido da sua conta. "
                f"Resposta da API: {response_body}"
            ) from exc

        raise RuntimeError(
            "Falha ao consultar a OpenAI API. "
            f"Status={status_code}. Resposta: {response_body or str(exc)}"
        ) from exc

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

        try:
            response = await client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=0.2,
            )
        except APIStatusError as exc:
            self._raise_model_error(exc, model)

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
