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


class GeminiService:
    provider_name = "gemini"
    base_url = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"

    def __init__(self) -> None:
        self.settings = get_settings()
        self.default_model = self.settings.gemini_model

    async def _post(self, model: str, payload: dict) -> dict:
        if not self.settings.gemini_api_key:
            raise RuntimeError("GEMINI_API_KEY nao configurada.")

        url = self.base_url.format(model=model)
        params = {"key": self.settings.gemini_api_key}
        async with httpx.AsyncClient(timeout=120.0) as client:
            response = await client.post(url, params=params, json=payload)
            try:
                response.raise_for_status()
            except httpx.HTTPStatusError as exc:
                response_text = exc.response.text.strip()

                if exc.response.status_code == 404 and "model" in response_text.lower():
                    raise RuntimeError(
                        "Modelo Gemini nao encontrado: "
                        f"'{model}'. Atualize GEMINI_MODEL no .env para um id valido, "
                        " ou outro modelo disponivel para a sua chave. "
                        f"Resposta da API: {response_text}"
                    ) from exc

                raise RuntimeError(
                    "Falha ao consultar a Gemini API. "
                    f"Status={exc.response.status_code}. Resposta: {response_text}"
                ) from exc

            return response.json()

    @staticmethod
    def _extract_text(response_data: dict) -> str:
        parts = response_data.get("candidates", [{}])[0].get("content", {}).get("parts", [])
        return "\n".join(part.get("text", "") for part in parts if part.get("text"))

    @staticmethod
    def _map_role(role: str) -> str:
        return "model" if role == "assistant" else "user"

    async def diagnose(self, request: ChatRequest) -> AIResult:
        model = request.model or self.default_model
        context_documents = build_context_documents(request)
        system_parts = [build_diagnosis_system_prompt(request)]

        context_message = format_context_message(context_documents)
        if context_message:
            system_parts.append(context_message)

        contents: list[dict] = []
        for message in request.message_history or []:
            contents.append({"role": self._map_role(message.role), "parts": [{"text": message.content}]})

        user_parts: list[dict] = [{"text": request.message}]
        image_payload = await resolve_image_for_binary_provider(request)
        if image_payload:
            mime_type, encoded = image_payload
            user_parts.append({"inline_data": {"mime_type": mime_type, "data": encoded}})

        contents.append({"role": "user", "parts": user_parts})
        payload = {
            "systemInstruction": {"parts": [{"text": "\n\n".join(system_parts)}]},
            "contents": contents,
            "generationConfig": {"temperature": 0.2},
        }
        response_data = await self._post(model, payload)
        raw_content = self._extract_text(response_data)
        usage_data = response_data.get("usageMetadata", {})
        usage = AIUsage(
            input_tokens=usage_data.get("promptTokenCount", 0),
            output_tokens=usage_data.get("candidatesTokenCount", 0),
            total_tokens=usage_data.get("totalTokenCount", 0),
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
            "systemInstruction": {"parts": [{"text": build_analysis_system_prompt()}]},
            "contents": [
                {
                    "role": "user",
                    "parts": [{"text": f"Analise os seguintes dados:\n```json\n{dump_analysis_payload(request_data)}\n```"}],
                }
            ],
            "generationConfig": {"temperature": 0.2},
        }
        response_data = await self._post(model, payload)
        raw_content = self._extract_text(response_data)
        usage_data = response_data.get("usageMetadata", {})
        usage = AIUsage(
            input_tokens=usage_data.get("promptTokenCount", 0),
            output_tokens=usage_data.get("candidatesTokenCount", 0),
            total_tokens=usage_data.get("totalTokenCount", 0),
        )
        return AIResult(
            data=AnalysisResponse(analysis=raw_content),
            provider=self.provider_name,
            model=model,
            raw_content=raw_content,
            usage=usage,
        )
