from __future__ import annotations

import argparse
import asyncio
import base64
import json
import mimetypes
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import httpx
import pandas as pd
from loguru import logger

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import get_settings
from app.main import app
from app.services.embeddings.generator import get_text_embeddings
from scripts.benchmark.dataset import build_evaluation_dataframe


BENCHMARK_PROMPT = (
    "Analise a imagem da folha de arroz e retorne o JSON de diagnostico no formato esperado pela API. "
    "Identifique a doenca corretamente ou informe se a folha esta saudavel."
)


@dataclass(slots=True)
class ModelTarget:
    provider: str
    model: str
    label: str


def parse_args() -> argparse.Namespace:
    settings = get_settings()
    parser = argparse.ArgumentParser(description="Executa o benchmark multimodal do IAgro.")
    parser.add_argument("--sample-size", type=int, default=settings.benchmark_sample_size)
    parser.add_argument("--concurrency", type=int, default=settings.benchmark_concurrency)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent / "results")
    parser.add_argument("--providers", nargs="*", choices=["openai", "anthropic", "gemini"], default=None)
    parser.add_argument("--api-base-url", default=settings.benchmark_api_base_url)
    parser.add_argument("--disable-context", action="store_true")
    parser.add_argument("--skip-analysis", action="store_true")
    parser.add_argument("--no-asgi-transport", action="store_true")
    return parser.parse_args()


def build_targets(selected_providers: list[str] | None) -> list[ModelTarget]:
    settings = get_settings()
    targets = [
        ModelTarget(provider="openai", model=settings.openai_model, label=settings.openai_model),
        ModelTarget(provider="anthropic", model=settings.anthropic_model, label=settings.anthropic_model),
        ModelTarget(provider="gemini", model=settings.gemini_model, label=settings.gemini_model),
    ]
    if not selected_providers:
        return targets
    allowed = set(selected_providers)
    return [target for target in targets if target.provider in allowed]


def image_path_to_data_url(image_path: str) -> str:
    file_path = Path(image_path)
    mime_type = mimetypes.guess_type(file_path.name)[0] or "image/jpeg"
    encoded = base64.b64encode(file_path.read_bytes()).decode("utf-8")
    return f"data:{mime_type};base64,{encoded}"


def build_prediction_text(payload: dict[str, Any], fallback_text: str) -> str:
    fields = [
        payload.get("titulo"),
        payload.get("categoria"),
        payload.get("tipo"),
        payload.get("descricao"),
        payload.get("recomendacao"),
        payload.get("mensagem"),
    ]
    prediction_text = " ".join(str(value).strip() for value in fields if value)
    return prediction_text or fallback_text.strip()


def cosine_similarity(text_a: str, text_b: str) -> float:
    embedding_a = get_text_embeddings(text_a)
    embedding_b = get_text_embeddings(text_b)

    dot_product = float((embedding_a * embedding_b).sum())
    norm_a = float((embedding_a * embedding_a).sum()) ** 0.5
    norm_b = float((embedding_b * embedding_b).sum()) ** 0.5

    if not norm_a or not norm_b:
        return 0.0
    return dot_product / (norm_a * norm_b)


def safe_float(value: str | None) -> float | None:
    if value in (None, ""):
        return None
    try:
        return float(value)
    except ValueError:
        return None


def safe_int(value: str | None) -> int:
    if value in (None, ""):
        return 0
    try:
        return int(float(value))
    except ValueError:
        return 0


async def create_client(api_base_url: str, use_asgi_transport: bool, timeout: float) -> httpx.AsyncClient:
    if use_asgi_transport:
        return httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://benchmark.local",
            timeout=timeout,
        )
    return httpx.AsyncClient(base_url=api_base_url, timeout=timeout)


async def execute_request(
    client: httpx.AsyncClient,
    semaphore: asyncio.Semaphore,
    row: pd.Series,
    model_target: ModelTarget,
    request_index: int,
    total_requests: int,
    use_context: bool,
) -> dict[str, Any]:
    payload = {
        "message": BENCHMARK_PROMPT,
        "image_data_url": image_path_to_data_url(row["image_path"]),
        "provider": model_target.provider,
        "model": model_target.model,
        "use_context": use_context,
    }

    started_at = time.perf_counter()
    async with semaphore:
        try:
            response = await client.post("/diagnose", json=payload)
            elapsed = time.perf_counter() - started_at
            raw_body = response.text

            try:
                response_payload = response.json()
            except json.JSONDecodeError:
                response_payload = {"raw_response": raw_body}

            prediction_text = (
                build_prediction_text(response_payload, raw_body)
                if isinstance(response_payload, dict)
                else raw_body
            )
            semantic_similarity = (
                cosine_similarity(prediction_text, row["expected_label"])
                if response.is_success
                else None
            )

            if request_index == 1 or request_index % 25 == 0 or not response.is_success:
                logger.info(
                    "Modelo={} progresso={}/{} status={} latencia_interna={} similaridade={}",
                    model_target.label,
                    request_index,
                    total_requests,
                    response.status_code,
                    response.headers.get("X-Process-Time"),
                    semantic_similarity,
                )

            return {
                "executed_at": datetime.utcnow().isoformat(),
                "provider": model_target.provider,
                "model": response.headers.get("X-AI-Model", model_target.model),
                "model_label": model_target.label,
                "request_index": request_index,
                "image_path": row["image_path"],
                "expected_label": row["expected_label"],
                "use_context": use_context,
                "http_status": response.status_code,
                "success": response.is_success,
                "process_time_s": safe_float(response.headers.get("X-Process-Time")),
                "client_elapsed_s": elapsed,
                "input_tokens": safe_int(response.headers.get("X-Input-Tokens")),
                "output_tokens": safe_int(response.headers.get("X-Output-Tokens")),
                "total_tokens": safe_int(response.headers.get("X-Total-Tokens")),
                "semantic_similarity": semantic_similarity,
                "response_payload": json.dumps(response_payload, ensure_ascii=False),
                "response_text": raw_body,
                "error_detail": "" if response.is_success else raw_body,
            }
        except Exception as exc:
            elapsed = time.perf_counter() - started_at
            logger.exception(
                "Falha na execucao do benchmark para provider={} indice={} imagem={}",
                model_target.provider,
                request_index,
                row["image_path"],
            )
            return {
                "executed_at": datetime.utcnow().isoformat(),
                "provider": model_target.provider,
                "model": model_target.model,
                "model_label": model_target.label,
                "request_index": request_index,
                "image_path": row["image_path"],
                "expected_label": row["expected_label"],
                "use_context": use_context,
                "http_status": 0,
                "success": False,
                "process_time_s": None,
                "client_elapsed_s": elapsed,
                "input_tokens": 0,
                "output_tokens": 0,
                "total_tokens": 0,
                "semantic_similarity": None,
                "response_payload": "{}",
                "response_text": "",
                "error_detail": str(exc),
            }


def persist_results(results: list[dict[str, Any]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(results).to_csv(output_path, index=False)


async def run() -> Path:
    args = parse_args()
    settings = get_settings()
    targets = build_targets(args.providers)
    dataset_df = build_evaluation_dataframe(sample_size=args.sample_size)
    use_context = not args.disable_context
    output_path = args.output_dir / f"benchmark_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"

    logger.info(
        "Iniciando benchmark com {} amostras, {} providers, concorrencia={}, contexto={}",
        len(dataset_df),
        len(targets),
        args.concurrency,
        use_context,
    )

    semaphore = asyncio.Semaphore(args.concurrency)
    all_results: list[dict[str, Any]] = []

    async with await create_client(
        api_base_url=args.api_base_url,
        use_asgi_transport=not args.no_asgi_transport and settings.benchmark_use_asgi_transport,
        timeout=args.timeout,
    ) as client:
        for target in targets:
            logger.info("Executando benchmark para {} ({})", target.label, target.provider)
            tasks = [
                execute_request(
                    client=client,
                    semaphore=semaphore,
                    row=row,
                    model_target=target,
                    request_index=index + 1,
                    total_requests=len(dataset_df),
                    use_context=use_context,
                )
                for index, (_, row) in enumerate(dataset_df.iterrows())
            ]
            model_results = await asyncio.gather(*tasks)
            all_results.extend(model_results)
            persist_results(all_results, output_path)

    logger.info("Benchmark concluido. Resultados detalhados salvos em {}", output_path)

    if not args.skip_analysis:
        from scripts.benchmark.analyze import generate_benchmark_report

        generate_benchmark_report(output_path, args.output_dir)

    return output_path


def main() -> None:
    asyncio.run(run())


if __name__ == "__main__":
    main()
