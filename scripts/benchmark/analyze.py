from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
import pandas as pd
import seaborn as sns

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Gera os graficos e sumarios do benchmark do IAgro.")
    parser.add_argument("results_path", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent / "results")
    return parser.parse_args()


def load_results(results_path: Path) -> pd.DataFrame:
    df = pd.read_csv(results_path)
    if df.empty:
        raise ValueError(f"O arquivo {results_path} nao contem resultados.")

    numeric_columns = [
        "process_time_s",
        "client_elapsed_s",
        "input_tokens",
        "output_tokens",
        "total_tokens",
        "semantic_similarity",
    ]
    for column in numeric_columns:
        if column in df.columns:
            df[column] = pd.to_numeric(df[column], errors="coerce")

    if "success" in df.columns:
        df["success"] = df["success"].astype(str).str.lower().isin({"true", "1", "yes"})

    return df


def build_summary(df: pd.DataFrame) -> pd.DataFrame:
    group_columns = ["provider", "model", "model_label"]
    request_counts = df.groupby(group_columns, dropna=False).size().reset_index(name="total_requests")
    successful_df = df[df["success"]].copy()
    success_counts = successful_df.groupby(group_columns, dropna=False).size().reset_index(name="successful_requests")

    metric_summary = (
        successful_df.groupby(group_columns, dropna=False)
        .agg(
            mean_semantic_similarity=("semantic_similarity", "mean"),
            median_semantic_similarity=("semantic_similarity", "median"),
            mean_process_time_s=("process_time_s", "mean"),
            p95_process_time_s=("process_time_s", lambda values: values.quantile(0.95)),
            p99_process_time_s=("process_time_s", lambda values: values.quantile(0.99)),
            mean_total_tokens=("total_tokens", "mean"),
            total_tokens=("total_tokens", "sum"),
            total_process_time_s=("process_time_s", "sum"),
        )
        .reset_index()
    )

    summary_df = request_counts.merge(success_counts, how="left", on=group_columns).merge(
        metric_summary,
        how="left",
        on=group_columns,
    )
    summary_df["successful_requests"] = summary_df["successful_requests"].fillna(0).astype(int)
    summary_df["failed_requests"] = summary_df["total_requests"] - summary_df["successful_requests"]
    summary_df["success_rate"] = summary_df["successful_requests"] / summary_df["total_requests"]
    summary_df["tokens_per_second"] = summary_df["total_tokens"] / summary_df["total_process_time_s"]
    summary_df["tokens_per_second"] = summary_df["tokens_per_second"].fillna(0.0)

    ordered_columns = [
        "provider",
        "model",
        "model_label",
        "total_requests",
        "successful_requests",
        "failed_requests",
        "success_rate",
        "mean_semantic_similarity",
        "median_semantic_similarity",
        "mean_process_time_s",
        "p95_process_time_s",
        "p99_process_time_s",
        "mean_total_tokens",
        "total_tokens",
        "tokens_per_second",
    ]
    return summary_df[ordered_columns].sort_values("model_label").reset_index(drop=True)


def save_accuracy_plot(summary_df: pd.DataFrame, output_dir: Path) -> Path:
    output_path = output_dir / "accuracy_comparison.png"
    plt.figure(figsize=(10, 6))
    sns.barplot(data=summary_df, x="model_label", y="mean_semantic_similarity", palette="crest")
    plt.title("Comparativo de Acuracia Semantica")
    plt.xlabel("Modelo")
    plt.ylabel("Similaridade de Cosseno Media")
    plt.xticks(rotation=15)
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()
    return output_path


def save_latency_boxplot(df: pd.DataFrame, output_dir: Path) -> Path:
    output_path = output_dir / "latency_boxplot.png"
    successful_df = df[df["success"]]
    plt.figure(figsize=(10, 6))
    if successful_df.empty:
        plt.text(0.5, 0.5, "Sem requisicoes bem-sucedidas para gerar o boxplot.", ha="center", va="center")
        plt.axis("off")
    else:
        sns.boxplot(data=successful_df, x="model_label", y="process_time_s", palette="muted")
        plt.xlabel("Modelo")
        plt.ylabel("X-Process-Time (s)")
        plt.xticks(rotation=15)
    plt.title("Distribuicao de Latencia Interna por Modelo")
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()
    return output_path


def save_latency_violin(df: pd.DataFrame, output_dir: Path) -> Path:
    output_path = output_dir / "latency_violin.png"
    successful_df = df[df["success"]]
    plt.figure(figsize=(10, 6))
    if successful_df.empty:
        plt.text(0.5, 0.5, "Sem requisicoes bem-sucedidas para gerar o violin plot.", ha="center", va="center")
        plt.axis("off")
    else:
        sns.violinplot(data=successful_df, x="model_label", y="process_time_s", palette="deep", cut=0)
        plt.xlabel("Modelo")
        plt.ylabel("X-Process-Time (s)")
        plt.xticks(rotation=15)
    plt.title("Distribuicao de Latencia Interna (Violin Plot)")
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()
    return output_path


def save_tps_plot(summary_df: pd.DataFrame, output_dir: Path) -> Path:
    output_path = output_dir / "tokens_per_second.png"
    plt.figure(figsize=(10, 6))
    sns.barplot(data=summary_df, x="model_label", y="tokens_per_second", palette="flare")
    plt.title("Tokens por Segundo por Modelo")
    plt.xlabel("Modelo")
    plt.ylabel("TPS")
    plt.xticks(rotation=15)
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()
    return output_path


def generate_benchmark_report(results_path: Path, output_dir: Path | None = None) -> tuple[Path, list[Path]]:
    output_dir = output_dir or results_path.parent
    output_dir.mkdir(parents=True, exist_ok=True)

    sns.set_theme(style="whitegrid")
    df = load_results(results_path)
    summary_df = build_summary(df)

    summary_path = output_dir / "benchmark_summary.csv"
    summary_df.to_csv(summary_path, index=False)

    chart_paths = [
        save_accuracy_plot(summary_df, output_dir),
        save_latency_boxplot(df, output_dir),
        save_latency_violin(df, output_dir),
        save_tps_plot(summary_df, output_dir),
    ]
    return summary_path, chart_paths


def main() -> None:
    args = parse_args()
    generate_benchmark_report(args.results_path, args.output_dir)


if __name__ == "__main__":
    main()
