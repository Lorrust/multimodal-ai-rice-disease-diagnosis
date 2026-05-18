from pathlib import Path

import pandas as pd

BASE_PATH = Path(__file__).parent.parent.parent / "data" / "kaggle" / "Rice_Leaf_AUG"

IMAGE_PATTERNS = ("*.jpg", "*.jpeg", "*.png", "*.JPG", "*.JPEG", "*.PNG")


def _sample_balanced(df: pd.DataFrame, sample_size: int, random_state: int) -> pd.DataFrame:
    if df.empty or len(df) <= sample_size:
        return df

    grouped = list(df.groupby("expected_label", sort=True))
    class_count = len(grouped)
    base_quota = sample_size // class_count
    remainder = sample_size % class_count

    sampled_frames: list[pd.DataFrame] = []
    consumed_indexes: set[int] = set()

    for class_index, (_, group) in enumerate(grouped):
        target_size = min(len(group), base_quota + (1 if class_index < remainder else 0))
        sampled_group = group.sample(n=target_size, random_state=random_state)
        sampled_frames.append(sampled_group)
        consumed_indexes.update(sampled_group.index.tolist())

    sampled_df = pd.concat(sampled_frames).reset_index(drop=True)
    missing_rows = sample_size - len(sampled_df)
    if missing_rows <= 0:
        return sampled_df.sample(frac=1, random_state=random_state).reset_index(drop=True)

    remaining_pool = df.loc[~df.index.isin(consumed_indexes)]
    if remaining_pool.empty:
        return sampled_df.sample(frac=1, random_state=random_state).reset_index(drop=True)

    complement = remaining_pool.sample(n=min(missing_rows, len(remaining_pool)), random_state=random_state)
    return (
        pd.concat([sampled_df, complement])
        .sample(frac=1, random_state=random_state)
        .reset_index(drop=True)
    )


def build_evaluation_dataframe(
    base_path: Path = BASE_PATH,
    sample_size: int = 500,
    random_state: int = 42,
) -> pd.DataFrame:
    dataset_rows: list[dict[str, str]] = []

    for category_folder in sorted(base_path.iterdir()):
        if not category_folder.is_dir():
            continue

        label = category_folder.name
        for pattern in IMAGE_PATTERNS:
            for image_file in sorted(category_folder.glob(pattern)):
                dataset_rows.append(
                    {
                        "image_path": str(image_file.resolve()),
                        "expected_label": label,
                    }
                )

    df = pd.DataFrame(dataset_rows)
    if df.empty:
        raise FileNotFoundError(f"Nenhuma imagem encontrada em {base_path}.")

    return _sample_balanced(df, sample_size=sample_size, random_state=random_state)
