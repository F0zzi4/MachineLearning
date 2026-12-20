"""Data loading and minimal, leak-free text preparation helpers."""

from __future__ import annotations

import html
import re
from pathlib import Path

import pandas as pd

from src.config import CLASS_NAMES, TEST_CSV, TRAIN_CSV

_MULTI_SPACE_RE = re.compile(r"\s+")


def clean_text(series: pd.Series) -> pd.Series:
    """Apply deterministic, stateless text cleanup.

    AG News contains literal backslash escapes (e.g. '\\') and occasional HTML
    entities (e.g. '&lt;', '&gt;', '&#39;', '&amp;'). Cleaning is purely
    row-independent so it cannot introduce train/test leakage.
    """
    return (
        series.fillna("")
        .astype(str)
        .map(html.unescape)
        .str.replace(r"\\", " ", regex=True)
        .str.replace(_MULTI_SPACE_RE, " ", regex=True)
        .str.strip()
    )


def load_ag_news_split(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Missing dataset file: {path}. Run `python -m src.download_data` first."
        )
    df = pd.read_csv(path, header=None, names=["class_index", "title", "description"])
    df["class_index"] = df["class_index"].astype(int)
    df["label_name"] = df["class_index"].map(CLASS_NAMES)
    df["title_raw"] = df["title"].fillna("").astype(str)
    df["description_raw"] = df["description"].fillna("").astype(str)
    df["title"] = clean_text(df["title_raw"])
    df["description"] = clean_text(df["description_raw"])
    df["full_text"] = (df["title"] + " " + df["description"]).str.strip()
    return df


def load_dataset() -> tuple[pd.DataFrame, pd.DataFrame]:
    train_df = load_ag_news_split(TRAIN_CSV)
    test_df = load_ag_news_split(TEST_CSV)
    return train_df, test_df
