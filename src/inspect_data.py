"""Inspect AG News dataset structure, class balance, duplicates, and text lengths."""

from __future__ import annotations

import json
import re
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.config import (
    CLASS_NAMES,
    FIGURES_DIR,
    LABEL_NAMES,
    LABEL_ORDER,
    RESULTS_DIR,
    TEST_CSV,
    TRAIN_CSV,
)
from src.data_utils import load_dataset


def _length_stats(series: pd.Series) -> dict[str, float]:
    word_counts = series.str.split().str.len()
    char_counts = series.str.len()
    return {
        "words_min": int(word_counts.min()),
        "words_median": float(word_counts.median()),
        "words_mean": round(float(word_counts.mean()), 2),
        "words_p95": float(word_counts.quantile(0.95)),
        "words_max": int(word_counts.max()),
        "chars_mean": round(float(char_counts.mean()), 2),
    }


def _count_html_entities(series: pd.Series) -> int:
    pattern = re.compile(r"&(?:#\d+|#x[0-9a-fA-F]+|[a-zA-Z]+);")
    return int(series.str.contains(pattern, regex=True).sum())


def plot_class_distribution(train_df: pd.DataFrame, test_df: pd.DataFrame) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    palette = sns.color_palette("Set2", n_colors=len(LABEL_ORDER))

    for ax, df, title in zip(
        axes,
        [train_df, test_df],
        [f"Train Set (n = {len(train_df):,})", f"Test Set (n = {len(test_df):,})"],
    ):
        counts = df["class_index"].value_counts().reindex(LABEL_ORDER, fill_value=0)
        bars = ax.bar(LABEL_NAMES, counts.values, color=palette, edgecolor="#333333", linewidth=0.6)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_ylabel("Numero di articoli")
        ax.set_ylim(0, counts.max() * 1.18)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        for bar, val in zip(bars, counts.values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                val + counts.max() * 0.025,
                f"{val:,}",
                ha="center",
                va="bottom",
                fontsize=9,
            )

    fig.suptitle("Distribuzione delle classi in AG News", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "class_distribution.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_text_length_distribution(train_df: pd.DataFrame) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    title_words = train_df["title"].str.split().str.len()
    full_words = train_df["full_text"].str.split().str.len()

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))

    axes[0].hist(title_words, bins=range(0, int(title_words.quantile(0.995)) + 2), color="#4C78A8", alpha=0.85)
    axes[0].axvline(title_words.median(), color="#E45756", linestyle="--", linewidth=1.5, label=f"Mediana: {title_words.median():.0f}")
    axes[0].set_title("Lunghezza del titolo (train)", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Numero di parole")
    axes[0].set_ylabel("Frequenza")
    axes[0].legend()
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)

    upper = int(full_words.quantile(0.995))
    axes[1].hist(full_words.clip(upper=upper), bins=45, color="#54A24B", alpha=0.85)
    axes[1].axvline(full_words.median(), color="#E45756", linestyle="--", linewidth=1.5, label=f"Mediana: {full_words.median():.0f}")
    axes[1].set_title("Lunghezza del testo completo (train, troncato al 99.5° pct)", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Numero di parole")
    axes[1].set_ylabel("Frequenza")
    axes[1].legend()
    axes[1].grid(axis="y", linestyle="--", alpha=0.4)

    fig.suptitle("Distribuzione della lunghezza dei testi (titolo vs testo completo)", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "text_length_distribution.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def inspect_dataset() -> dict:
    train_df, test_df = load_dataset()

    train_full_set = set(train_df["full_text"])
    test_full_set = set(test_df["full_text"])
    overlap_full = len(train_full_set & test_full_set)

    train_title_set = set(train_df["title"])
    test_title_set = set(test_df["title"])
    overlap_title = len(train_title_set & test_title_set)

    summary = {
        "files": {
            "train_csv": str(TRAIN_CSV),
            "train_bytes": TRAIN_CSV.stat().st_size,
            "test_csv": str(TEST_CSV),
            "test_bytes": TEST_CSV.stat().st_size,
        },
        "shape": {
            "train_rows": int(len(train_df)),
            "test_rows": int(len(test_df)),
            "columns": ["class_index", "title", "description"],
        },
        "classes": {
            str(k): {
                "name": CLASS_NAMES[k],
                "train_count": int((train_df["class_index"] == k).sum()),
                "test_count": int((test_df["class_index"] == k).sum()),
            }
            for k in LABEL_ORDER
        },
        "missing_or_empty": {
            "train_empty_title": int((train_df["title"] == "").sum()),
            "train_empty_description": int((train_df["description"] == "").sum()),
            "test_empty_title": int((test_df["title"] == "").sum()),
            "test_empty_description": int((test_df["description"] == "").sum()),
        },
        "duplicates": {
            "train_duplicate_full_text": int(train_df.duplicated(subset=["full_text"]).sum()),
            "train_duplicate_title": int(train_df.duplicated(subset=["title"]).sum()),
            "test_duplicate_full_text": int(test_df.duplicated(subset=["full_text"]).sum()),
            "test_duplicate_title": int(test_df.duplicated(subset=["title"]).sum()),
            "train_test_overlap_unique_full_text": int(overlap_full),
            "train_test_overlap_unique_title": int(overlap_title),
        },
        "formatting_artifacts_raw": {
            "train_html_entities_in_raw": _count_html_entities(
                train_df["title_raw"] + " " + train_df["description_raw"]
            ),
            "train_backslash_in_raw": int(
                (train_df["title_raw"] + " " + train_df["description_raw"]).str.contains(r"\\", regex=True).sum()
            ),
        },
        "lengths": {
            "train_title": _length_stats(train_df["title"]),
            "train_description": _length_stats(train_df["description"]),
            "train_full_text": _length_stats(train_df["full_text"]),
            "test_title": _length_stats(test_df["title"]),
            "test_full_text": _length_stats(test_df["full_text"]),
        },
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / "dataset_summary.json"
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    plot_class_distribution(train_df, test_df)
    plot_text_length_distribution(train_df)

    print("=== AG News Dataset Summary ===")
    print(f"Train rows: {summary['shape']['train_rows']:,} | Test rows: {summary['shape']['test_rows']:,}")
    for k in LABEL_ORDER:
        info = summary["classes"][str(k)]
        print(f"  Class {k} ({info['name']:8s}): train={info['train_count']:,}, test={info['test_count']:,}")
    print(f"Empty titles (train/test): {summary['missing_or_empty']['train_empty_title']} / {summary['missing_or_empty']['test_empty_title']}")
    print(f"Empty desc   (train/test): {summary['missing_or_empty']['train_empty_description']} / {summary['missing_or_empty']['test_empty_description']}")
    print(f"Duplicate full_text in train: {summary['duplicates']['train_duplicate_full_text']:,} | in test: {summary['duplicates']['test_duplicate_full_text']:,}")
    print(f"Train-test unique full_text overlap: {overlap_full:,} | unique title overlap: {overlap_title:,}")
    print(f"Raw HTML entities rows (train): {summary['formatting_artifacts_raw']['train_html_entities_in_raw']:,}")
    print(f"Raw backslash rows (train): {summary['formatting_artifacts_raw']['train_backslash_in_raw']:,}")
    print(f"Train title words: mean={summary['lengths']['train_title']['words_mean']}, median={summary['lengths']['train_title']['words_median']}, max={summary['lengths']['train_title']['words_max']}")
    print(f"Train full  words: mean={summary['lengths']['train_full_text']['words_mean']}, median={summary['lengths']['train_full_text']['words_median']}, max={summary['lengths']['train_full_text']['words_max']}")
    print(f"Saved: {out_path}")
    return summary


if __name__ == "__main__":
    sys.exit(0 if inspect_dataset() else 1)
