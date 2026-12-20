"""Run reproducible AG News classification experiments (title vs full_text)."""

from __future__ import annotations

import json
import platform
import sys
import time
from datetime import datetime, timezone

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from src.config import (
    CLASS_NAMES,
    CV_SPLITS,
    FIGURES_DIR,
    LABEL_NAMES,
    LABEL_ORDER,
    PARAM_GRIDS,
    RANDOM_SEED,
    RESULTS_DIR,
    TFIDF_PARAMS,
)
from src.data_utils import load_dataset


def build_models() -> dict[str, object]:
    return {
        "MultinomialNB": MultinomialNB(),
        "LogisticRegression": LogisticRegression(
            solver="lbfgs",
            max_iter=1000,
            random_state=RANDOM_SEED,
        ),
        "LinearSVC": LinearSVC(
            max_iter=2000,
            random_state=RANDOM_SEED,
        ),
    }


def save_environment_info() -> None:
    info = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": sys.version,
        "platform": platform.platform(),
        "packages": {
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit-learn": sklearn.__version__,
            "matplotlib": matplotlib.__version__,
            "seaborn": sns.__version__,
        },
        "random_seed": RANDOM_SEED,
        "cv_splits": CV_SPLITS,
        "selection_metric": "f1_macro",
        "tfidf_params": {
            k: (list(v) if isinstance(v, tuple) else v) for k, v in TFIDF_PARAMS.items()
        },
        "param_grids": PARAM_GRIDS,
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "environment_info.json").write_text(
        json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8"
    )


def plot_confusion_matrices(
    cms: dict[str, np.ndarray], condition_label: str, filename: str
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))
    for ax, (model_name, cm) in zip(axes, cms.items()):
        cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True) * 100.0
        annot = np.empty_like(cm, dtype=object)
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                annot[i, j] = f"{cm[i, j]}\n({cm_norm[i, j]:.1f}%)"

        sns.heatmap(
            cm_norm,
            annot=annot,
            fmt="",
            cmap="Blues",
            vmin=0,
            vmax=100,
            cbar=False,
            xticklabels=LABEL_NAMES,
            yticklabels=LABEL_NAMES,
            linewidths=0.5,
            linecolor="white",
            ax=ax,
        )
        ax.set_title(model_name, fontsize=11, fontweight="bold")
        ax.set_xlabel("Classe predetta")
        ax.set_ylabel("Classe reale" if ax is axes[0] else "")
        ax.tick_params(axis="x", rotation=20)
        ax.tick_params(axis="y", rotation=0)

    fig.suptitle(
        f"Matrici di confusione — {condition_label} (Test set, n = 7.600)",
        fontsize=13,
        fontweight="bold",
        y=1.03,
    )
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / filename, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_metrics_comparison(metrics_df: pd.DataFrame) -> None:
    model_order = ["MultinomialNB", "LogisticRegression", "LinearSVC"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
    x = np.arange(len(model_order))
    width = 0.35

    for ax, metric_col, title in zip(
        axes,
        ["test_accuracy", "test_f1_macro"],
        ["Accuracy (Test set)", "F1 Macro (Test set)"],
    ):
        title_vals = [
            metrics_df.loc[
                (metrics_df["condition"] == "title") & (metrics_df["model"] == m),
                metric_col,
            ].values[0]
            for m in model_order
        ]
        full_vals = [
            metrics_df.loc[
                (metrics_df["condition"] == "full_text") & (metrics_df["model"] == m),
                metric_col,
            ].values[0]
            for m in model_order
        ]

        b1 = ax.bar(x - width / 2, title_vals, width, label="Solo titolo", color="#4C78A8", edgecolor="#333333", linewidth=0.5)
        b2 = ax.bar(x + width / 2, full_vals, width, label="Testo completo", color="#54A24B", edgecolor="#333333", linewidth=0.5)

        for bars in (b1, b2):
            for bar in bars:
                h = bar.get_height()
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    h + 0.004,
                    f"{h:.4f}",
                    ha="center",
                    va="bottom",
                    fontsize=8.5,
                )

        ax.set_xticks(x)
        ax.set_xticklabels(model_order)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_ylim(0.75, 0.96)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.legend(loc="lower right")

    axes[0].set_ylabel("Punteggio")
    fig.suptitle(
        "Confronto delle prestazioni: solo titolo vs testo completo",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "metrics_comparison.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_per_class_f1(per_class_df: pd.DataFrame) -> None:
    model_order = ["MultinomialNB", "LogisticRegression", "LinearSVC"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.7), sharey=True)
    x = np.arange(len(LABEL_NAMES))
    width = 0.25
    colors = ["#4C78A8", "#F58518", "#54A24B"]

    for ax, cond, cond_label in zip(
        axes,
        ["title", "full_text"],
        ["Solo titolo", "Testo completo (titolo + descrizione)"],
    ):
        for idx, (model, color) in enumerate(zip(model_order, colors)):
            sub = per_class_df[
                (per_class_df["condition"] == cond) & (per_class_df["model"] == model)
            ].set_index("label_name").reindex(LABEL_NAMES)
            offset = (idx - 1) * width
            bars = ax.bar(
                x + offset,
                sub["f1"].values,
                width,
                label=model,
                color=color,
                edgecolor="#333333",
                linewidth=0.5,
            )
            for bar in bars:
                h = bar.get_height()
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    h + 0.004,
                    f"{h:.3f}",
                    ha="center",
                    va="bottom",
                    fontsize=7,
                    rotation=90,
                )

        ax.set_xticks(x)
        ax.set_xticklabels(LABEL_NAMES)
        ax.set_title(cond_label, fontsize=11, fontweight="bold")
        ax.set_ylim(0.70, 1.01)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.legend(loc="lower right", fontsize=8.5)

    axes[0].set_ylabel("F1-score per classe")
    fig.suptitle(
        "F1-score per classe nelle due condizioni (Test set)",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "per_class_f1_comparison.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_delta_f1(per_class_df: pd.DataFrame, metrics_df: pd.DataFrame) -> None:
    model_order = ["MultinomialNB", "LogisticRegression", "LinearSVC"]
    categories = LABEL_NAMES + ["F1 Macro"]
    x = np.arange(len(categories))
    width = 0.25
    colors = ["#4C78A8", "#F58518", "#54A24B"]

    fig, ax = plt.subplots(figsize=(10.5, 4.6))
    for idx, (model, color) in enumerate(zip(model_order, colors)):
        deltas = []
        for label in LABEL_NAMES:
            f_title = per_class_df.loc[
                (per_class_df["condition"] == "title")
                & (per_class_df["model"] == model)
                & (per_class_df["label_name"] == label),
                "f1",
            ].values[0]
            f_full = per_class_df.loc[
                (per_class_df["condition"] == "full_text")
                & (per_class_df["model"] == model)
                & (per_class_df["label_name"] == label),
                "f1",
            ].values[0]
            deltas.append((f_full - f_title) * 100.0)

        m_title = metrics_df.loc[
            (metrics_df["condition"] == "title") & (metrics_df["model"] == model),
            "test_f1_macro",
        ].values[0]
        m_full = metrics_df.loc[
            (metrics_df["condition"] == "full_text") & (metrics_df["model"] == model),
            "test_f1_macro",
        ].values[0]
        deltas.append((m_full - m_title) * 100.0)

        bars = ax.bar(
            x + (idx - 1) * width,
            deltas,
            width,
            label=model,
            color=color,
            edgecolor="#333333",
            linewidth=0.5,
        )
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                h + 0.15,
                f"+{h:.2f}",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )

    ax.axhline(0, color="#333333", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(categories)
    ax.set_ylabel("Guadagno Δ F1 (punti percentuali)")
    ax.set_title(
        "Variazione di F1 passando da solo titolo a testo completo",
        fontsize=12,
        fontweight="bold",
    )
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend()
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "delta_f1_title_to_full.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def analyze_errors(
    test_df: pd.DataFrame,
    predictions: dict[tuple[str, str], np.ndarray],
    best_model_full: str,
) -> None:
    y_true = test_df["class_index"].to_numpy()
    rows_confusions = []

    for (cond, model), y_pred in predictions.items():
        cm = confusion_matrix(y_true, y_pred, labels=LABEL_ORDER)
        for i, true_lbl in enumerate(LABEL_ORDER):
            for j, pred_lbl in enumerate(LABEL_ORDER):
                if i != j and cm[i, j] > 0:
                    rows_confusions.append(
                        {
                            "condition": cond,
                            "model": model,
                            "true_class": CLASS_NAMES[true_lbl],
                            "pred_class": CLASS_NAMES[pred_lbl],
                            "count": int(cm[i, j]),
                        }
                    )

    conf_df = pd.DataFrame(rows_confusions).sort_values(
        ["condition", "model", "count"], ascending=[True, True, False]
    )
    conf_df.to_csv(RESULTS_DIR / "top_confusions.csv", index=False)

    # Qualitative comparison for the best overall model (title vs full_text)
    pred_title = predictions[("title", best_model_full)]
    pred_full = predictions[("full_text", best_model_full)]

    comp = pd.DataFrame(
        {
            "row_index": test_df.index,
            "true_class": test_df["label_name"],
            "pred_title": [CLASS_NAMES[p] for p in pred_title],
            "pred_full_text": [CLASS_NAMES[p] for p in pred_full],
            "title_correct": pred_title == y_true,
            "full_correct": pred_full == y_true,
            "title": test_df["title"],
            "description": test_df["description"],
        }
    )

    fixed = comp[(~comp["title_correct"]) & (comp["full_correct"])].head(10).copy()
    fixed["case_type"] = "fixed_by_full_text"

    regressed = comp[(comp["title_correct"]) & (~comp["full_correct"])].head(10).copy()
    regressed["case_type"] = "regressed_by_full_text"

    both_wrong = comp[(~comp["title_correct"]) & (~comp["full_correct"])].head(10).copy()
    both_wrong["case_type"] = "both_wrong"

    sample_df = pd.concat([fixed, regressed, both_wrong], ignore_index=True)
    sample_df.to_csv(RESULTS_DIR / "error_analysis_samples.csv", index=False)

    # Summary counts of transitions between title and full_text
    transitions = {
        "best_model_for_error_analysis": best_model_full,
        "both_correct": int((comp["title_correct"] & comp["full_correct"]).sum()),
        "fixed_by_full_text": int((~comp["title_correct"] & comp["full_correct"]).sum()),
        "regressed_by_full_text": int((comp["title_correct"] & ~comp["full_correct"]).sum()),
        "both_wrong": int((~comp["title_correct"] & ~comp["full_correct"]).sum()),
        "total_test": int(len(comp)),
    }
    (RESULTS_DIR / "error_transitions.json").write_text(
        json.dumps(transitions, indent=2, ensure_ascii=False), encoding="utf-8"
    )


def main() -> int:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading AG News dataset...")
    train_df, test_df = load_dataset()
    y_train = train_df["class_index"].to_numpy()
    y_test = test_df["class_index"].to_numpy()

    save_environment_info()

    cv = StratifiedKFold(n_splits=CV_SPLITS, shuffle=True, random_state=RANDOM_SEED)
    conditions = [
        ("title", "Solo titolo"),
        ("full_text", "Testo completo (titolo + descrizione)"),
    ]

    metrics_rows = []
    per_class_rows = []
    cv_rows = []
    predictions: dict[tuple[str, str], np.ndarray] = {}
    confusion_matrices: dict[str, dict[str, np.ndarray]] = {}

    for cond_col, cond_label in conditions:
        print(f"\n=== Condition: {cond_label} ({cond_col}) ===")
        X_train = train_df[cond_col].to_numpy()
        X_test = test_df[cond_col].to_numpy()
        confusion_matrices[cond_col] = {}

        for model_name, estimator in build_models().items():
            pipe = Pipeline(
                [
                    ("tfidf", TfidfVectorizer(**TFIDF_PARAMS)),
                    ("clf", estimator),
                ]
            )
            param_grid = PARAM_GRIDS[model_name]

            t0 = time.perf_counter()
            search = GridSearchCV(
                estimator=pipe,
                param_grid=param_grid,
                scoring="f1_macro",
                cv=cv,
                n_jobs=-1,
                refit=True,
                return_train_score=False,
            )
            search.fit(X_train, y_train)
            elapsed = time.perf_counter() - t0

            # Log full CV grid results
            cv_res = search.cv_results_
            for i in range(len(cv_res["params"])):
                cv_rows.append(
                    {
                        "condition": cond_col,
                        "model": model_name,
                        "params": json.dumps(cv_res["params"][i]),
                        "mean_cv_f1_macro": round(float(cv_res["mean_test_score"][i]), 6),
                        "std_cv_f1_macro": round(float(cv_res["std_test_score"][i]), 6),
                        "rank": int(cv_res["rank_test_score"][i]),
                    }
                )

            best_pipe = search.best_estimator_
            vocab_size = len(best_pipe.named_steps["tfidf"].vocabulary_)

            y_pred = best_pipe.predict(X_test)
            predictions[(cond_col, model_name)] = y_pred

            cm = confusion_matrix(y_test, y_pred, labels=LABEL_ORDER)
            confusion_matrices[cond_col][model_name] = cm

            acc = float(accuracy_score(y_test, y_pred))
            prec_m = float(precision_score(y_test, y_pred, average="macro"))
            rec_m = float(recall_score(y_test, y_pred, average="macro"))
            f1_m = float(f1_score(y_test, y_pred, average="macro"))

            metrics_rows.append(
                {
                    "condition": cond_col,
                    "model": model_name,
                    "best_params": json.dumps(search.best_params_),
                    "vocab_size": int(vocab_size),
                    "cv_f1_macro_mean": round(float(search.best_score_), 6),
                    "test_accuracy": round(acc, 6),
                    "test_precision_macro": round(prec_m, 6),
                    "test_recall_macro": round(rec_m, 6),
                    "test_f1_macro": round(f1_m, 6),
                    "fit_tune_seconds": round(elapsed, 2),
                }
            )

            report = classification_report(
                y_test,
                y_pred,
                labels=LABEL_ORDER,
                target_names=LABEL_NAMES,
                output_dict=True,
                zero_division=0,
            )
            for label_name in LABEL_NAMES:
                r = report[label_name]
                per_class_rows.append(
                    {
                        "condition": cond_col,
                        "model": model_name,
                        "label_name": label_name,
                        "precision": round(float(r["precision"]), 6),
                        "recall": round(float(r["recall"]), 6),
                        "f1": round(float(r["f1-score"]), 6),
                        "support": int(r["support"]),
                    }
                )

            print(
                f"  {model_name:18s} | best={search.best_params_} | "
                f"vocab={vocab_size:,} | CV F1m={search.best_score_:.4f} | "
                f"Test Acc={acc:.4f} | F1m={f1_m:.4f} | {elapsed:.1f}s"
            )

    metrics_df = pd.DataFrame(metrics_rows)
    per_class_df = pd.DataFrame(per_class_rows)
    cv_df = pd.DataFrame(cv_rows)

    metrics_df.to_csv(RESULTS_DIR / "metrics_summary.csv", index=False)
    per_class_df.to_csv(RESULTS_DIR / "per_class_metrics.csv", index=False)
    cv_df.to_csv(RESULTS_DIR / "cv_results.csv", index=False)

    # Build direct comparison table: title vs full_text
    comp_rows = []
    for model_name in ["MultinomialNB", "LogisticRegression", "LinearSVC"]:
        t_row = metrics_df[(metrics_df["condition"] == "title") & (metrics_df["model"] == model_name)].iloc[0]
        f_row = metrics_df[(metrics_df["condition"] == "full_text") & (metrics_df["model"] == model_name)].iloc[0]
        comp_rows.append(
            {
                "model": model_name,
                "title_accuracy": t_row["test_accuracy"],
                "full_text_accuracy": f_row["test_accuracy"],
                "delta_accuracy": round(float(f_row["test_accuracy"] - t_row["test_accuracy"]), 6),
                "title_f1_macro": t_row["test_f1_macro"],
                "full_text_f1_macro": f_row["test_f1_macro"],
                "delta_f1_macro": round(float(f_row["test_f1_macro"] - t_row["test_f1_macro"]), 6),
                "title_best_params": t_row["best_params"],
                "full_text_best_params": f_row["best_params"],
            }
        )
    comp_df = pd.DataFrame(comp_rows)
    comp_df.to_csv(RESULTS_DIR / "comparison_title_vs_full.csv", index=False)

    # Best overall model on full_text (by CV F1 macro to avoid test peeking)
    best_full_row = (
        metrics_df[metrics_df["condition"] == "full_text"]
        .sort_values("cv_f1_macro_mean", ascending=False)
        .iloc[0]
    )
    best_model_full = str(best_full_row["model"])
    analyze_errors(test_df, predictions, best_model_full)

    # Plots
    plot_confusion_matrices(
        confusion_matrices["title"], "Solo titolo", "confusion_matrices_title.png"
    )
    plot_confusion_matrices(
        confusion_matrices["full_text"],
        "Testo completo (titolo + descrizione)",
        "confusion_matrices_full_text.png",
    )
    plot_metrics_comparison(metrics_df)
    plot_per_class_f1(per_class_df)
    plot_delta_f1(per_class_df, metrics_df)

    print("\n=== Comparison (title -> full_text) ===")
    print(comp_df[["model", "title_f1_macro", "full_text_f1_macro", "delta_f1_macro"]].to_string(index=False))
    print(f"\nAll results and figures saved to: {RESULTS_DIR}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
