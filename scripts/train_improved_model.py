# -*- coding: utf-8 -*-
"""Train and evaluate improved multi-field job classification models.

Uses strict leakage-free splitting on ``merged_jobs_clean_v2.csv``:
- Training: ``split.isin(['train', 'val'])`` (61,722 rows)
- Testing:  ``split == 'test'`` (16,882 rows)

Builds a ``ColumnTransformer`` with separate TF-IDF blocks for job title
(word + character n-grams), skills+responsibilities, and description, plus
low-weight ``OneHotEncoder`` for structured metadata. Evaluates tuned
``LogisticRegression``, ``ComplementNB``, and ``MultinomialNB``, then exports
all evaluation CSVs, ``top_features.json``, and 3 PNG charts to both
``output_job_classification/`` and ``drive-download-20261114T132225Z-1-001/``.
"""
from __future__ import annotations

import json
import logging
import shutil
import time
import warnings
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    top_k_accuracy_score,
)
from sklearn.naive_bayes import ComplementNB, MultinomialNB
from sklearn.preprocessing import OneHotEncoder

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("train_improved_model")

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = REPO_ROOT / "merged_jobs_clean_v2.csv"
OUTPUT_DIRS = [
    REPO_ROOT / "output_job_classification",
    REPO_ROOT / "drive-download-20261114T132225Z-1-001",
]

META_COLS = ["source", "job_type", "experience_level", "education_req", "title_level"]
PREDICTION_EXPORT_COLS = [
    "job_id",
    "source",
    "job_title",
    "company_name",
    "location",
    "job_type",
    "experience_level",
    "education_req",
    "salary_min",
    "salary_max",
    "has_salary",
    "category_label",
    "category_scraped",
    "is_multi_role",
    "label_confidence",
    "predicted_category",
    "is_correct",
]


def load_and_prepare_data(data_path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load dataset and apply strict leakage-free train+val / test split."""
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset not found: {data_path}")

    df = pd.read_csv(data_path, low_memory=False)
    df = df.dropna(subset=["category_label", "split"]).copy()
    df["category_label"] = df["category_label"].astype(str).str.strip()
    df["split"] = df["split"].astype(str).str.strip()

    for col in ("title_clean", "skills_clean", "resp_clean", "desc_clean"):
        df[col] = df[col].fillna("").astype(str).str.strip()
    df["skills_resp_clean"] = (df["skills_clean"] + " " + df["resp_clean"]).str.strip()

    for col in META_COLS:
        df[col] = df[col].fillna("unknown").astype(str).str.strip()

    df["is_multi_role"] = df["is_multi_role"].fillna(0).astype(int)
    df["label_confidence"] = df["label_confidence"].fillna(1.0).astype(float)

    df_train = df[df["split"].isin(["train", "val"])].copy()
    df_test = df[df["split"] == "test"].copy()

    logger.info("Loaded %d train+val rows and %d test rows.", len(df_train), len(df_test))
    return df_train, df_test


def build_feature_transformer() -> ColumnTransformer:
    """Build weighted multi-field ColumnTransformer (word + char_wb + metadata)."""
    return ColumnTransformer(
        transformers=[
            (
                "title_word",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    sublinear_tf=True,
                    min_df=2,
                    max_df=0.95,
                    max_features=25000,
                ),
                "title_clean",
            ),
            (
                "title_char",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(3, 5),
                    sublinear_tf=True,
                    min_df=3,
                    max_df=0.95,
                    max_features=25000,
                ),
                "title_clean",
            ),
            (
                "skills_resp",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    sublinear_tf=True,
                    min_df=3,
                    max_df=0.85,
                    max_features=35000,
                ),
                "skills_resp_clean",
            ),
            (
                "desc",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    sublinear_tf=True,
                    min_df=5,
                    max_df=0.80,
                    max_features=45000,
                ),
                "desc_clean",
            ),
            (
                "meta",
                OneHotEncoder(handle_unknown="ignore"),
                META_COLS,
            ),
        ],
        transformer_weights={
            "title_word": 1.8,
            "title_char": 1.2,
            "skills_resp": 1.1,
            "desc": 0.55,
            "meta": 0.25,
        },
        n_jobs=1,
    )


def compute_soft_class_weights(y: np.ndarray, power: float = 0.10) -> dict[str, float]:
    """Compute gentle power-law class weights to aid minority classes without hurting Top-1."""
    classes, counts = np.unique(y, return_counts=True)
    mean_count = float(counts.mean())
    return {str(cls): float((mean_count / cnt) ** power) for cls, cnt in zip(classes, counts)}


def evaluate_model(
    name: str,
    model: Any,
    X_train: Any,
    y_train: np.ndarray,
    X_test: Any,
    y_test: np.ndarray,
) -> dict[str, Any]:
    """Fit a classifier, check convergence, and compute evaluation metrics."""
    t_fit_start = time.perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        model.fit(X_train, y_train)
    train_time = time.perf_counter() - t_fit_start

    conv_warnings = [w for w in caught if issubclass(w.category, ConvergenceWarning)]
    n_iter = int(np.max(model.n_iter_)) if hasattr(model, "n_iter_") else None

    t_inf_start = time.perf_counter()
    probs = model.predict_proba(X_test)
    inf_time = time.perf_counter() - t_inf_start

    preds = model.classes_[np.argmax(probs, axis=1)]
    top1 = float(accuracy_score(y_test, preds))
    top2 = float(top_k_accuracy_score(y_test, probs, k=2, labels=model.classes_))
    w_prec = float(precision_score(y_test, preds, average="weighted", zero_division=0))
    w_rec = float(recall_score(y_test, preds, average="weighted", zero_division=0))
    w_f1 = float(f1_score(y_test, preds, average="weighted", zero_division=0))

    logger.info(
        "%s | Top1=%.4f | Top2=%.4f | wF1=%.4f | train=%.2fs | inf=%.2fs | n_iter=%s | conv_warnings=%d",
        name,
        top1,
        top2,
        w_f1,
        train_time,
        inf_time,
        n_iter,
        len(conv_warnings),
    )

    return {
        "name": name,
        "model": model,
        "preds": preds,
        "probs": probs,
        "top1": top1,
        "top2": top2,
        "w_prec": w_prec,
        "w_rec": w_rec,
        "w_f1": w_f1,
        "train_time": train_time,
        "inf_time": inf_time,
        "n_iter": n_iter,
        "conv_warnings": len(conv_warnings),
    }


def extract_top_features(
    ct: ColumnTransformer,
    lr_model: LogisticRegression,
    top_n: int = 5,
) -> dict[str, list[str]]:
    """Extract top positive features per class from fitted LogisticRegression."""
    feature_names = ct.get_feature_names_out()
    top_features: dict[str, list[str]] = {}

    for idx, cls_name in enumerate(lr_model.classes_):
        coefs = lr_model.coef_[idx]
        top_indices = np.argsort(coefs)[::-1][: top_n * 3]
        picked: list[str] = []
        seen: set[str] = set()
        for feat_idx in top_indices:
            raw_name = str(feature_names[feat_idx])
            if raw_name.startswith("title_char__"):
                clean_name = f"char:{raw_name.split('__', 1)[1]}"
            elif "__" in raw_name:
                clean_name = raw_name.split("__", 1)[1]
            else:
                clean_name = raw_name
            if clean_name not in seen:
                seen.add(clean_name)
                picked.append(clean_name)
            if len(picked) >= top_n:
                break
        top_features[str(cls_name)] = picked

    return top_features


def save_charts(
    out_dir: Path,
    df_metrics: pd.DataFrame,
    y_test: np.ndarray,
    best_preds: np.ndarray,
    classes: list[str],
) -> None:
    """Generate and save the 3 standard evaluation PNG charts."""
    sns.set_theme(style="whitegrid")

    # 1. Model comparison chart
    fig, ax = plt.subplots(figsize=(10, 5.5))
    plot_df = df_metrics.melt(
        id_vars="Model",
        value_vars=["Top-1 Accuracy", "Top-2 Accuracy", "Weighted F1-Score"],
        var_name="Metric",
        value_name="Score",
    )
    sns.barplot(data=plot_df, x="Model", y="Score", hue="Metric", ax=ax, palette="viridis")
    ax.axhline(0.7916, color="#DC2626", linestyle="--", linewidth=1.2, label="Previous Baseline Top-1 (79.16%)")
    ax.set_ylim(0.65, 1.0)
    ax.set_title("Model Performance Comparison (Test Split, n=16,882)", fontsize=13, fontweight="bold")
    ax.set_xlabel("")
    ax.set_ylabel("Score")
    ax.tick_params(axis="x", rotation=12)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", fontsize=8, padding=2)
    ax.legend(loc="lower right", frameon=True)
    fig.tight_layout()
    fig.savefig(out_dir / "model_comparison_chart.png", dpi=150)
    plt.close(fig)

    # 2. Confusion matrix heatmap
    cm = confusion_matrix(y_test, best_preds, labels=classes)
    cm_norm = cm.astype(float) / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(
        cm_norm,
        annot=cm,
        fmt="d",
        cmap="Blues",
        xticklabels=classes,
        yticklabels=classes,
        ax=ax,
        cbar_kws={"label": "Row-Normalized Recall"},
    )
    ax.set_title("Confusion Matrix Heatmap (Best Model)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Predicted Category")
    ax.set_ylabel("Actual Category")
    ax.tick_params(axis="x", rotation=35)
    ax.tick_params(axis="y", rotation=0)
    fig.tight_layout()
    fig.savefig(out_dir / "confusion_matrix_heatmap.png", dpi=150)
    plt.close(fig)

    # 3. Actual vs predicted distribution
    actual_counts = pd.Series(y_test).value_counts().reindex(classes, fill_value=0)
    pred_counts = pd.Series(best_preds).value_counts().reindex(classes, fill_value=0)
    dist_df = pd.DataFrame(
        {
            "Kategori": classes,
            "Actual": actual_counts.values,
            "Predicted": pred_counts.values,
        }
    ).melt(id_vars="Kategori", var_name="Type", value_name="Count")

    fig, ax = plt.subplots(figsize=(12, 6))
    sns.barplot(data=dist_df, y="Kategori", x="Count", hue="Type", ax=ax, palette=["#2563EB", "#EA580C"])
    ax.set_title("Actual vs Predicted Category Distribution (Test Split)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Number of Job Postings")
    ax.set_ylabel("")
    ax.legend(title="", frameon=True)
    fig.tight_layout()
    fig.savefig(out_dir / "actual_vs_predicted_distribution.png", dpi=150)
    plt.close(fig)


def main() -> None:
    df_train, df_test = load_and_prepare_data(DATA_PATH)

    logger.info("Fitting multi-field ColumnTransformer on train+val...")
    t_feat_start = time.perf_counter()
    ct = build_feature_transformer()
    X_train = ct.fit_transform(df_train)
    X_test = ct.transform(df_test)
    logger.info(
        "Feature matrix built: X_train=%s, X_test=%s (%.2fs)",
        X_train.shape,
        X_test.shape,
        time.perf_counter() - t_feat_start,
    )

    y_train = df_train["category_label"].values
    y_test = df_test["category_label"].values

    soft_weights = compute_soft_class_weights(y_train, power=0.10)

    candidates = [
        (
            "Logistic Regression (Multi-Field TF-IDF)",
            LogisticRegression(
                C=2.0,
                max_iter=500,
                solver="lbfgs",
                class_weight=soft_weights,
                random_state=42,
            ),
        ),
        (
            "Complement Naive Bayes (Multi-Field TF-IDF)",
            ComplementNB(alpha=0.2),
        ),
        (
            "Multinomial Naive Bayes (Multi-Field TF-IDF)",
            MultinomialNB(alpha=0.2),
        ),
    ]

    results = [evaluate_model(name, clf, X_train, y_train, X_test, y_test) for name, clf in candidates]
    results.sort(key=lambda r: r["top1"], reverse=True)
    best = results[0]

    # Build metrics_summary.csv
    metrics_rows = [
        {
            "Model": r["name"],
            "Accuracy": round(r["top1"], 4),
            "Top-1 Accuracy": round(r["top1"], 4),
            "Top-2 Accuracy": round(r["top2"], 4),
            "Weighted Precision": round(r["w_prec"], 4),
            "Weighted Recall": round(r["w_rec"], 4),
            "Weighted F1-Score": round(r["w_f1"], 4),
            "Training Time (s)": round(r["train_time"], 2),
            "Inference Time (s)": round(r["inf_time"], 2),
        }
        for r in results
    ]
    df_metrics = pd.DataFrame(metrics_rows)

    # Build classification_report.csv from best model
    classes = sorted(np.unique(y_test).tolist())
    rep_dict = classification_report(y_test, best["preds"], labels=classes, output_dict=True, zero_division=0)
    report_rows = [
        {
            "Kategori": cls,
            "Support": int(rep_dict[cls]["support"]),
            "Precision": round(float(rep_dict[cls]["precision"]), 4),
            "Recall": round(float(rep_dict[cls]["recall"]), 4),
            "F1-Score": round(float(rep_dict[cls]["f1-score"]), 4),
        }
        for cls in classes
    ]
    df_report = pd.DataFrame(report_rows)

    # Build predictions_output.csv
    df_preds = df_test.copy()
    df_preds["predicted_category"] = best["preds"]
    df_preds["is_correct"] = df_preds["category_label"] == df_preds["predicted_category"]
    df_preds = df_preds[PREDICTION_EXPORT_COLS]

    # Build top_features.json from LogisticRegression
    lr_result = next(r for r in results if isinstance(r["model"], LogisticRegression))
    top_features = extract_top_features(ct, lr_result["model"], top_n=5)

    # Export to primary output directory, then mirror to secondary directory
    primary_dir = OUTPUT_DIRS[0]
    primary_dir.mkdir(parents=True, exist_ok=True)

    df_metrics.to_csv(primary_dir / "metrics_summary.csv", index=False)
    df_report.to_csv(primary_dir / "classification_report.csv", index=False)
    df_preds.to_csv(primary_dir / "predictions_output.csv", index=False)
    with open(primary_dir / "top_features.json", "w", encoding="utf-8") as f:
        json.dump(top_features, f, indent=4, ensure_ascii=False)

    save_charts(primary_dir, df_metrics, y_test, best["preds"], classes)
    logger.info("Saved all artifacts to %s", primary_dir)

    artifact_files = [
        "metrics_summary.csv",
        "classification_report.csv",
        "predictions_output.csv",
        "top_features.json",
        "model_comparison_chart.png",
        "confusion_matrix_heatmap.png",
        "actual_vs_predicted_distribution.png",
    ]
    for mirror_dir in OUTPUT_DIRS[1:]:
        mirror_dir.mkdir(parents=True, exist_ok=True)
        for fname in artifact_files:
            shutil.copy2(primary_dir / fname, mirror_dir / fname)
        logger.info("Mirrored all artifacts to %s", mirror_dir)


if __name__ == "__main__":
    main()
