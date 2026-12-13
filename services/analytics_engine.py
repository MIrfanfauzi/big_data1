"""Backend analytics engine for artifact loading, KPI computation, and error analysis."""

from __future__ import annotations

import glob
import logging
import os
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

BASELINE_TOP1_ACC = 0.7032

CATEGORIES = [
    "Admin & HR",
    "Customer Service",
    "Design & Media",
    "Education",
    "Finance & Accounting",
    "Healthcare",
    "Hospitality & F&B",
    "IT & Engineering",
    "Manufacturing",
    "Marketing",
    "Operations & Logistics",
    "Other",
    "Sales & Business",
]

DEFAULT_ARTIFACT_DIRS = [
    "output_job_classification",
    "output",
    "artifacts_v2",
    "artifacts_hdfs",
    "drive-download-20261114T132225Z-1-001",
]


def generate_fallback_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Generate deterministic fallback evaluation artifacts when CSV files are unavailable."""
    rng = np.random.default_rng(42)
    n_samples = 3000
    sources = ["glints", "jobstreet", "karirhub"]
    job_types = ["full_time", "contract", "internship", "part_time"]
    cat_weights = [0.08, 0.03, 0.04, 0.05, 0.09, 0.05, 0.15, 0.09, 0.10, 0.10, 0.06, 0.03, 0.13]

    actual_cats = rng.choice(CATEGORIES, size=n_samples, p=cat_weights)
    confusions = {
        "Sales & Business": "Marketing",
        "Marketing": "Sales & Business",
        "Customer Service": "Sales & Business",
        "Design & Media": "Marketing",
        "IT & Engineering": "Operations & Logistics",
        "Admin & HR": "Finance & Accounting",
        "Hospitality & F&B": "Customer Service",
        "Other": "Admin & HR",
    }

    pred_cats = []
    for cat in actual_cats:
        if rng.random() < 0.7916:
            pred_cats.append(cat)
        else:
            pred_cats.append(confusions.get(cat, str(rng.choice(CATEGORIES))))

    is_correct = [a == p for a, p in zip(actual_cats, pred_cats)]
    sample_titles = [
        "Staff Administrasi",
        "Customer Service Officer",
        "Graphic Designer",
        "Guru Bahasa Inggris",
        "Accounting Specialist",
        "Perawat Medis",
        "Cook Helper",
        "Backend Developer Java",
        "Operator Produksi Mesin",
        "Digital Marketing Specialist",
        "Logistics Coordinator",
        "Staff Umum",
        "Sales Executive B2B",
    ]

    df_preds = pd.DataFrame(
        {
            "job_id": [f"job_{i:05d}" for i in range(n_samples)],
            "source": rng.choice(sources, size=n_samples, p=[0.55, 0.35, 0.10]),
            "job_title": [f"{rng.choice(sample_titles)} #{i % 100}" for i in range(n_samples)],
            "location": rng.choice(
                ["Jakarta", "Surabaya", "Bandung", "Tangerang", "Semarang", "Bekasi"],
                size=n_samples,
            ),
            "job_type": rng.choice(job_types, size=n_samples, p=[0.75, 0.15, 0.07, 0.03]),
            "salary_min": rng.choice(
                [4500000, 5000000, 6000000, 8000000, 10000000, np.nan],
                size=n_samples,
                p=[0.25, 0.25, 0.2, 0.1, 0.05, 0.15],
            ),
            "salary_max": rng.choice(
                [6000000, 8000000, 10000000, 15000000, 20000000, np.nan],
                size=n_samples,
                p=[0.2, 0.25, 0.2, 0.15, 0.05, 0.15],
            ),
            "category_label": actual_cats,
            "is_multi_role": rng.choice([0, 1], size=n_samples, p=[0.82, 0.18]),
            "label_confidence": np.clip(rng.normal(0.92, 0.10, size=n_samples), 0.5, 1.0),
            "predicted_category": pred_cats,
            "is_correct": is_correct,
        }
    )

    df_metrics = pd.DataFrame(
        [
            {
                "Model": "Logistic Regression (L2 Normalized)",
                "Top-1 Accuracy": 0.7916,
                "Top-2 Accuracy": 0.9011,
                "Weighted Precision": 0.7840,
                "Weighted Recall": 0.7916,
                "Weighted F1-Score": 0.7867,
                "Training Time (s)": 32.91,
                "Inference Time (s)": 0.02,
            },
            {
                "Model": "Multinomial Naive Bayes",
                "Top-1 Accuracy": 0.7539,
                "Top-2 Accuracy": 0.8708,
                "Weighted Precision": 0.7539,
                "Weighted Recall": 0.7539,
                "Weighted F1-Score": 0.7436,
                "Training Time (s)": 0.15,
                "Inference Time (s)": 0.03,
            },
        ]
    )

    rows_rep = []
    for cat in CATEGORIES:
        sub = df_preds[df_preds["category_label"] == cat]
        support = len(sub)
        true_pos = int(sub["is_correct"].sum()) if support > 0 else 0
        pred_total = int((df_preds["predicted_category"] == cat).sum())
        precision = true_pos / pred_total if pred_total > 0 else 0.0
        recall = true_pos / support if support > 0 else 0.0
        f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
        rows_rep.append(
            {
                "Kategori": cat,
                "Support": support,
                "Precision": round(precision, 4),
                "Recall": round(recall, 4),
                "F1-Score": round(f1, 4),
            }
        )
    df_report = pd.DataFrame(rows_rep)

    return df_preds, df_metrics, df_report


def _discover_artifact_paths(search_dirs: list[str]) -> tuple[str | None, str | None, str | None]:
    """Locate prediction, metrics, and classification report CSV files."""
    found_pred: str | None = None
    found_metrics: str | None = None
    found_report: str | None = None

    for directory in search_dirs:
        if not os.path.exists(directory):
            continue
        csv_candidates = sorted(
            set(
                glob.glob(os.path.join(directory, "**", "*.csv"), recursive=True)
                + glob.glob(os.path.join(directory, "*.csv"))
            )
        )
        for path in csv_candidates:
            name = os.path.basename(path).lower()
            if not found_pred and any(
                key in name for key in ("predictions_output", "job_predictions", "prediction", "preds")
            ):
                found_pred = path
            if not found_metrics and "metrics" in name:
                found_metrics = path
            if not found_report and any(key in name for key in ("classification_report", "per_class")):
                found_report = path

    return found_pred, found_metrics, found_report


def load_evaluation_artifacts(
    search_dirs: list[str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load (df_preds, df_metrics, df_report) from output_job_classification/ with fallback."""
    dirs = search_dirs if search_dirs is not None else DEFAULT_ARTIFACT_DIRS
    found_pred, found_metrics, found_report = _discover_artifact_paths(dirs)

    try:
        df_preds = pd.read_csv(found_pred, low_memory=False) if (found_pred and os.path.exists(found_pred)) else None
        if df_preds is not None and "is_correct" not in df_preds.columns:
            if {"category_label", "predicted_category"}.issubset(df_preds.columns):
                df_preds["is_correct"] = df_preds["category_label"] == df_preds["predicted_category"]
            else:
                df_preds["is_correct"] = False

        df_metrics = pd.read_csv(found_metrics) if (found_metrics and os.path.exists(found_metrics)) else None
        df_report = pd.read_csv(found_report) if (found_report and os.path.exists(found_report)) else None

        if df_preds is None or df_metrics is None or df_report is None:
            logger.warning("One or more evaluation artifacts missing; filling gaps with fallback data.")
            df_preds_f, df_metrics_f, df_report_f = generate_fallback_data()
            df_preds = df_preds if df_preds is not None else df_preds_f
            df_metrics = df_metrics if df_metrics is not None else df_metrics_f
            df_report = df_report if df_report is not None else df_report_f

        return df_preds, df_metrics, df_report
    except Exception as exc:
        logger.warning("Failed to load evaluation artifacts (%s); using fallback data.", exc)
        return generate_fallback_data()


def _extract_metric_value(row: pd.Series, candidates: tuple[str, ...], default: float = 0.0) -> float:
    """Safely extract the first available numeric metric column from a DataFrame row."""
    for col in candidates:
        if col in row.index and pd.notna(row[col]):
            return float(row[col])
    return default


def compute_dashboard_kpis(
    df_filtered: pd.DataFrame,
    df_metrics: pd.DataFrame,
    selected_model: str,
) -> dict[str, Any]:
    """Compute model-level KPIs (with dynamic delta vs baseline 0.7032) and active-segment stats."""
    filtered_count = int(len(df_filtered)) if df_filtered is not None else 0
    if filtered_count > 0:
        if "is_correct" in df_filtered.columns:
            correct_series = df_filtered["is_correct"].astype(bool)
        elif {"category_label", "predicted_category"}.issubset(df_filtered.columns):
            correct_series = df_filtered["category_label"] == df_filtered["predicted_category"]
        else:
            correct_series = pd.Series(False, index=df_filtered.index)
        filtered_acc = float(correct_series.mean())
    else:
        filtered_acc = 0.0

    if df_metrics is not None and not df_metrics.empty:
        if "Model" in df_metrics.columns:
            matched = df_metrics[df_metrics["Model"] == selected_model]
            sel_row = matched.iloc[0] if not matched.empty else df_metrics.iloc[0]
        else:
            sel_row = df_metrics.iloc[0]

        top1_acc = _extract_metric_value(sel_row, ("Top-1 Accuracy", "Accuracy"), default=0.0)
        top2_acc = _extract_metric_value(sel_row, ("Top-2 Accuracy",), default=0.0)
        weighted_f1 = _extract_metric_value(sel_row, ("Weighted F1-Score", "Weighted F1"), default=0.0)
        weighted_precision = _extract_metric_value(sel_row, ("Weighted Precision",), default=0.0)
        weighted_recall = _extract_metric_value(sel_row, ("Weighted Recall",), default=0.0)
        training_time_sec = _extract_metric_value(sel_row, ("Training Time (s)", "Training Time"), default=0.0)
    else:
        top1_acc = 0.0
        top2_acc = 0.0
        weighted_f1 = 0.0
        weighted_precision = 0.0
        weighted_recall = 0.0
        training_time_sec = 0.0

    # Dynamic delta against baseline 0.7032 so NB (75.39%) -> +0.0507 (+5.07%), LR (79.16%) -> +0.0884 (+8.84%)
    top1_delta = round(top1_acc - BASELINE_TOP1_ACC, 6)

    return {
        "top1_acc": top1_acc,
        "top1_delta": top1_delta,
        "baseline_acc": BASELINE_TOP1_ACC,
        "top2_acc": top2_acc,
        "weighted_f1": weighted_f1,
        "weighted_precision": weighted_precision,
        "weighted_recall": weighted_recall,
        "training_time_sec": training_time_sec,
        "filtered_count": filtered_count,
        "filtered_acc": filtered_acc,
    }


def compute_confusion_and_pairs(
    df_filtered: pd.DataFrame,
    top_n: int = 7,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute confusion matrix crosstab and top misclassified actual -> predicted pairs."""
    required_cols = {"category_label", "predicted_category"}
    if df_filtered is None or df_filtered.empty or not required_cols.issubset(df_filtered.columns):
        empty_pairs = pd.DataFrame(columns=["category_label", "predicted_category", "Jumlah", "Pasangan"])
        return pd.DataFrame(), empty_pairs

    cats_active = sorted(
        set(df_filtered["category_label"].dropna().unique()).union(
            set(df_filtered["predicted_category"].dropna().unique())
        )
    )
    cm_crosstab = pd.crosstab(
        df_filtered["category_label"],
        df_filtered["predicted_category"],
    ).reindex(index=cats_active, columns=cats_active, fill_value=0)

    if "is_correct" in df_filtered.columns:
        wrong_df = df_filtered[df_filtered["is_correct"] == False]  # noqa: E712
    else:
        wrong_df = df_filtered[df_filtered["category_label"] != df_filtered["predicted_category"]]

    if wrong_df.empty:
        empty_pairs = pd.DataFrame(columns=["category_label", "predicted_category", "Jumlah", "Pasangan"])
        return cm_crosstab, empty_pairs

    pairs = (
        wrong_df.groupby(["category_label", "predicted_category"])
        .size()
        .reset_index(name="Jumlah")
    )
    pairs["Pasangan"] = pairs["category_label"] + " -> " + pairs["predicted_category"]
    top_misclassified_pairs_df = pairs.sort_values("Jumlah", ascending=False).head(top_n).reset_index(drop=True)

    return cm_crosstab, top_misclassified_pairs_df
