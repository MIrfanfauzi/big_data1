# -*- coding: utf-8 -*-
"""
Error Diagnosis & Feature Signal Analysis for Job Classification.

Inspects `merged_jobs_clean_v2.csv` and `output_job_classification/predictions_output.csv`
to diagnose the remaining 20.84% classification errors (79.16% Top-1 Accuracy):
1. Top directional and symmetric misclassified pairs.
2. Per-class Precision/Recall/F1 bottlenecks and data quality slice effects.
3. Predictive signal (Cramer's V & Mutual Information) of structured metadata
   (`job_type`, `experience_level`, `education_req`, `title_level`, `source`)
   globally and across confused pairs.
4. Controlled ablation testing whether separating `title_clean` (word + char_wb
   n-grams), `skills_clean`/`resp_clean`, and `desc_clean` reduces boilerplate
   dilution, plus the impact of adding structured metadata.
"""
import argparse
import logging
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    mutual_info_score,
    top_k_accuracy_score,
)
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import OneHotEncoder

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("error_diagnosis")

DEFAULT_MERGED_PATH = Path("merged_jobs_clean_v2.csv")
DEFAULT_PREDS_PATH = Path("output_job_classification/predictions_output.csv")

BOTTLENECK_CLASSES = [
    "Other",
    "Customer Service",
    "IT & Engineering",
    "Design & Media",
]

CONFUSED_PAIRS = [
    ("Manufacturing", "IT & Engineering"),
    ("Sales & Business", "Marketing"),
    ("Operations & Logistics", "Manufacturing"),
]

METADATA_COLS = [
    "job_type",
    "experience_level",
    "education_req",
    "title_level",
    "source",
]


def load_and_merge_data(
    merged_path: Path, preds_path: Path
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Load merged dataset and test predictions, validating join integrity."""
    if not merged_path.exists():
        raise FileNotFoundError(f"Missing dataset: {merged_path}")
    if not preds_path.exists():
        raise FileNotFoundError(f"Missing predictions: {preds_path}")

    merged_df = pd.read_csv(merged_path, low_memory=False)
    preds_df = pd.read_csv(preds_path, low_memory=False)

    # Deduplicate merged_df on job_id if any exist, keeping first
    merged_df = merged_df.drop_duplicates(subset=["job_id"]).copy()

    extra_cols = [
        "job_id",
        "title_clean",
        "title_level",
        "desc_clean",
        "skills_clean",
        "resp_clean",
        "model_text",
        "label_was_repaired",
        "split",
    ]
    available_extra = [c for c in extra_cols if c in merged_df.columns]
    test_merged = preds_df.merge(
        merged_df[available_extra], on="job_id", how="left", validate="one_to_one"
    )
    if len(test_merged) != len(preds_df):
        raise ValueError(
            f"Join mismatch: preds={len(preds_df)}, merged={len(test_merged)}"
        )

    for col in [
        "title_clean",
        "desc_clean",
        "skills_clean",
        "resp_clean",
        "model_text",
    ]:
        if col in test_merged.columns:
            test_merged[col] = test_merged[col].fillna("").astype(str)
        if col in merged_df.columns:
            merged_df[col] = merged_df[col].fillna("").astype(str)

    for col in METADATA_COLS:
        if col in test_merged.columns:
            test_merged[col] = (
                test_merged[col].fillna("unknown").astype(str).str.strip().replace("", "unknown")
            )
        if col in merged_df.columns:
            merged_df[col] = (
                merged_df[col].fillna("unknown").astype(str).str.strip().replace("", "unknown")
            )

    test_merged["is_correct"] = (
        test_merged["category_label"] == test_merged["predicted_category"]
    )
    return merged_df, test_merged


def cramers_v(series_x: pd.Series, series_y: pd.Series) -> float:
    """Compute bias-corrected Cramer's V between two categorical series."""
    confusion = pd.crosstab(series_x, series_y)
    if confusion.shape[0] < 2 or confusion.shape[1] < 2:
        return 0.0
    chi2 = chi2_contingency(confusion)[0]
    n = confusion.sum().sum()
    if n <= 1:
        return 0.0
    phi2 = chi2 / n
    r, k = confusion.shape
    phi2_corr = max(0.0, phi2 - ((k - 1) * (r - 1)) / (n - 1))
    r_corr = r - ((r - 1) ** 2) / (n - 1)
    k_corr = k - ((k - 1) ** 2) / (n - 1)
    denom = min(k_corr - 1, r_corr - 1)
    if denom <= 0:
        return 0.0
    return float(np.sqrt(phi2_corr / denom))


def analyze_per_class_bottlenecks(test_df: pd.DataFrame) -> pd.DataFrame:
    """Compute per-class metrics and highlight bottleneck classes & data slices."""
    total = len(test_df)
    errors_df = test_df[~test_df["is_correct"]]
    n_errors = len(errors_df)
    acc = (total - n_errors) / total

    logger.info("=== 1. OVERALL & PER-CLASS BOTTLENECKS ===")
    logger.info(
        "Test rows: %d | Correct: %d (%.2f%%) | Errors: %d (%.2f%%)",
        total,
        total - n_errors,
        acc * 100,
        n_errors,
        (n_errors / total) * 100,
    )

    labels = sorted(test_df["category_label"].unique())
    report = classification_report(
        test_df["category_label"],
        test_df["predicted_category"],
        labels=labels,
        output_dict=True,
        zero_division=0,
    )

    rows = []
    for lbl in labels:
        sub = test_df[test_df["category_label"] == lbl]
        fn_count = int((sub["predicted_category"] != lbl).sum())
        fp_count = int(
            ((test_df["predicted_category"] == lbl) & (test_df["category_label"] != lbl)).sum()
        )
        rows.append(
            {
                "category": lbl,
                "support": int(report[lbl]["support"]),
                "precision": report[lbl]["precision"],
                "recall": report[lbl]["recall"],
                "f1": report[lbl]["f1-score"],
                "fn_errors": fn_count,
                "fp_errors": fp_count,
                "share_of_all_errors": fn_count / n_errors if n_errors else 0.0,
            }
        )
    metrics_df = pd.DataFrame(rows).sort_values("f1", ascending=True)

    logger.info("\nPer-Class Performance (sorted by F1 ascending):")
    for _, r in metrics_df.iterrows():
        marker = " <-- BOTTLENECK" if r["category"] in BOTTLENECK_CLASSES else ""
        logger.info(
            "  %-24s | Sup=%4d | P=%.4f | R=%.4f | F1=%.4f | FN=%3d (%.1f%% err) | FP=%3d%s",
            r["category"],
            r["support"],
            r["precision"],
            r["recall"],
            r["f1"],
            r["fn_errors"],
            r["share_of_all_errors"] * 100,
            r["fp_errors"],
            marker,
        )

    # Slice analysis: is_multi_role, label_confidence, label_was_repaired
    logger.info("\nData Quality Slice Error Rates:")
    if "is_multi_role" in test_df.columns:
        for val, grp in test_df.groupby("is_multi_role"):
            logger.info(
                "  is_multi_role=%s: n=%d (%.1f%%), error_rate=%.2f%%",
                val,
                len(grp),
                len(grp) / total * 100,
                (1 - grp["is_correct"].mean()) * 100,
            )
    if "label_was_repaired" in test_df.columns:
        for val, grp in test_df.groupby("label_was_repaired"):
            logger.info(
                "  label_was_repaired=%s: n=%d (%.1f%%), error_rate=%.2f%%",
                val,
                len(grp),
                len(grp) / total * 100,
                (1 - grp["is_correct"].mean()) * 100,
            )
    if "label_confidence" in test_df.columns:
        bins = pd.cut(
            test_df["label_confidence"],
            bins=[0.0, 0.599, 0.799, 0.999, 1.01],
            labels=["<0.60", "0.60-0.79", "0.80-0.99", "1.00"],
        )
        for b, grp in test_df.groupby(bins, observed=False):
            if len(grp) > 0:
                logger.info(
                    "  label_confidence %s: n=%d (%.1f%%), error_rate=%.2f%%",
                    b,
                    len(grp),
                    len(grp) / total * 100,
                    (1 - grp["is_correct"].mean()) * 100,
                )

    return metrics_df


def analyze_misclassified_pairs(test_df: pd.DataFrame) -> None:
    """Quantify top directional and symmetric misclassified pairs and Other errors."""
    errors_df = test_df[~test_df["is_correct"]]
    n_errors = len(errors_df)

    logger.info("\n=== 2. TOP MISCLASSIFIED PAIRS ===")
    dir_counts = (
        errors_df.groupby(["category_label", "predicted_category"])
        .size()
        .reset_index(name="count")
        .sort_values("count", ascending=False)
    )
    logger.info("Top 15 Directional Errors (Actual -> Predicted):")
    for _, r in dir_counts.head(15).iterrows():
        logger.info(
            "  %-24s -> %-24s : %3d (%.2f%% of errors)",
            r["category_label"],
            r["predicted_category"],
            r["count"],
            r["count"] / n_errors * 100,
        )

    # Symmetric pairs
    sym_map: Dict[Tuple[str, str], Dict[str, int]] = {}
    for _, r in dir_counts.iterrows():
        a, b, c = r["category_label"], r["predicted_category"], int(r["count"])
        pair = tuple(sorted((a, b)))
        if pair not in sym_map:
            sym_map[pair] = {"total": 0, f"{pair[0]}->{pair[1]}": 0, f"{pair[1]}->{pair[0]}": 0}
        sym_map[pair]["total"] += c
        sym_map[pair][f"{a}->{b}"] += c

    sym_sorted = sorted(sym_map.items(), key=lambda x: x[1]["total"], reverse=True)
    logger.info("\nTop 10 Symmetric Confused Pairs (A <-> B):")
    for pair, stats in sym_sorted[:10]:
        k1 = f"{pair[0]}->{pair[1]}"
        k2 = f"{pair[1]}->{pair[0]}"
        logger.info(
            "  %-24s <-> %-24s : %3d (%.2f%% of errors) [%s: %d, %s: %d]",
            pair[0],
            pair[1],
            stats["total"],
            stats["total"] / n_errors * 100,
            k1,
            stats[k1],
            k2,
            stats[k2],
        )

    # Other breakdown
    other_fn = errors_df[errors_df["category_label"] == "Other"]
    other_fp = errors_df[errors_df["predicted_category"] == "Other"]
    logger.info(
        "\n'Other' Class Error Breakdown: FN=%d (actual Other predicted elsewhere), FP=%d (other classes predicted as Other)",
        len(other_fn),
        len(other_fp),
    )
    logger.info("  Top predictions when Actual == 'Other':")
    for pred, cnt in other_fn["predicted_category"].value_counts().head(6).items():
        logger.info("    -> %-24s: %3d (%.1f%% of Other FN)", pred, cnt, cnt / len(other_fn) * 100)
    logger.info("  Top actuals when Predicted == 'Other':")
    for act, cnt in other_fp["category_label"].value_counts().head(6).items():
        logger.info("    <- %-24s: %3d (%.1f%% of Other FP)", act, cnt, cnt / len(other_fp) * 100)


def analyze_metadata_signal(test_df: pd.DataFrame) -> None:
    """Measure predictive signal of structured metadata globally and on confused pairs."""
    logger.info("\n=== 3. STRUCTURED METADATA PREDICTIVE SIGNAL ===")
    logger.info("Global Signal vs category_label (Test Set, n=%d):", len(test_df))
    for col in METADATA_COLS:
        cv = cramers_v(test_df[col], test_df["category_label"])
        mi = mutual_info_score(test_df[col], test_df["category_label"])
        unk_rate = (test_df[col].str.lower().isin(["unknown", "none", "nan", ""])).mean()
        n_unique = test_df[col].nunique()
        logger.info(
            "  %-18s | unique=%3d | unknown/none=%.1f%% | CramerV=%.4f | MI=%.4f",
            col,
            n_unique,
            unk_rate * 100,
            cv,
            mi,
        )

    logger.info("\nPairwise Discriminative Signal (Cramer's V within confused pairs):")
    for cls_a, cls_b in CONFUSED_PAIRS:
        sub = test_df[test_df["category_label"].isin([cls_a, cls_b])]
        logger.info("  Pair: %s vs %s (n=%d)", cls_a, cls_b, len(sub))
        for col in METADATA_COLS:
            cv = cramers_v(sub[col], sub["category_label"])
            # Find top discriminative value with >= 20 samples
            ct = pd.crosstab(sub[col], sub["category_label"])
            ct["total"] = ct.sum(axis=1)
            ct_big = ct[ct["total"] >= 20].copy()
            top_hint = ""
            if len(ct_big) > 0:
                ct_big["p_a"] = ct_big[cls_a] / ct_big["total"]
                # Pick value furthest from base rate
                base_a = (sub["category_label"] == cls_a).mean()
                ct_big["diff"] = (ct_big["p_a"] - base_a).abs()
                best_val = ct_big["diff"].idxmax()
                best_pa = ct_big.loc[best_val, "p_a"]
                best_n = int(ct_big.loc[best_val, "total"])
                top_hint = f"best='{best_val}' (n={best_n}, P({cls_a})={best_pa:.1%})"
            logger.info("    %-18s | CramerV=%.4f | %s", col, cv, top_hint)


def analyze_text_dilution(test_df: pd.DataFrame) -> None:
    """Quantify field lengths and empty rates to diagnose boilerplate dilution."""
    logger.info("\n=== 4. TEXT FIELD LENGTH & BOILERPLATE DILUTION STATS ===")
    for col in ["title_clean", "skills_clean", "resp_clean", "desc_clean"]:
        tokens = test_df[col].str.split().str.len()
        empty_pct = (tokens == 0).mean() * 100
        logger.info(
            "  %-14s | empty=%.1f%% | mean_tokens=%.1f | median=%.1f | p90=%.1f",
            col,
            empty_pct,
            tokens.mean(),
            tokens.median(),
            tokens.quantile(0.90),
        )


def _eval_sklearn_model(
    name: str,
    clf: Pipeline,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    labels: List[str],
) -> Dict[str, float]:
    """Fit and evaluate a scikit-learn pipeline on the exact train/test split."""
    t0 = time.time()
    clf.fit(train_df, train_df["category_label"])
    fit_s = time.time() - t0

    preds = clf.predict(test_df)
    probs = clf.predict_proba(test_df)

    top1 = accuracy_score(test_df["category_label"], preds)
    top2 = top_k_accuracy_score(
        test_df["category_label"], probs, k=2, labels=clf.classes_
    )
    wf1 = f1_score(test_df["category_label"], preds, average="weighted")
    mf1 = f1_score(test_df["category_label"], preds, average="macro")

    rep = classification_report(
        test_df["category_label"], preds, labels=labels, output_dict=True, zero_division=0
    )
    bottleneck_f1s = {b: rep[b]["f1-score"] for b in BOTTLENECK_CLASSES}

    logger.info(
        "  %-44s | Top1=%.4f | Top2=%.4f | wF1=%.4f | mF1=%.4f | %.1fs",
        name,
        top1,
        top2,
        wf1,
        mf1,
        fit_s,
    )
    logger.info(
        "    Bottleneck F1 -> Other=%.4f | CustSvc=%.4f | IT&Eng=%.4f | Design=%.4f",
        bottleneck_f1s["Other"],
        bottleneck_f1s["Customer Service"],
        bottleneck_f1s["IT & Engineering"],
        bottleneck_f1s["Design & Media"],
    )
    return {
        "name": name,
        "top1": top1,
        "top2": top2,
        "weighted_f1": wf1,
        "macro_f1": mf1,
        **{f"f1_{k}": v for k, v in bottleneck_f1s.items()},
    }


def run_feature_ablation(merged_df: pd.DataFrame) -> List[Dict[str, float]]:
    """Run controlled ablation comparing single-field vs separated fields + metadata."""
    logger.info("\n=== 5. CONTROLLED FEATURE SEPARATION & METADATA ABLATION ===")

    train_df = merged_df[
        merged_df["split"].isin(["train", "val"])
        & (merged_df["label_confidence"].fillna(1.0) >= 0.60)
    ].copy()
    test_df = merged_df[merged_df["split"] == "test"].copy()

    for df in (train_df, test_df):
        df["skills_resp"] = (df["skills_clean"] + " " + df["resp_clean"]).str.strip()
        df["concat_text"] = (
            df["title_clean"]
            + " "
            + df["title_clean"]
            + " "
            + df["skills_resp"]
            + " "
            + df["desc_clean"]
        ).str.strip()
        df["is_multi_role_str"] = df["is_multi_role"].fillna(0).astype(int).astype(str)

    labels = sorted(train_df["category_label"].unique())
    logger.info("Ablation split: Train=%d, Test=%d (LogReg C=2.0, balanced=None)", len(train_df), len(test_df))

    results = []

    # 1. Single concatenated TF-IDF (baseline mimicking single-vectorizer dilution)
    ct_concat = ColumnTransformer(
        [
            (
                "concat",
                TfidfVectorizer(
                    ngram_range=(1, 2), min_df=3, max_df=0.85, max_features=45000, sublinear_tf=True
                ),
                "concat_text",
            )
        ]
    )
    results.append(
        _eval_sklearn_model(
            "1. Concatenated Single TF-IDF (word 1-2)",
            Pipeline(
                [
                    ("feat", ct_concat),
                    ("clf", LogisticRegression(C=2.0, max_iter=300)),
                ]
            ),
            train_df,
            test_df,
            labels,
        )
    )

    # 2. Separated Fields (word 1-2 only, weighted)
    ct_sep_word = ColumnTransformer(
        [
            (
                "title_w",
                TfidfVectorizer(
                    ngram_range=(1, 2), min_df=2, max_features=20000, sublinear_tf=True
                ),
                "title_clean",
            ),
            (
                "skills_resp",
                TfidfVectorizer(
                    ngram_range=(1, 2), min_df=3, max_df=0.85, max_features=25000, sublinear_tf=True
                ),
                "skills_resp",
            ),
            (
                "desc",
                TfidfVectorizer(
                    ngram_range=(1, 2), min_df=5, max_df=0.75, max_features=25000, sublinear_tf=True
                ),
                "desc_clean",
            ),
        ],
        transformer_weights={"title_w": 1.8, "skills_resp": 1.1, "desc": 0.6},
    )
    results.append(
        _eval_sklearn_model(
            "2. Separated Fields (word 1-2 weighted)",
            Pipeline(
                [
                    ("feat", ct_sep_word),
                    ("clf", LogisticRegression(C=2.0, max_iter=300)),
                ]
            ),
            train_df,
            test_df,
            labels,
        )
    )

    # 3. Separated Fields + Title char_wb (3, 5)
    title_union = FeatureUnion(
        [
            (
                "word",
                TfidfVectorizer(
                    ngram_range=(1, 2), min_df=2, max_features=20000, sublinear_tf=True
                ),
            ),
            (
                "char",
                TfidfVectorizer(
                    analyzer="char_wb", ngram_range=(3, 5), min_df=5, max_features=30000, sublinear_tf=True
                ),
            ),
        ]
    )
    ct_sep_char = ColumnTransformer(
        [
            ("title", title_union, "title_clean"),
            (
                "skills_resp",
                TfidfVectorizer(
                    ngram_range=(1, 2), min_df=3, max_df=0.85, max_features=25000, sublinear_tf=True
                ),
                "skills_resp",
            ),
            (
                "desc",
                TfidfVectorizer(
                    ngram_range=(1, 2), min_df=5, max_df=0.75, max_features=25000, sublinear_tf=True
                ),
                "desc_clean",
            ),
        ],
        transformer_weights={"title": 1.6, "skills_resp": 1.1, "desc": 0.6},
    )
    results.append(
        _eval_sklearn_model(
            "3. Separated + Title (word + char_wb 3-5)",
            Pipeline(
                [
                    ("feat", ct_sep_char),
                    ("clf", LogisticRegression(C=2.0, max_iter=300)),
                ]
            ),
            train_df,
            test_df,
            labels,
        )
    )

    # 4. Separated + Title char_wb + Structured Metadata
    meta_cols = METADATA_COLS + ["is_multi_role_str"]
    ct_full = ColumnTransformer(
        [
            ("title", title_union, "title_clean"),
            (
                "skills_resp",
                TfidfVectorizer(
                    ngram_range=(1, 2), min_df=3, max_df=0.85, max_features=25000, sublinear_tf=True
                ),
                "skills_resp",
            ),
            (
                "desc",
                TfidfVectorizer(
                    ngram_range=(1, 2), min_df=5, max_df=0.75, max_features=25000, sublinear_tf=True
                ),
                "desc_clean",
            ),
            ("meta", OneHotEncoder(handle_unknown="ignore"), meta_cols),
        ],
        transformer_weights={"title": 1.6, "skills_resp": 1.1, "desc": 0.6, "meta": 0.8},
    )
    results.append(
        _eval_sklearn_model(
            "4. Separated + Title char_wb + Metadata",
            Pipeline(
                [
                    ("feat", ct_full),
                    ("clf", LogisticRegression(C=2.0, max_iter=300)),
                ]
            ),
            train_df,
            test_df,
            labels,
        )
    )

    return results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Diagnose job classification errors.")
    parser.add_argument("--merged-csv", type=Path, default=DEFAULT_MERGED_PATH)
    parser.add_argument("--preds-csv", type=Path, default=DEFAULT_PREDS_PATH)
    parser.add_argument(
        "--skip-ablation",
        action="store_true",
        help="Skip scikit-learn feature ablation experiments.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    merged_df, test_df = load_and_merge_data(args.merged_csv, args.preds_csv)
    analyze_per_class_bottlenecks(test_df)
    analyze_misclassified_pairs(test_df)
    analyze_metadata_signal(test_df)
    analyze_text_dilution(test_df)
    if not args.skip_ablation:
        run_feature_ablation(merged_df)
    return 0


if __name__ == "__main__":
    sys.exit(main())
