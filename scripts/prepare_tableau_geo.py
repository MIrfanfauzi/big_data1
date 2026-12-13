# -*- coding: utf-8 -*-
"""Prepare Tableau-ready Indonesian geographic summary CSV from model predictions.

Reads ``output_job_classification/predictions_output.csv``, enriches raw locations
via ``services.geo_mapper.enrich_locations``, aggregates province-level metrics
via ``services.geo_mapper.aggregate_geo_summary`` (excluding 'Unknown' locations),
and writes ``output_job_classification/location_map_tableau.csv`` (plus
``drive-download-20261114T132225Z-1-001/location_map_tableau.csv`` if present).
"""
from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

import pandas as pd

# Ensure repository root is importable when executed as `python scripts/prepare_tableau_geo.py`
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from services.geo_mapper import FALLBACK_LABEL, aggregate_geo_summary, enrich_locations

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("prepare_tableau_geo")


def prepare_tableau_geo(
    input_path: Path | None = None,
    output_path: Path | None = None,
    mirror_dir: Path | None = None,
) -> pd.DataFrame:
    """Run location enrichment and province aggregation, then export Tableau CSVs."""
    src = input_path or (REPO_ROOT / "output_job_classification" / "predictions_output.csv")
    dst = output_path or (REPO_ROOT / "output_job_classification" / "location_map_tableau.csv")
    alt_dir = mirror_dir or (REPO_ROOT / "drive-download-20261114T132225Z-1-001")

    if not src.exists():
        raise FileNotFoundError(f"Input predictions file not found: {src}")

    logger.info("Reading predictions from %s", src)
    df = pd.read_csv(src)
    total_rows = len(df)

    enriched = enrich_locations(df)
    mapped_rows = int((enriched["province"] != FALLBACK_LABEL).sum())
    coverage_pct = (mapped_rows / total_rows * 100.0) if total_rows else 0.0
    logger.info("Mapped %d / %d rows (%.2f%%) to Indonesian provinces.", mapped_rows, total_rows, coverage_pct)

    summary = aggregate_geo_summary(enriched, include_unknown=False)
    summary.insert(0, "country", "Indonesia")

    dst.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(dst, index=False, encoding="utf-8-sig")
    logger.info("Wrote %d province rows to %s", len(summary), dst)

    if alt_dir.exists() and alt_dir.is_dir():
        alt_dst = alt_dir / "location_map_tableau.csv"
        summary.to_csv(alt_dst, index=False, encoding="utf-8-sig")
        logger.info("Mirrored %d province rows to %s", len(summary), alt_dst)

    return summary


if __name__ == "__main__":
    result = prepare_tableau_geo()
    print(f"Generated {len(result)} province rows; total mapped jobs = {int(result['total_jobs'].sum())}")
