#!/usr/bin/env python
"""Generate a single overall (macro-averaged) comparison table across all endpoints.

Inputs (if present):
- data/processed/metrics_phase3.csv              (XGBoost, LightGBM)
- data/processed/metrics_chemberta_multitask.csv (ChemBERTa_Multitask)
- data/processed/metrics_mpnn_multitask.csv      (MPNN_Multitask)

Output:
- overall_model_comparison.csv (workspace root)

Notes:
- Uses macro averages across endpoints on the test split.
- Only labeled samples are included per endpoint (handled upstream by each metrics file).
"""

from __future__ import annotations

import argparse
import warnings
from pathlib import Path
from typing import Iterable, List, Optional

warnings.filterwarnings("ignore", category=DeprecationWarning)

import pandas as pd


REPO_DIR = Path(__file__).resolve().parent
DATA_DIR = REPO_DIR / "data" / "processed"


METRIC_COLS: List[str] = [
    "auc",
    "pr_auc",
    "accuracy",
    "f1",
    "precision",
    "recall",
    "specificity",
    "mcc",
]


def _read_if_exists(path: Path) -> Optional[pd.DataFrame]:
    if not path.exists():
        return None
    return pd.read_csv(path)


def _standardize(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Normalize model names
    if "model" in df.columns:
        df["model"] = df["model"].astype(str)

    # Some files include sensitivity as a duplicate of recall; unify to recall.
    if "recall" not in df.columns and "sensitivity" in df.columns:
        df["recall"] = df["sensitivity"]
    if "recall" in df.columns and "sensitivity" in df.columns:
        df = df.drop(columns=["sensitivity"], errors="ignore")

    # Ensure required columns exist (fill missing with NaN so aggregation works).
    for c in METRIC_COLS:
        if c not in df.columns:
            df[c] = pd.NA

    # Split/endpoint are expected; if not present, create placeholders.
    if "split" not in df.columns:
        df["split"] = "test"
    if "endpoint" not in df.columns:
        df["endpoint"] = "ALL"

    # Ensure numeric
    for c in METRIC_COLS:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    return df


def _macro_aggregate(df: pd.DataFrame) -> pd.DataFrame:
    df = df[df["split"].astype(str).str.lower() == "test"].copy()

    rows = []
    for model_name, mdf in df.groupby("model", dropna=False):
        out = {"model": model_name}
        for c in METRIC_COLS:
            out[f"macro_{c}"] = float(mdf[c].mean(skipna=True)) if c in mdf.columns else float("nan")
        rows.append(out)

    out_df = pd.DataFrame(rows)
    out_df = out_df.sort_values(by=["macro_auc"], ascending=False, na_position="last")
    return out_df


def _print_table(df: pd.DataFrame, cols: Iterable[str]) -> None:
    show = df[list(cols)].copy()

    # Pretty formatting for printing
    for c in show.columns:
        if c == "model":
            continue
        show[c] = show[c].map(lambda x: f"{x:.4f}" if pd.notna(x) else "nan")

    print(show.to_string(index=False))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=str, default="overall_model_comparison.csv")
    args = ap.parse_args()

    dfs = []

    phase3 = _read_if_exists(DATA_DIR / "metrics_phase3.csv")
    if phase3 is not None:
        dfs.append(_standardize(phase3))

    chemberta = _read_if_exists(DATA_DIR / "metrics_chemberta_multitask.csv")
    if chemberta is not None:
        dfs.append(_standardize(chemberta))

    mpnn = _read_if_exists(DATA_DIR / "metrics_mpnn_multitask.csv")
    if mpnn is not None:
        dfs.append(_standardize(mpnn))

    if not dfs:
        raise FileNotFoundError(
            "No metrics files found. Expected at least one of: "
            "data/processed/metrics_phase3.csv, metrics_chemberta_multitask.csv, metrics_mpnn_multitask.csv"
        )

    df = pd.concat(dfs, ignore_index=True)

    overall = _macro_aggregate(df)

    print("\nOVERALL MODEL COMPARISON (macro-averaged across endpoints; test split)\n")
    _print_table(
        overall,
        [
            "model",
            "macro_auc",
            "macro_pr_auc",
            "macro_accuracy",
            "macro_f1",
            "macro_precision",
            "macro_recall",
            "macro_specificity",
            "macro_mcc",
        ],
    )

    out_path = (REPO_DIR / args.out).resolve()
    overall.to_csv(out_path, index=False)
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
