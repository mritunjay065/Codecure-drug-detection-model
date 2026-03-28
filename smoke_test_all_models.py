#!/usr/bin/env python
"""Quick smoke test for all trained model artifacts.

Purpose:
- Verify model files exist and can be loaded.
- Verify each model produces numeric predictions for at least one SMILES.

This is intentionally lightweight (no retraining) and is meant to answer:
"Is anything broken?". If this passes, retraining from scratch is usually not
necessary.

Usage:
  python smoke_test_all_models.py
  python smoke_test_all_models.py --smiles "CC(=O)Oc1ccccc1C(=O)O"
"""

from __future__ import annotations

import argparse
from pathlib import Path
import pickle
import sys
from typing import Dict, List, Tuple

import numpy as np


def _load_unified_pipeline():
    # Import lazily so this script fails with a clear message if deps are missing.
    import unified_pipeline as up
    return up


def _is_finite_number(x) -> bool:
    try:
        val = float(x)
    except Exception:
        return False
    return np.isfinite(val)


def _smoke_tox21_lightgbm(smiles: str, endpoints: List[str]) -> Tuple[int, List[str]]:
    import lightgbm as lgb

    up = _load_unified_pipeline()
    feat, meta = up.extract_tox21_features(smiles)
    if feat is None:
        return 1, [f"Tox21 feature extraction failed: {meta}"]

    X = np.asarray(feat, dtype=np.float32).reshape(1, -1)
    errors: List[str] = []

    models_dir = Path(__file__).resolve().parent / "models" / "lightgbm"
    for ep in endpoints:
        model_path = models_dir / f"{ep}.txt"
        if not model_path.exists():
            errors.append(f"Missing LightGBM model: {model_path}")
            continue
        try:
            model = lgb.Booster(model_file=str(model_path))
            prob = model.predict(X)[0]
            if not _is_finite_number(prob):
                errors.append(f"LightGBM {ep}: non-finite prediction: {prob}")
        except Exception as e:
            errors.append(f"LightGBM {ep}: load/predict failed: {type(e).__name__}: {e}")

    return (0 if not errors else 1), errors


def _smoke_tox21_xgboost(smiles: str, endpoints: List[str]) -> Tuple[int, List[str]]:
    import xgboost as xgb

    up = _load_unified_pipeline()
    feat, meta = up.extract_tox21_features(smiles)
    if feat is None:
        return 1, [f"Tox21 feature extraction failed: {meta}"]

    X = np.asarray(feat, dtype=np.float32).reshape(1, -1)
    dmat = xgb.DMatrix(X)

    errors: List[str] = []
    models_dir = Path(__file__).resolve().parent / "models" / "xgboost"

    for ep in endpoints:
        model_path = models_dir / f"{ep}.json"
        if not model_path.exists():
            errors.append(f"Missing XGBoost model: {model_path}")
            continue
        try:
            booster = xgb.Booster()
            booster.load_model(str(model_path))
            pred = booster.predict(dmat)[0]
            if not _is_finite_number(pred):
                errors.append(f"XGBoost {ep}: non-finite prediction: {pred}")
        except Exception as e:
            errors.append(f"XGBoost {ep}: load/predict failed: {type(e).__name__}: {e}")

    return (0 if not errors else 1), errors


def _smoke_zinc_finetuned(smiles: str, properties: List[str]) -> Tuple[int, List[str]]:
    import xgboost as xgb

    up = _load_unified_pipeline()
    feat, meta = up.extract_zinc_features(smiles)
    if feat is None:
        return 1, [f"ZINC feature extraction failed: {meta}"]

    X = np.asarray(feat, dtype=np.float32).reshape(1, -1)
    dmat = xgb.DMatrix(X)

    errors: List[str] = []
    models_dir = Path(__file__).resolve().parent / "models" / "zinc250k_finetuned"

    for prop in properties:
        model_path = models_dir / f"xgboost_{prop}_finetuned.pkl"
        if not model_path.exists():
            errors.append(f"Missing ZINC finetuned model: {model_path}")
            continue
        try:
            with open(model_path, "rb") as f:
                model = pickle.load(f)
            pred = model.predict(dmat)[0]
            if not _is_finite_number(pred):
                errors.append(f"ZINC {prop}: non-finite prediction: {pred}")
        except Exception as e:
            errors.append(f"ZINC {prop}: load/predict failed: {type(e).__name__}: {e}")

    return (0 if not errors else 1), errors


def main() -> int:
    parser = argparse.ArgumentParser(description="Smoke test trained models")
    parser.add_argument(
        "--smiles",
        type=str,
        default="CC(=O)Oc1ccccc1C(=O)O",  # Aspirin
        help="SMILES string to test",
    )
    args = parser.parse_args()

    up = _load_unified_pipeline()
    endpoints = list(up.TOX21_ENDPOINTS)
    zinc_props = list(up.ZINC_PROPERTIES)

    failures: List[str] = []

    code, errs = _smoke_tox21_lightgbm(args.smiles, endpoints)
    failures.extend(errs)

    code, errs = _smoke_tox21_xgboost(args.smiles, endpoints)
    failures.extend(errs)

    code, errs = _smoke_zinc_finetuned(args.smiles, zinc_props)
    failures.extend(errs)

    if failures:
        print("\n[FAIL] Some models failed the smoke test:\n")
        for msg in failures:
            print(f"- {msg}")
        print("\nIf the failures are only missing files, retrain may be required.")
        return 1

    print("\n[PASS] All model artifacts loaded and predicted successfully.")
    print(f"SMILES tested: {args.smiles}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
