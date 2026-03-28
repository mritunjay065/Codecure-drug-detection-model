"""Single-SMILES toxicity report.

Generates a 12-endpoint table with:
- per-endpoint probabilities from LightGBM, XGBoost, and weighted-average ensemble
- optional ChemBERTa probabilities (if checkpoints are present)
- per-endpoint risk label + confidence (agreement + margin)
- short per-endpoint explanation snippets

Usage:
  python single_smiles_report.py "CC(=O)OC1=CC=CC=C1C(=O)O"

Batch mode (random TEST samples -> single CSV):
    python single_smiles_report.py --batch 50 --seed 123 --out predictions_test_batch.csv

If no SMILES is provided, defaults to Aspirin.
"""

from __future__ import annotations

import argparse
import logging
import sys
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Keep CLI output clean (these warnings are not actionable for normal runs).
warnings.filterwarnings(
    "ignore",
    category=DeprecationWarning,
    message=r".*Pyarrow will become a required dependency of pandas.*",
)
warnings.filterwarnings(
    "ignore",
    category=DeprecationWarning,
    message=r".*MorganGenerator.*",
)

# RDKit prints a Morgan fingerprint deprecation warning from internal utilities
# in some environments; suppress RDKit warnings for cleaner CLI reports.
try:
    from rdkit import RDLogger
    RDLogger.DisableLog("rdApp.warning")
except Exception:
    pass


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("single_smiles_report")


REPO_DIR = Path(__file__).resolve().parent
SRC_DIR = REPO_DIR / "src"
sys.path.insert(0, str(SRC_DIR))


ENDPOINTS: List[str] = [
    "NR-AR",
    "NR-AhR",
    "NR-AR-LBD",
    "NR-ER",
    "NR-ER-LBD",
    "NR-PPAR-gamma",
    "SR-ARE",
    "SR-ATAD5",
    "SR-HSE",
    "SR-MMP",
    "SR-p53",
    "NR-Aromatase",
]


def toxicity_level(probability: float) -> str:
    if probability > 0.75:
        return "highly_toxic"
    if probability > 0.5:
        return "toxic"
    if probability > 0.25:
        return "moderate"
    return "low"


def overall_risk(levels: List[str]) -> str:
    order = {"low": 0, "moderate": 1, "toxic": 2, "highly_toxic": 3}
    inv = {v: k for k, v in order.items()}
    if not levels:
        return "unknown"
    return inv[max(order.get(l, -1) for l in levels)]


def overall_risk_3level(levels: List[str]) -> str:
    """Map per-endpoint 4-level labels -> overall 3-level label (Low/Medium/High)."""
    if not levels:
        return "Unknown"
    if any(l in ("toxic", "highly_toxic") for l in levels):
        return "High"
    if any(l == "moderate" for l in levels):
        return "Medium"
    return "Low"


def _safe_float(x: object, default: float = 0.0) -> float:
    try:
        if x is None:
            return default
        v = float(x)
        if np.isnan(v):
            return default
        return v
    except Exception:
        return default


def load_ensemble_weights(path: Path) -> Dict[str, Tuple[float, float]]:
    """Return endpoint -> (w_lgb, w_xgb) using val split weights."""
    weights: Dict[str, Tuple[float, float]] = {}
    if not path.exists():
        return weights

    df = pd.read_csv(path)
    if "split" in df.columns:
        df = df[df["split"] == "val"]
    for _, row in df.iterrows():
        endpoint = str(row["endpoint"])
        w_lgb = _safe_float(row.get("w_lightgbm"), 0.5)
        w_xgb = _safe_float(row.get("w_xgboost"), 0.5)
        s = w_lgb + w_xgb
        if s <= 0:
            w_lgb, w_xgb = 0.5, 0.5
        else:
            w_lgb, w_xgb = w_lgb / s, w_xgb / s
        weights[endpoint] = (w_lgb, w_xgb)

    return weights


def load_auc_weights(path: Path) -> Dict[str, Tuple[float, float]]:
    """Return endpoint -> (w_lgb, w_xgb) from validation AUCs.

    Expects rows like:
      endpoint, model in {LightGBM, XGBoost}, split=val, auc
    """
    weights: Dict[str, Tuple[float, float]] = {}
    if not path.exists():
        return weights

    df = pd.read_csv(path)
    if not {"endpoint", "model", "split", "auc"}.issubset(set(df.columns)):
        return weights

    df = df[df["split"] == "val"]

    model_norm = {
        "lightgbm": "LightGBM",
        "lgb": "LightGBM",
        "xgboost": "XGBoost",
        "xgb": "XGBoost",
    }

    aucs: Dict[str, Dict[str, float]] = {}
    for _, row in df.iterrows():
        endpoint = str(row["endpoint"])
        model = str(row["model"])
        model_key = model_norm.get(model.lower(), model)
        auc_val = _safe_float(row.get("auc"), 0.0)
        aucs.setdefault(endpoint, {})[model_key] = auc_val

    eps = 1e-6
    for endpoint, d in aucs.items():
        auc_lgb = float(d.get("LightGBM", 0.0))
        auc_xgb = float(d.get("XGBoost", 0.0))
        s = auc_lgb + auc_xgb
        if s <= eps:
            weights[endpoint] = (0.5, 0.5)
        else:
            weights[endpoint] = (auc_lgb / s, auc_xgb / s)

    return weights


def compute_feature_vector(smiles: str) -> np.ndarray:
    from src.features import FeatureEngineering

    fe = FeatureEngineering(data_dir=str(REPO_DIR / "data"))

    ecfp4 = fe.compute_ecfp4(smiles)
    if ecfp4 is None:
        ecfp4 = np.zeros(2048, dtype=np.float32)
    else:
        ecfp4 = ecfp4.astype(np.float32)

    maccs = fe.compute_maccs(smiles)
    if maccs is None:
        maccs = np.zeros(167, dtype=np.float32)
    else:
        maccs = maccs.astype(np.float32)

    rdkit_desc = fe.compute_rdkit_descriptors(smiles)
    if rdkit_desc is None:
        rdkit_desc = np.zeros(29, dtype=np.float32)
    else:
        rdkit_desc = rdkit_desc.astype(np.float32)

    logp, qed, sas = fe.compute_logp_qed_sas(smiles)
    scalars = np.array([
        _safe_float(logp, 0.0),
        _safe_float(qed, 0.0),
        _safe_float(sas, 0.0),
    ], dtype=np.float32)

    x = np.hstack([ecfp4, maccs, rdkit_desc, scalars]).astype(np.float32)
    return x.reshape(1, -1)


def compute_physchem(smiles: str) -> Dict[str, float]:
    from rdkit import Chem
    from rdkit.Chem import Crippen, Descriptors, Lipinski

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return {}

    return {
        "MolWt": float(Descriptors.MolWt(mol)),
        "LogP": float(Crippen.MolLogP(mol)),
        "TPSA": float(Descriptors.TPSA(mol)),
        "HBD": float(Lipinski.NumHDonors(mol)),
        "HBA": float(Lipinski.NumHAcceptors(mol)),
        "RotB": float(Lipinski.NumRotatableBonds(mol)),
        "RingCount": float(Descriptors.RingCount(mol)),
    }


def get_structural_alerts(smiles: str) -> List[str]:
    from rdkit import Chem

    try:
        from rdkit.Chem import FilterCatalog
    except Exception:
        return []

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return []

    params = FilterCatalog.FilterCatalogParams()
    params.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS)
    params.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.BRENK)
    params.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.NIH)

    matcher = FilterCatalog.FilterCatalog(params)
    if not matcher.HasMatch(mol):
        return []

    out: List[str] = []
    for match in matcher.GetMatches(mol):
        try:
            # Prefer human description when available
            if hasattr(match, "GetDescription"):
                out.append(str(match.GetDescription()))
            else:
                out.append(str(match.GetProp("FilterSet_Name")))
        except Exception:
            out.append("alert")

    # De-dup while preserving order
    seen = set()
    dedup = []
    for x in out:
        if x not in seen:
            seen.add(x)
            dedup.append(x)
    return dedup


def get_functional_group_findings(smiles: str) -> List[str]:
    """Lightweight, human-readable structural findings for reporting."""
    from rdkit import Chem
    from rdkit.Chem import Descriptors

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return []

    findings: List[str] = []

    # Aromatic rings
    try:
        if int(Descriptors.NumAromaticRings(mol)) > 0:
            findings.append("Aromatic ring detected")
    except Exception:
        pass

    # Common functional groups via SMARTS
    smarts = {
        "Ester functional group present": "[CX3](=O)[OX2H0][#6]",
        "Carboxylic acid present": "C(=O)[OX2H1]",
        "Amide functional group present": "[NX3][CX3](=O)[#6]",
        "Nitro group present": "[NX3](=O)=O",
        "Halogen atom present": "[F,Cl,Br,I]",
    }

    for label, s in smarts.items():
        try:
            patt = Chem.MolFromSmarts(s)
            if patt is not None and mol.HasSubstructMatch(patt):
                findings.append(label)
        except Exception:
            continue

    # De-dup preserving order
    seen = set()
    out: List[str] = []
    for f in findings:
        if f not in seen:
            seen.add(f)
            out.append(f)
    return out


def build_human_explanation(
    ensemble_prob: float,
    physchem: Dict[str, float],
    findings: List[str],
    catalog_alerts: List[str],
) -> str:
    """Create a short, user-facing explanation string."""
    parts: List[str] = []

    logp = physchem.get("LogP")
    mw = physchem.get("MolWt")

    if logp is not None:
        if logp < 2.0:
            parts.append(f"Prediction driven by low lipophilicity (LogP={logp:.2f})")
        elif logp > 4.0:
            parts.append(f"Prediction influenced by high lipophilicity (LogP={logp:.2f})")
        else:
            parts.append(f"Prediction influenced by moderate lipophilicity (LogP={logp:.2f})")

    if mw is not None:
        if mw < 250:
            parts.append(f"and moderate molecular weight (MW={mw:.1f})")
        else:
            parts.append(f"and higher molecular weight (MW={mw:.1f})")

    if catalog_alerts:
        parts.append("with presence of filtered structural alerts")
    else:
        parts.append("and absence of major PAINS/BRENK/NIH filter alerts")

    if findings:
        parts.append(f"; structural notes: {', '.join(findings[:3])}")

    parts.append(f"; ensemble P={ensemble_prob:.3f}")
    return " ".join(parts).replace("  ", " ").strip()


def nearest_neighbors(smiles: str, reference_df: pd.DataFrame, top_k: int = 3) -> List[Dict[str, object]]:
    from rdkit import Chem
    from rdkit.Chem import AllChem, DataStructs

    qmol = Chem.MolFromSmiles(smiles)
    if qmol is None:
        return []

    # Prefer modern API (avoids deprecation warnings on recent RDKit builds).
    try:
        from rdkit.Chem import rdFingerprintGenerator
        gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    except Exception:
        try:
            gen = AllChem.GetMorganGenerator(radius=2, fpSize=2048)
        except TypeError:
            gen = AllChem.GetMorganGenerator(radius=2, nBits=2048)
    qfp = gen.GetFingerprint(qmol)

    sims: List[Dict[str, object]] = []
    for idx, smi in enumerate(reference_df["smiles"].astype(str).tolist()):
        rmol = Chem.MolFromSmiles(smi)
        if rmol is None:
            continue
        rfp = gen.GetFingerprint(rmol)
        sim = float(DataStructs.TanimotoSimilarity(qfp, rfp))
        sims.append({"idx": idx, "smiles": smi, "similarity": sim})

    sims.sort(key=lambda d: d["similarity"], reverse=True)
    return sims[:top_k]


def load_tree_models(models_dir: Path) -> Tuple[Dict[str, object], Dict[str, object]]:
    import xgboost as xgb
    import lightgbm as lgb

    xgb_models: Dict[str, object] = {}
    lgb_models: Dict[str, object] = {}

    xgb_dir = models_dir / "xgboost"
    lgb_dir = models_dir / "lightgbm"

    for endpoint in ENDPOINTS:
        xgb_path = xgb_dir / f"{endpoint}.json"
        if xgb_path.exists():
            try:
                # Load as native XGBoost Booster (JSON format)
                booster = xgb.Booster(model_file=str(xgb_path))
                xgb_models[endpoint] = booster
            except Exception as e:
                logger.warning(f"Failed to load XGBoost model for {endpoint}: {e}")

        lgb_path = lgb_dir / f"{endpoint}.txt"
        if lgb_path.exists():
            try:
                booster = lgb.Booster(model_file=str(lgb_path))
                lgb_models[endpoint] = booster
            except Exception as e:
                logger.warning(f"Failed to load LightGBM model for {endpoint}: {e}")

    return xgb_models, lgb_models


def predict_lgb_proba(booster, X: np.ndarray) -> float:
    # LightGBM Booster.predict returns probability for binary objective
    p = booster.predict(X)
    if isinstance(p, (list, tuple)):
        return float(p[0])
    p = np.asarray(p).reshape(-1)
    return float(p[0])


def predict_xgb_proba(booster, X: np.ndarray) -> float:
    """Predict probability using XGBoost Booster object."""
    import xgboost as xgb
    dmatrix = xgb.DMatrix(X)
    p = booster.predict(dmatrix)
    return float(np.asarray(p).reshape(-1)[0])


def maybe_load_chemberta(models_dir: Path):
    try:
        from src.models_chemberta import ChemBERTaTrainer
    except Exception:
        return None

    ckpt_dir = models_dir / "chemberta"
    if not ckpt_dir.exists():
        return None

    # Must have at least one checkpoint
    if not any(ckpt_dir.glob("*_best.pt")):
        return None

    try:
        return ChemBERTaTrainer(data_dir=str(REPO_DIR / "data"), models_dir=str(models_dir))
    except Exception as e:
        logger.warning(f"ChemBERTa not available: {e}")
        return None


def make_feature_names() -> List[str]:
    names: List[str] = []
    names.extend([f"ecfp4_{i}" for i in range(2048)])
    names.extend([f"maccs_{i}" for i in range(167)])
    names.extend([f"rdkit_desc_{i}" for i in range(29)])
    names.extend(["logp", "qed", "sas"])
    return names


def _best_model_overall(metrics_path: Path) -> Tuple[Optional[str], Dict[str, float]]:
    """Return (best_model_name, avg_auc_by_model) on the validation split.

    Expects columns: endpoint, model, split, auc
    """
    if not metrics_path.exists():
        return None, {}

    try:
        df = pd.read_csv(metrics_path)
    except Exception:
        return None, {}

    if not {"model", "split", "auc"}.issubset(set(df.columns)):
        return None, {}

    df = df[df["split"].astype(str).str.lower() == "val"].copy()
    if df.empty:
        return None, {}

    df["auc"] = pd.to_numeric(df["auc"], errors="coerce")
    avg = df.groupby("model")["auc"].mean().dropna().to_dict()
    if not avg:
        return None, {}

    best = max(avg.items(), key=lambda kv: kv[1])[0]
    return str(best), {str(k): float(v) for k, v in avg.items()}


def _ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_molecule_png(smiles: str, out_path: Path) -> Optional[Path]:
    try:
        from rdkit import Chem
        from rdkit.Chem import Draw
    except Exception:
        return None

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None

    try:
        img = Draw.MolToImage(mol, size=(450, 320))
        img.save(str(out_path))
        return out_path
    except Exception:
        return None


def save_endpoint_probability_plot(report_df: pd.DataFrame, out_path: Path) -> Optional[Path]:
    if report_df.empty or "Endpoint" not in report_df.columns or "Ensemble" not in report_df.columns:
        return None

    try:
        df = report_df[["Endpoint", "Ensemble", "Risk"]].copy()
        df["Ensemble"] = pd.to_numeric(df["Ensemble"], errors="coerce")
        df = df.dropna(subset=["Ensemble"]) 
        if df.empty:
            return None

        endpoints = df["Endpoint"].astype(str).tolist()
        probs = df["Ensemble"].astype(float).tolist()
        risks = df["Risk"].astype(str).tolist() if "Risk" in df.columns else ["-"] * len(df)

        color_map = {
            "low": "#2ca02c",
            "moderate": "#ff7f0e",
            "toxic": "#d62728",
            "highly_toxic": "#8b0000",
        }
        colors = [color_map.get(r, "#1f77b4") for r in risks]

        plt.figure(figsize=(12, 4.5))
        plt.bar(endpoints, probs, color=colors)
        plt.ylim(0.0, 1.0)
        plt.ylabel("Predicted probability")
        plt.title("Ensemble toxicity probabilities by endpoint")
        plt.xticks(rotation=45, ha="right")
        plt.tight_layout()
        plt.savefig(str(out_path), dpi=160, bbox_inches="tight")
        plt.close()
        return out_path
    except Exception:
        try:
            plt.close()
        except Exception:
            pass
        return None


def save_single_shap_bar_plot(model_obj, X: np.ndarray, out_path: Path, top_k: int = 15) -> Optional[Path]:
    try:
        import shap
    except Exception:
        return None

    feature_names = make_feature_names()
    try:
        explainer = shap.TreeExplainer(model_obj)
        shap_vals = explainer.shap_values(X)
        if isinstance(shap_vals, list):
            shap_vals = shap_vals[0]
        v = np.asarray(shap_vals).reshape(-1)
        if v.shape[0] != len(feature_names):
            # Fall back to index labels
            feature_names = [f"f_{i}" for i in range(v.shape[0])]

        k = int(max(1, min(int(top_k), v.shape[0])))
        idx = np.argsort(np.abs(v))[-k:][::-1]
        names = [feature_names[i] for i in idx]
        vals = [float(v[i]) for i in idx]

        plt.figure(figsize=(10, 6))
        y = np.arange(len(names))
        colors = ["#d62728" if x > 0 else "#1f77b4" for x in vals]
        plt.barh(y, vals, color=colors)
        plt.yticks(y, names)
        plt.gca().invert_yaxis()
        plt.xlabel("SHAP value (impact on model output)")
        plt.title("Top feature attributions (single sample)")
        plt.tight_layout()
        plt.savefig(str(out_path), dpi=160, bbox_inches="tight")
        plt.close()
        return out_path
    except Exception:
        try:
            plt.close()
        except Exception:
            pass
        return None


def shap_top_features(model_kind: str, model_obj, X: np.ndarray, top_k: int = 3) -> List[str]:
    try:
        import shap
    except Exception:
        return []

    feature_names = make_feature_names()

    try:
        explainer = shap.TreeExplainer(model_obj)
        shap_vals = explainer.shap_values(X)
        if isinstance(shap_vals, list):
            shap_vals = shap_vals[0]
        shap_vals = np.asarray(shap_vals).reshape(1, -1)
        v = shap_vals[0]
        top_idx = np.argsort(np.abs(v))[-top_k:][::-1]
        return [feature_names[i] for i in top_idx]
    except Exception:
        return []


def confidence_from_probs(probs: List[float], ensemble_prob: float) -> float:
    probs = [float(p) for p in probs if p is not None and not np.isnan(p)]
    if not probs:
        return 0.0

    std = float(np.std(probs))
    agreement = float(np.clip(1.0 - 2.0 * std, 0.0, 1.0))
    margin = float(np.clip(abs(float(ensemble_prob) - 0.5) * 2.0, 0.0, 1.0))
    return float(0.5 * agreement + 0.5 * margin)


def _endpoint_col(endpoint: str) -> str:
    # Keep endpoint name readable but CSV-friendly
    return f"{endpoint}_proba"


def _short_key_explanation(
    smiles: str,
    physchem: Dict[str, float],
    findings: List[str],
    top_endpoints: List[Tuple[str, float]],
) -> str:
    logp = physchem.get("LogP")
    mw = physchem.get("MolWt")
    parts: List[str] = []
    if logp is not None:
        parts.append(f"LogP={logp:.2f}")
    if mw is not None:
        parts.append(f"MW={mw:.1f}")
    if findings:
        parts.append(", ".join(findings[:2]))
    if top_endpoints:
        tops = "; ".join([f"{e}={p:.3f}" for e, p in top_endpoints[:2]])
        parts.append(f"Top: {tops}")
    text = " | ".join(parts).strip()
    # Keep it brief
    return text[:180]


def predict_one_smiles(
    smiles: str,
    X: np.ndarray,
    *,
    xgb_models: Dict[str, object],
    lgb_models: Dict[str, object],
    weights: Dict[str, Tuple[float, float]],
    models_dir: Path,
    min_tree_weight: float,
    chem_trainer,
    w_chem: float,
) -> Tuple[Dict[str, float], List[str], float]:
    """Return endpoint_probs (ensemble), endpoint_levels, overall_confidence."""
    endpoint_probs: Dict[str, float] = {}
    endpoint_levels: List[str] = []
    endpoint_confs: List[float] = []

    min_w = float(np.clip(min_tree_weight, 0.0, 0.49))

    for endpoint in ENDPOINTS:
        w_lgb, w_xgb = weights.get(endpoint, (0.5, 0.5))
        w_lgb = float(np.clip(w_lgb, min_w, 1.0 - min_w))
        w_xgb = float(np.clip(w_xgb, min_w, 1.0 - min_w))
        s = w_lgb + w_xgb
        if s > 0:
            w_lgb, w_xgb = (w_lgb / s, w_xgb / s)

        p_lgb: Optional[float] = None
        p_xgb: Optional[float] = None
        p_chem: Optional[float] = None

        if endpoint in lgb_models:
            p_lgb = predict_lgb_proba(lgb_models[endpoint], X)
        if endpoint in xgb_models:
            p_xgb = predict_xgb_proba(xgb_models[endpoint], X)

        if p_lgb is None and p_xgb is None:
            continue
        if p_lgb is None:
            p_lgb = p_xgb
        if p_xgb is None:
            p_xgb = p_lgb

        if chem_trainer is not None:
            ckpt_path = models_dir / "chemberta" / f"{endpoint}_best.pt"
            if ckpt_path.exists():
                try:
                    p = chem_trainer.predict_proba([smiles], endpoint=endpoint, batch_size=1)
                    if p is not None and len(p) > 0:
                        p_chem = float(p[0])
                except Exception:
                    p_chem = None

        if p_chem is not None and w_chem > 0:
            w_tree = 1.0 - w_chem
            p_ens = float(w_tree * (w_lgb * float(p_lgb) + w_xgb * float(p_xgb)) + w_chem * float(p_chem))
        else:
            p_ens = float(w_lgb * float(p_lgb) + w_xgb * float(p_xgb))

        endpoint_probs[endpoint] = p_ens
        lvl = toxicity_level(p_ens)
        endpoint_levels.append(lvl)

        per_endpoint_probs = [float(p_lgb), float(p_xgb)]
        if p_chem is not None:
            per_endpoint_probs.append(float(p_chem))
        endpoint_confs.append(confidence_from_probs(per_endpoint_probs, p_ens))

    overall_conf = float(np.mean(endpoint_confs)) if endpoint_confs else 0.0
    return endpoint_probs, endpoint_levels, overall_conf


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "smiles",
        nargs="?",
        default="CC(=O)OC1=CC=CC=C1C(=O)O",  # Aspirin
        help="SMILES string",
    )
    parser.add_argument(
        "--dataset",
        choices=["train", "val", "test", "raw"],
        default=None,
        help="Pick SMILES from Tox21 dataset file instead of using the positional SMILES",
    )
    parser.add_argument(
        "--row",
        type=int,
        default=0,
        help="Row index to use when selecting from --dataset",
    )
    parser.add_argument(
        "--random",
        action="store_true",
        help="Randomly sample a row from --dataset (overrides --row)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed used with --random",
    )
    parser.add_argument(
        "--batch",
        type=int,
        default=0,
        help="Batch mode: randomly sample N SMILES from TEST set and write a single CSV",
    )
    parser.add_argument(
        "--out",
        type=str,
        default="predictions_test_batch.csv",
        help="Output CSV path for --batch",
    )
    parser.add_argument("--top-k", type=int, default=3, help="Nearest neighbors to show")
    parser.add_argument("--shap", action="store_true", help="Compute per-endpoint top SHAP features (slower)")
    parser.add_argument(
        "--save-plots",
        action="store_true",
        help="Save a molecule PNG and endpoint probability bar chart to a local folder",
    )
    parser.add_argument(
        "--plots-dir",
        type=str,
        default=str(REPO_DIR / "data" / "processed" / "xai_outputs" / "single_smiles"),
        help="Output directory for --save-plots (default: data/processed/xai_outputs/single_smiles)",
    )
    parser.add_argument(
        "--save-shap-plots",
        action="store_true",
        help="When SHAP is installed, save per-endpoint SHAP bar plots for the dominant tree model",
    )
    parser.add_argument(
        "--weighting",
        choices=["auc", "tuned"],
        default="auc",
        help="How to weight LightGBM vs XGBoost in the ensemble",
    )
    parser.add_argument(
        "--min-tree-weight",
        type=float,
        default=0.1,
        help="Minimum per-tree weight to prevent collapse to 0/1",
    )
    parser.add_argument(
        "--w-chemberta",
        type=float,
        default=0.0,
        help="ChemBERTa ensemble weight (applied only when checkpoint exists)",
    )
    parser.add_argument(
        "--use-chemberta",
        action="store_true",
        help="Enable ChemBERTa inference (may download base model if not cached)",
    )
    args = parser.parse_args()

    def _load_smiles_from_dataset(dataset: str, row: int, do_random: bool, seed: int) -> str:
        if dataset == "raw":
            csv_path = REPO_DIR / "tox21.csv"
            if not csv_path.exists():
                csv_path = REPO_DIR / "data" / "tox21.csv"
        else:
            csv_path = REPO_DIR / "data" / "processed" / f"{dataset}.csv"

        if not csv_path.exists():
            raise FileNotFoundError(f"Dataset file not found: {csv_path}")

        df = pd.read_csv(csv_path)
        if "smiles" not in df.columns:
            raise ValueError(f"No 'smiles' column in {csv_path}")

        if len(df) == 0:
            raise ValueError(f"Dataset is empty: {csv_path}")

        if do_random:
            df_sample = df.sample(n=1, random_state=int(seed))
            return str(df_sample.iloc[0]["smiles"]).strip()

        idx = int(row)
        if idx < 0 or idx >= len(df):
            raise IndexError(f"Row out of range: {idx} (0..{len(df)-1})")
        return str(df.iloc[idx]["smiles"]).strip()

    if args.dataset is not None:
        smiles = _load_smiles_from_dataset(args.dataset, args.row, args.random, args.seed)
        logger.info(f"Selected SMILES from dataset={args.dataset} row={args.row}{' (random)' if args.random else ''}")
    else:
        smiles = str(args.smiles).strip()

    logger.info(f"SMILES: {smiles}")

    X = compute_feature_vector(smiles)
    if X.shape[1] != 2247:
        logger.warning(f"Unexpected feature dimension: {X.shape}")

    models_dir = REPO_DIR / "models"
    xgb_models, lgb_models = load_tree_models(models_dir)

    tuned_weights_path = REPO_DIR / "data" / "processed" / "metrics_phase3_ensemble.csv"
    auc_weights_path = REPO_DIR / "data" / "processed" / "metrics_phase3_all.csv"
    if args.weighting == "auc":
        weights = load_auc_weights(auc_weights_path)
    else:
        weights = load_ensemble_weights(tuned_weights_path)

    chem_trainer = maybe_load_chemberta(models_dir) if args.use_chemberta else None
    w_chem = float(np.clip(args.w_chemberta, 0.0, 0.95))

    # Global explanation inputs
    physchem = compute_physchem(smiles)
    findings = get_functional_group_findings(smiles)
    catalog_alerts = get_structural_alerts(smiles)

    # =====================
    # Batch mode (TEST only)
    # =====================
    if int(args.batch) and int(args.batch) > 0:
        test_csv = REPO_DIR / "data" / "processed" / "test.csv"
        if not test_csv.exists():
            logger.error(f"TEST split not found: {test_csv}")
            return 2

        test_df = pd.read_csv(test_csv)
        if "smiles" not in test_df.columns:
            logger.error(f"No smiles column in: {test_csv}")
            return 2

        n = int(args.batch)
        if n <= 0:
            logger.error("--batch must be > 0")
            return 2
        if n > len(test_df):
            n = len(test_df)

        sample_df = test_df.sample(n=n, random_state=int(args.seed))

        out_rows: List[Dict[str, object]] = []
        for i, smi in enumerate(sample_df["smiles"].astype(str).tolist()):
            smi = smi.strip()
            if not smi:
                continue

            X_i = compute_feature_vector(smi)
            phys_i = compute_physchem(smi)
            find_i = get_functional_group_findings(smi)
            # keep FilterCatalog hits out of the short explanation by default

            probs, levels_i, conf_i = predict_one_smiles(
                smi,
                X_i,
                xgb_models=xgb_models,
                lgb_models=lgb_models,
                weights=weights,
                models_dir=models_dir,
                min_tree_weight=float(args.min_tree_weight),
                chem_trainer=chem_trainer,
                w_chem=w_chem,
            )

            # Top endpoints by probability
            top_eps = sorted(probs.items(), key=lambda kv: kv[1], reverse=True)[:3]
            key_exp = _short_key_explanation(smi, phys_i, find_i, top_eps)

            row: Dict[str, object] = {
                "smiles": smi,
                "overall_risk": overall_risk_3level(levels_i),
                "confidence": float(conf_i),
                "explanation": key_exp,
            }
            for ep in ENDPOINTS:
                row[_endpoint_col(ep)] = float(probs.get(ep, np.nan))

            out_rows.append(row)

            if (i + 1) % 10 == 0:
                logger.info(f"Batch progress: {i + 1}/{len(sample_df)}")

        out_df = pd.DataFrame(out_rows)
        out_path = Path(args.out)
        out_df.to_csv(out_path, index=False)
        logger.info(f"Wrote batch predictions CSV: {out_path} ({len(out_df)} rows)")
        return 0

    rows: List[Dict[str, object]] = []
    levels: List[str] = []

    metrics_phase3 = REPO_DIR / "data" / "processed" / "metrics_phase3.csv"
    best_model, avg_auc_by_model = _best_model_overall(metrics_phase3)

    for endpoint in ENDPOINTS:
        w_lgb, w_xgb = weights.get(endpoint, (0.5, 0.5))

        # Prevent overly aggressive dominance (fixes ensemble=0 even when XGB!=0)
        min_w = float(np.clip(args.min_tree_weight, 0.0, 0.49))
        w_lgb = float(np.clip(w_lgb, min_w, 1.0 - min_w))
        w_xgb = float(np.clip(w_xgb, min_w, 1.0 - min_w))
        s = w_lgb + w_xgb
        if s > 0:
            w_lgb, w_xgb = (w_lgb / s, w_xgb / s)

        p_lgb: Optional[float] = None
        p_xgb: Optional[float] = None
        p_chem: Optional[float] = None

        if endpoint in lgb_models:
            p_lgb = predict_lgb_proba(lgb_models[endpoint], X)
        if endpoint in xgb_models:
            p_xgb = predict_xgb_proba(xgb_models[endpoint], X)

        if p_lgb is None and p_xgb is None:
            continue

        if p_lgb is None:
            p_lgb = p_xgb
        if p_xgb is None:
            p_xgb = p_lgb

        # Optional ChemBERTa (only if checkpoint exists for this endpoint)
        if chem_trainer is not None:
            ckpt_path = models_dir / "chemberta" / f"{endpoint}_best.pt"
            if ckpt_path.exists():
                try:
                    p = chem_trainer.predict_proba([smiles], endpoint=endpoint, batch_size=1)
                    if p is not None and len(p) > 0:
                        p_chem = float(p[0])
                except Exception:
                    p_chem = None

        # Final ensemble
        if p_chem is not None and w_chem > 0:
            w_tree = 1.0 - w_chem
            p_ens = float(w_tree * (w_lgb * float(p_lgb) + w_xgb * float(p_xgb)) + w_chem * float(p_chem))
        else:
            p_ens = float(w_lgb * float(p_lgb) + w_xgb * float(p_xgb))

        per_endpoint_probs = [p_lgb, p_xgb]
        if p_chem is not None:
            per_endpoint_probs.append(p_chem)

        conf = confidence_from_probs(per_endpoint_probs, p_ens)
        lvl = toxicity_level(p_ens)
        levels.append(lvl)

        dominant = "lightgbm" if w_lgb >= w_xgb else "xgboost"
        top_feats: List[str] = []
        if args.shap:
            if dominant == "lightgbm" and endpoint in lgb_models:
                top_feats = shap_top_features("lightgbm", lgb_models[endpoint], X, top_k=3)
            elif dominant == "xgboost" and endpoint in xgb_models:
                top_feats = shap_top_features("xgboost", xgb_models[endpoint], X, top_k=3)

        explanation = build_human_explanation(p_ens, physchem, findings, catalog_alerts)
        explanation += f" | weights: w_lgb={w_lgb:.2f}, w_xgb={w_xgb:.2f}"
        if p_chem is not None and w_chem > 0:
            explanation += f", w_chemberta={w_chem:.2f}"
        explanation += f" | dominant={dominant}"
        if top_feats:
            explanation += f" | top_features={top_feats}"

        row: Dict[str, object] = {
            "Endpoint": endpoint,
            "LGB": float(p_lgb),
            "XGB": float(p_xgb),
            "Ensemble": float(p_ens),
            "ChemBERTa": (float(p_chem) if p_chem is not None else np.nan),
            "Risk": lvl,
            "Confidence": float(conf),
            "Explanation": explanation,
        }
        rows.append(row)

    report_df = pd.DataFrame(rows)

    # Pretty formatting
    def _fmt_prob(x: object) -> str:
        try:
            if x is None:
                return "-"
            v = float(x)
            if np.isnan(v):
                return "-"
            return f"{v:.4f}"
        except Exception:
            return "-"

    if not report_df.empty:
        for col in ["LGB", "XGB", "Ensemble", "ChemBERTa", "Confidence"]:
            if col in report_df.columns:
                report_df[col] = report_df[col].map(_fmt_prob)

    overall = overall_risk(levels)

    print("\n" + "=" * 88)
    print("CODECURE: Single-SMILES Toxicity Report")
    print("=" * 88)
    print(f"SMILES: {smiles}\n")

    if report_df.empty:
        print("No predictions available (models missing).")
        return 2

    print(report_df.to_string(index=False))

    # Overall summary
    try:
        ens_probs = pd.to_numeric(pd.Series([r.get("Ensemble", "-") for r in rows]), errors="coerce")
        avg_prob = float(np.nanmean(ens_probs.values))
    except Exception:
        avg_prob = float("nan")

    try:
        confs = pd.to_numeric(pd.Series([r.get("Confidence", "-") for r in rows]), errors="coerce")
        avg_conf = float(np.nanmean(confs.values))
    except Exception:
        avg_conf = float("nan")

    print("\n" + "-" * 88)
    print(f"Overall risk: {overall}")
    if not np.isnan(avg_prob):
        print(f"Average ensemble probability: {avg_prob:.3f}")
    if not np.isnan(avg_conf):
        print(f"Average confidence: {avg_conf:.3f}")

    # Explanations: alerts, physchem, neighbors
    alerts = catalog_alerts

    print("\n" + "-" * 88)
    print("Structural alerts:")
    structural_lines: List[str] = []
    structural_lines.extend(findings)
    structural_lines.extend([f"Filter hit: {a}" for a in alerts])

    if structural_lines:
        for a in structural_lines:
            print(f"- {a}")
    else:
        print("- none")

    print("\nPhysChem:")
    if physchem:
        for k, v in physchem.items():
            print(f"- {k}: {v:.3f}")
    else:
        print("- unavailable")

    # Nearest neighbors: use TEST set by default (or the selected dataset)
    nn_dataset = args.dataset or "test"
    if nn_dataset == "raw":
        nn_csv = REPO_DIR / "tox21.csv"
        if not nn_csv.exists():
            nn_csv = REPO_DIR / "data" / "tox21.csv"
    else:
        nn_csv = REPO_DIR / "data" / "processed" / f"{nn_dataset}.csv"

    if nn_csv.exists():
        nn_df = pd.read_csv(nn_csv)
        if "smiles" in nn_df.columns:
            nn = nearest_neighbors(smiles, nn_df, top_k=args.top_k)
            print(f"\nNearest neighbors ({nn_dataset} set, Tanimoto on ECFP4):")
            for n in nn:
                print(f"- sim={n['similarity']:.3f} smiles={n['smiles']}")

    # =====================
    # FINAL MODEL/XAI SUMMARY
    # =====================
    print("\n" + "-" * 88)
    print("FINAL SUMMARY")

    if best_model is not None and avg_auc_by_model:
        auc_bits = ", ".join([f"{k}={v:.4f}" for k, v in sorted(avg_auc_by_model.items())])
        print(f"Best tree model (VAL avg AUC): {best_model} ({auc_bits})")
    else:
        print("Best tree model (VAL avg AUC): unavailable (missing data/processed/metrics_phase3.csv)")

    # Top endpoints for this SMILES (by ensemble probability)
    try:
        probs_numeric = report_df[["Endpoint", "Ensemble", "Risk"]].copy()
        probs_numeric["Ensemble"] = pd.to_numeric(probs_numeric["Ensemble"], errors="coerce")
        probs_numeric = probs_numeric.dropna(subset=["Ensemble"]).sort_values("Ensemble", ascending=False)
        top_eps = probs_numeric.head(3)
        if len(top_eps) > 0:
            tops = "; ".join([
                f"{r.Endpoint}={float(r.Ensemble):.3f} ({r.Risk})" for r in top_eps.itertuples(index=False)
            ])
            print(f"Top risky endpoints (this SMILES): {tops}")
    except Exception:
        pass

    if catalog_alerts:
        print(f"Structural alerts (filters): {len(catalog_alerts)} hit(s)")
    else:
        print("Structural alerts (filters): none")

    # =====================
    # Optional plot saving
    # =====================
    plots_dir = Path(args.plots_dir)
    saved: List[Path] = []
    if args.save_plots:
        _ensure_dir(plots_dir)

        mol_png = save_molecule_png(smiles, plots_dir / "molecule.png")
        if mol_png is not None:
            saved.append(mol_png)

        prob_png = save_endpoint_probability_plot(report_df, plots_dir / "endpoint_probabilities.png")
        if prob_png is not None:
            saved.append(prob_png)

        # Optional SHAP bar plots per endpoint for the dominant model
        if args.save_shap_plots:
            for r in rows:
                endpoint = str(r.get("Endpoint"))
                # Determine dominance from weights text (already in Explanation)
                # Recompute quickly here using weights.
                w_lgb, w_xgb = weights.get(endpoint, (0.5, 0.5))
                dominant = "lightgbm" if float(w_lgb) >= float(w_xgb) else "xgboost"
                if dominant == "lightgbm" and endpoint in lgb_models:
                    out = plots_dir / f"shap_bar_lgb_{endpoint}.png"
                    p = save_single_shap_bar_plot(lgb_models[endpoint], X, out, top_k=15)
                    if p is not None:
                        saved.append(p)
                elif dominant == "xgboost" and endpoint in xgb_models:
                    out = plots_dir / f"shap_bar_xgb_{endpoint}.png"
                    p = save_single_shap_bar_plot(xgb_models[endpoint], X, out, top_k=15)
                    if p is not None:
                        saved.append(p)

        if saved:
            print("\nSaved images:")
            for p in saved:
                print(f"- {p}")
            print(f"Open folder: {plots_dir}")
        else:
            print(f"\nNo images saved (plots requested but dependencies/inputs missing). Folder: {plots_dir}")

    # Helpful pointer to existing pipeline-generated XAI images
    existing_xai_dir = REPO_DIR / "data" / "processed" / "xai_outputs"
    if existing_xai_dir.exists():
        print("\nExisting XAI/SHAP images (from Phase 4 scripts):")
        print(f"- {existing_xai_dir}")

    print("\n" + "=" * 88)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
