"""
CodeCure - Complete 5-Model Drug Toxicity Pipeline
===================================================
Models trained and compared:
  1) XGBoost          (gradient boosted trees)
  2) LightGBM         (gradient boosted trees)
  3) ChemBERTa        (transformer fine-tuned on SMILES)
  4) D-MPNN / GNN     (ChemProp message-passing neural network)
  5) SHAP             (explainability layer on XGBoost)

All models are evaluated on the held-out test set.
Final output: comparison table + SHAP plots + recommendation.
"""

import sys, os, json, tempfile, warnings, logging, pickle

# Fix Windows console encoding for Unicode (Lightning tips use emoji)
if sys.stdout.encoding != 'utf-8':
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')
import pandas as pd
import numpy as np
from pathlib import Path

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.WARNING)
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# ── paths ────────────────────────────────────────────────────────────────────
BASE     = Path(__file__).parent
PROC     = BASE / "data" / "processed"
MODELS   = BASE / "models"
XAI_DIR  = PROC / "xai_outputs"
XAI_DIR.mkdir(parents=True, exist_ok=True)

ENDPOINTS = [
    "NR-AR", "NR-AhR", "NR-AR-LBD", "NR-ER", "NR-ER-LBD",
    "NR-PPAR-gamma", "SR-ARE", "SR-ATAD5", "SR-HSE", "SR-MMP",
    "SR-p53", "NR-Aromatase",
]

# ── helpers ──────────────────────────────────────────────────────────────────
def load_features(split):
    arrays = []
    for f in ["ecfp4", "maccs", "rdkit_desc"]:
        p = PROC / f"{f}_{split}.npy"
        if p.exists():
            arrays.append(np.load(p).astype(np.float32))
    for f in ["logp", "qed", "sas"]:
        p = PROC / f"{f}_{split}.npy"
        if p.exists():
            a = np.load(p).astype(np.float32)
            if a.ndim == 1:
                a = a.reshape(-1, 1)
            arrays.append(a)
    return np.hstack(arrays) if arrays else None


def labels_and_mask(df, ep):
    raw = df[ep].fillna(-1).values
    mask = raw != -1
    y = (raw == 1).astype(int)
    return y, mask


def metrics(y_true, y_prob, thr=0.5):
    from sklearn.metrics import (roc_auc_score, average_precision_score,
                                 matthews_corrcoef, accuracy_score,
                                 confusion_matrix)
    if len(np.unique(y_true)) < 2:
        return dict(auc=np.nan, pr_auc=np.nan, mcc=np.nan, acc=np.nan,
                    sens=np.nan, spec=np.nan)
    yp = (y_prob >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, yp, labels=[0, 1]).ravel()
    return dict(
        auc=roc_auc_score(y_true, y_prob),
        pr_auc=average_precision_score(y_true, y_prob),
        mcc=matthews_corrcoef(y_true, yp),
        acc=accuracy_score(y_true, yp),
        sens=tp / (tp + fn) if (tp + fn) else 0.0,
        spec=tn / (tn + fp) if (tn + fp) else 0.0,
    )


# ─────────────────────────────────────────────────────────────────────────────
# MODEL 1 : XGBoost
# ─────────────────────────────────────────────────────────────────────────────
def train_xgboost(Xtr, ytr, Xte, yte):
    import xgboost as xgb
    np_, nn_ = (ytr == 1).sum(), (ytr == 0).sum()
    if np_ == 0 or nn_ == 0:
        return None, {}
    m = xgb.XGBClassifier(
        max_depth=6, learning_rate=0.1, n_estimators=200,
        scale_pos_weight=nn_ / np_, tree_method="hist",
        eval_metric="logloss", random_state=42, verbosity=0,
    )
    m.fit(Xtr, ytr, verbose=False)
    return m, metrics(yte, m.predict_proba(Xte)[:, 1])


# ─────────────────────────────────────────────────────────────────────────────
# MODEL 2 : LightGBM
# ─────────────────────────────────────────────────────────────────────────────
def train_lightgbm(Xtr, ytr, Xte, yte):
    import lightgbm as lgb
    if (ytr == 1).sum() == 0 or (ytr == 0).sum() == 0:
        return None, {}
    m = lgb.LGBMClassifier(
        num_leaves=63, learning_rate=0.05, n_estimators=200,
        is_unbalanced=True, random_state=42, verbose=-1,
    )
    m.fit(Xtr, ytr)
    return m, metrics(yte, m.predict_proba(Xte)[:, 1])


# ─────────────────────────────────────────────────────────────────────────────
# MODEL 3 : ChemBERTa (Transformer)
# ─────────────────────────────────────────────────────────────────────────────
def train_chemberta(train_df, test_df, endpoint):
    import torch
    import torch.nn as nn
    from transformers import (AutoTokenizer,
                              AutoModelForSequenceClassification,
                              Trainer, TrainingArguments)
    from datasets import Dataset as HFDataset

    # ── filter & sub-sample for tractable CPU training ────────────────────
    tr = train_df[train_df[endpoint].notna()].copy()
    te = test_df[test_df[endpoint].notna()].copy()
    if len(tr) > 2000:
        tr = tr.sample(2000, random_state=42)
    if len(te) > 500:
        te = te.sample(500, random_state=42)

    tr[endpoint] = tr[endpoint].astype(int)
    te[endpoint] = te[endpoint].astype(int)

    tokenizer = AutoTokenizer.from_pretrained("DeepChem/ChemBERTa-77M-MLM")
    model = AutoModelForSequenceClassification.from_pretrained(
        "DeepChem/ChemBERTa-77M-MLM", num_labels=2,
        ignore_mismatched_sizes=True,
        problem_type="single_label_classification",
    )

    def tok(batch):
        return tokenizer(batch["smiles"], padding="max_length",
                         truncation=True, max_length=128)

    cols_to_remove_tr = ["smiles"]
    cols_to_remove_te = ["smiles"]
    ds_tr = HFDataset.from_pandas(tr[["smiles", endpoint]].reset_index(drop=True))
    ds_te = HFDataset.from_pandas(te[["smiles", endpoint]].reset_index(drop=True))

    ds_tr = ds_tr.rename_column(endpoint, "labels")
    ds_te = ds_te.rename_column(endpoint, "labels")

    ds_tr = ds_tr.map(tok, batched=True).remove_columns(cols_to_remove_tr)
    ds_te = ds_te.map(tok, batched=True).remove_columns(cols_to_remove_te)

    ds_tr.set_format("torch", columns=["input_ids", "attention_mask", "labels"])
    ds_te.set_format("torch", columns=["input_ids", "attention_mask", "labels"])

    # subclass Trainer to cast labels to long
    class _Trainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, **kw):
            inputs["labels"] = inputs["labels"].long()
            return super().compute_loss(model, inputs, return_outputs, **kw)

    args = TrainingArguments(
        output_dir=str(MODELS / "chemberta_tmp"),
        num_train_epochs=3,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=32,
        logging_steps=9999,       # suppress logs
        save_strategy="no",
        report_to="none",
        disable_tqdm=True,
    )
    trainer = _Trainer(model=model, args=args, train_dataset=ds_tr)
    trainer.train()

    # predict
    preds = trainer.predict(ds_te)
    probs = torch.softmax(torch.tensor(preds.predictions), dim=-1)[:, 1].numpy()
    y_true = np.array(ds_te["labels"])
    return metrics(y_true, probs)


# ─────────────────────────────────────────────────────────────────────────────
# MODEL 4 : D-MPNN  (ChemProp v2)
# ─────────────────────────────────────────────────────────────────────────────
def train_dmpnn(train_df, test_df, endpoint):
    import torch
    import lightning as pl
    from chemprop.data import (MoleculeDatapoint, MoleculeDataset,
                               build_dataloader)
    from chemprop.models import MPNN
    from chemprop.nn import (BondMessagePassing, BinaryClassificationFFN,
                             MeanAggregation)

    # ── prepare data ──────────────────────────────────────────────────────
    from rdkit import Chem

    tr = train_df[train_df[endpoint].notna()].copy()
    te = test_df[test_df[endpoint].notna()].copy()
    if len(tr) > 2000:
        tr = tr.sample(2000, random_state=42)

    # ChemProp v2 requires Chem.Mol objects, not SMILES strings
    def make_datapoints(df, ep):
        pts = []
        for smi, y in zip(df["smiles"], df[ep]):
            mol = Chem.MolFromSmiles(str(smi))
            if mol is not None:
                pts.append(MoleculeDatapoint(mol, [float(y)]))
        return pts

    tr_pts = make_datapoints(tr, endpoint)
    te_pts = make_datapoints(te, endpoint)

    ds_tr = MoleculeDataset(tr_pts)
    ds_te = MoleculeDataset(te_pts)

    dl_tr = build_dataloader(ds_tr, shuffle=True, batch_size=64)
    dl_te = build_dataloader(ds_te, shuffle=False, batch_size=64)

    # ── build model ───────────────────────────────────────────────────────
    mp  = BondMessagePassing()
    agg = MeanAggregation()
    ffn = BinaryClassificationFFN(input_dim=mp.output_dim)
    mpnn = MPNN(message_passing=mp, agg=agg, predictor=ffn)

    trainer = pl.Trainer(
        max_epochs=5,
        accelerator="cpu",
        enable_progress_bar=False,
        enable_model_summary=False,
        logger=False,
    )
    trainer.fit(mpnn, dl_tr)

    # ── predict ───────────────────────────────────────────────────────────
    preds_raw = trainer.predict(mpnn, dl_te)
    probs = torch.cat(preds_raw).squeeze(-1).numpy()
    
    # Calculate true labels matching successfully parsed molecules
    valid_y = []
    for smi, y in zip(te["smiles"], te[endpoint]):
        if Chem.MolFromSmiles(str(smi)) is not None:
            valid_y.append(y)
    y_true = np.array(valid_y).astype(int)

    # D-MPNN BinaryClassificationFFN may output logits; apply sigmoid
    if probs.min() < 0 or probs.max() > 1:
        probs = 1 / (1 + np.exp(-probs))
    return metrics(y_true, probs)


# ─────────────────────────────────────────────────────────────────────────────
# MODEL 5 : SHAP  (XAI on XGBoost)
# ─────────────────────────────────────────────────────────────────────────────
def run_shap(model, Xte, endpoint):
    import shap, matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    idx = np.random.RandomState(42).choice(
        Xte.shape[0], min(200, Xte.shape[0]), replace=False)
    X = Xte[idx]

    explainer = shap.TreeExplainer(model)
    sv = explainer.shap_values(X)

    names = (
        [f"ECFP4_{i}" for i in range(2048)]
        + [f"MACCS_{i}" for i in range(167)]
        + [f"RDKit_{i}" for i in range(28)]
        + ["LogP", "QED", "SAS"]
    )
    if len(names) != X.shape[1]:
        names = [f"F{i}" for i in range(X.shape[1])]

    plt.figure(figsize=(10, 8))
    shap.summary_plot(sv, X, feature_names=names, show=False, max_display=20)
    out = XAI_DIR / f"shap_{endpoint}.png"
    plt.savefig(str(out), bbox_inches="tight", dpi=150)
    plt.close()
    return str(out)


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────
def main():
    print("=" * 100)
    print(" CODECURE -- COMPLETE 5-MODEL DRUG TOXICITY PIPELINE")
    print("=" * 100)

    train_df = pd.read_csv(PROC / "train.csv")
    test_df  = pd.read_csv(PROC / "test.csv")
    X_tr = load_features("train")
    X_te = load_features("test")

    print(f"  Train: {len(train_df)}  |  Test: {len(test_df)}")
    print(f"  Feature dims: {X_tr.shape[1]}")
    print()

    rows = []
    shap_paths = []

    for i, ep in enumerate(ENDPOINTS, 1):
        print(f"[{i:2d}/12] {ep}")
        y_tr, m_tr = labels_and_mask(train_df, ep)
        y_te, m_te = labels_and_mask(test_df, ep)
        Xtr, ytr = X_tr[m_tr], y_tr[m_tr]
        Xte, yte = X_te[m_te], y_te[m_te]

        # 1  XGBoost
        print("        XGBoost ...", end=" ", flush=True)
        xgb_model, xgb_m = train_xgboost(Xtr, ytr, Xte, yte)
        print(f"AUC={xgb_m.get('auc', 0):.3f}")

        # 2  LightGBM
        print("        LightGBM ...", end=" ", flush=True)
        lgb_model, lgb_m = train_lightgbm(Xtr, ytr, Xte, yte)
        print(f"AUC={lgb_m.get('auc', 0):.3f}")

        # 3  ChemBERTa
        print("        ChemBERTa ...", end=" ", flush=True)
        try:
            cb_m = train_chemberta(train_df, test_df, ep)
            print(f"AUC={cb_m.get('auc', 0):.3f}")
        except Exception as e:
            print(f"FAILED ({e})")
            cb_m = dict(auc=np.nan, pr_auc=np.nan, mcc=np.nan,
                        acc=np.nan, sens=np.nan, spec=np.nan)

        # 4  D-MPNN
        print("        D-MPNN ...", end=" ", flush=True)
        try:
            gnn_m = train_dmpnn(train_df, test_df, ep)
            print(f"AUC={gnn_m.get('auc', 0):.3f}")
        except Exception as e:
            print(f"FAILED ({e})")
            gnn_m = dict(auc=np.nan, pr_auc=np.nan, mcc=np.nan,
                         acc=np.nan, sens=np.nan, spec=np.nan)

        # 5  SHAP (on XGBoost)
        if xgb_model is not None:
            print("        SHAP ...", end=" ", flush=True)
            sp = run_shap(xgb_model, Xte, ep)
            shap_paths.append(sp)
            print("done")

        rows.append(dict(
            Endpoint=ep,
            XGB_AUC=xgb_m.get("auc"), XGB_MCC=xgb_m.get("mcc"),
            XGB_Acc=xgb_m.get("acc"), XGB_Sens=xgb_m.get("sens"),
            LGB_AUC=lgb_m.get("auc"), LGB_MCC=lgb_m.get("mcc"),
            LGB_Acc=lgb_m.get("acc"), LGB_Sens=lgb_m.get("sens"),
            CB_AUC=cb_m.get("auc"),   CB_MCC=cb_m.get("mcc"),
            CB_Acc=cb_m.get("acc"),    CB_Sens=cb_m.get("sens"),
            GNN_AUC=gnn_m.get("auc"), GNN_MCC=gnn_m.get("mcc"),
            GNN_Acc=gnn_m.get("acc"),  GNN_Sens=gnn_m.get("sens"),
        ))

    # ── build comparison dataframe ────────────────────────────────────────
    df = pd.DataFrame(rows)
    num_cols = [c for c in df.columns if c != "Endpoint"]
    avg = {c: df[c].mean() for c in num_cols}
    avg["Endpoint"] = "AVERAGE"
    df = pd.concat([df, pd.DataFrame([avg])], ignore_index=True)

    csv_path = BASE / "master_5model_comparison.csv"
    df.to_csv(csv_path, index=False, float_format="%.4f")

    # ── print table ──────────────────────────────────────────────────────
    print()
    print("=" * 110)
    print(" COMPARISON TABLE  --  Test-Set AUC-ROC (MCC)")
    print("=" * 110)
    hdr = (f"{'Endpoint':<18}"
           f"{'XGBoost':>14}{'LightGBM':>14}"
           f"{'ChemBERTa':>14}{'D-MPNN':>14}")
    print(hdr)
    print("-" * 110)

    for _, r in df.iterrows():
        def _f(a, m):
            if np.isnan(a):
                return "   N/A   "
            return f"{a:.3f}({m:+.2f})"
        line = f"{r['Endpoint']:<18}"
        line += f"{_f(r['XGB_AUC'], r['XGB_MCC']):>14}"
        line += f"{_f(r['LGB_AUC'], r['LGB_MCC']):>14}"
        line += f"{_f(r['CB_AUC'],  r['CB_MCC']):>14}"
        line += f"{_f(r['GNN_AUC'], r['GNN_MCC']):>14}"
        if r["Endpoint"] == "AVERAGE":
            print("-" * 110)
        print(line)
    print("=" * 110)

    # ── recommendation ───────────────────────────────────────────────────
    avg_row = df[df["Endpoint"] == "AVERAGE"].iloc[0]
    model_aucs = {
        "XGBoost":   avg_row["XGB_AUC"],
        "LightGBM":  avg_row["LGB_AUC"],
        "ChemBERTa": avg_row["CB_AUC"],
        "D-MPNN":    avg_row["GNN_AUC"],
    }
    best = max(model_aucs, key=lambda k: model_aucs[k] if not np.isnan(model_aucs[k]) else -1)

    print()
    print("RECOMMENDATION")
    print("-" * 60)
    for name, auc_val in sorted(model_aucs.items(),
                                key=lambda x: x[1] if not np.isnan(x[1]) else -1,
                                reverse=True):
        tag = " <-- BEST" if name == best else ""
        print(f"  {name:<12}  Avg AUC = {auc_val:.4f}{tag}")
    print()
    print(f"  Best overall model: {best}")
    print(f"  SHAP plots saved to: {XAI_DIR}")
    print(f"  Full CSV saved to:   {csv_path}")
    print("=" * 110)


if __name__ == "__main__":
    main()
