#!/usr/bin/env python
"""Train + evaluate a multi-task ChemBERTa model on Tox21 (12 endpoints).

Goals:
- Fair evaluation: same Tox21 train/val/test split as tree models.
- Scientifically correct: handle missing labels by masking loss/metrics.
- No forced downloads: uses HuggingFace cache only (local_files_only=True).

Outputs:
- models/chemberta_multitask/best.pt
- data/processed/metrics_chemberta_multitask.csv

Example:
  c:/.../python.exe train_eval_chemberta_multitask.py --epochs 1
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from transformers import AutoTokenizer, AutoModel


REPO_DIR = Path(__file__).resolve().parent
DATA_DIR = REPO_DIR / "data" / "processed"
MODELS_DIR = REPO_DIR / "models" / "chemberta_multitask"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

ENDPOINTS: List[str] = [
    "NR-AR", "NR-AhR", "NR-AR-LBD", "NR-ER", "NR-ER-LBD",
    "NR-PPAR-gamma", "SR-ARE", "SR-ATAD5", "SR-HSE", "SR-MMP",
    "SR-p53", "NR-Aromatase",
]


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def _safe_roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Compute ROC-AUC; return nan if undefined."""
    try:
        from sklearn.metrics import roc_auc_score

        # roc_auc_score errors if only one class present
        if len(np.unique(y_true)) < 2:
            return float("nan")
        return float(roc_auc_score(y_true, y_score))
    except Exception:
        return float("nan")


def _binary_metrics(y_true: np.ndarray, y_score: np.ndarray, threshold: float = 0.5) -> Dict[str, float]:
    try:
        from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, matthews_corrcoef, confusion_matrix

        y_pred = (y_score >= threshold).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else float("nan")
        return {
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "f1": float(f1_score(y_true, y_pred, zero_division=0)),
            "precision": float(precision_score(y_true, y_pred, zero_division=0)),
            "recall": float(recall_score(y_true, y_pred, zero_division=0)),
            "specificity": specificity,
            "mcc": float(matthews_corrcoef(y_true, y_pred)) if len(np.unique(y_true)) > 1 else float("nan"),
        }
    except Exception:
        return {"accuracy": float("nan"), "f1": float("nan"), "precision": float("nan"), "recall": float("nan"), "specificity": float("nan"), "mcc": float("nan")}


def _safe_pr_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Compute PR-AUC; return nan if undefined."""
    try:
        from sklearn.metrics import average_precision_score

        if len(np.unique(y_true)) < 2:
            return float("nan")
        return float(average_precision_score(y_true, y_score))
    except Exception:
        return float("nan")


@dataclass
class Batch:
    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    labels: torch.Tensor
    label_mask: torch.Tensor


class Tox21MultiTaskDataset(Dataset):
    def __init__(
        self,
        df: pd.DataFrame,
        tokenizer,
        max_length: int = 128,
    ) -> None:
        self.smiles = df["smiles"].astype(str).tolist()
        labels = df[ENDPOINTS].to_numpy(dtype=np.float32, copy=True)
        label_mask = ~np.isnan(labels)
        labels = np.nan_to_num(labels, nan=0.0)

        self.labels = labels
        self.label_mask = label_mask.astype(np.float32)
        self.tokenizer = tokenizer
        self.max_length = int(max_length)

    def __len__(self) -> int:
        return len(self.smiles)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        enc = self.tokenizer(
            self.smiles[idx],
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        return {
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "labels": torch.tensor(self.labels[idx], dtype=torch.float32),
            "label_mask": torch.tensor(self.label_mask[idx], dtype=torch.float32),
        }


class ChemBERTaMultiTask(nn.Module):
    def __init__(self, pretrained: str, num_tasks: int, dropout: float = 0.2) -> None:
        super().__init__()
        self.encoder = AutoModel.from_pretrained(pretrained, local_files_only=True)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(self.encoder.config.hidden_size, num_tasks)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask, return_dict=True)
        cls = out.last_hidden_state[:, 0, :]
        cls = self.dropout(cls)
        return self.head(cls)


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> Tuple[pd.DataFrame, Dict[str, float]]:
    model.eval()
    all_logits: List[np.ndarray] = []
    all_labels: List[np.ndarray] = []
    all_masks: List[np.ndarray] = []

    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            logits = model(input_ids, attention_mask)
            all_logits.append(logits.detach().cpu().numpy())
            all_labels.append(batch["labels"].numpy())
            all_masks.append(batch["label_mask"].numpy())

    logits = np.concatenate(all_logits, axis=0)
    labels = np.concatenate(all_labels, axis=0)
    masks = np.concatenate(all_masks, axis=0).astype(bool)
    probs = _sigmoid(logits)

    rows = []
    for j, ep in enumerate(ENDPOINTS):
        m = masks[:, j]
        y_true = labels[m, j].astype(int)
        y_score = probs[m, j]
        auc = _safe_roc_auc(y_true, y_score)
        pr_auc = _safe_pr_auc(y_true, y_score)
        m2 = _binary_metrics(y_true, y_score)
        rows.append({
            "endpoint": ep,
            "n": int(m.sum()),
            "auc": auc,
            "pr_auc": pr_auc,
            **m2,
        })

    df = pd.DataFrame(rows)
    overall = {
        "macro_auc": float(df["auc"].mean(skipna=True)),
        "macro_pr_auc": float(df["pr_auc"].mean(skipna=True)),
        "macro_accuracy": float(df["accuracy"].mean(skipna=True)),
        "macro_f1": float(df["f1"].mean(skipna=True)),
        "macro_mcc": float(df["mcc"].mean(skipna=True)),
    }
    return df, overall


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pretrained", default="DeepChem/ChemBERTa-77M-MLM")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--max-length", type=int, default=128)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--eval-only", action="store_true", help="Skip training and only evaluate using models/chemberta_multitask/best.pt")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    train_df = pd.read_csv(DATA_DIR / "train.csv")
    val_df = pd.read_csv(DATA_DIR / "val.csv")
    test_df = pd.read_csv(DATA_DIR / "test.csv")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    tokenizer = AutoTokenizer.from_pretrained(args.pretrained, local_files_only=True)

    train_ds = Tox21MultiTaskDataset(train_df, tokenizer, max_length=args.max_length)
    val_ds = Tox21MultiTaskDataset(val_df, tokenizer, max_length=args.max_length)
    test_ds = Tox21MultiTaskDataset(test_df, tokenizer, max_length=args.max_length)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False)

    best_path = MODELS_DIR / "best.pt"

    if not args.eval_only:
        model = ChemBERTaMultiTask(args.pretrained, num_tasks=len(ENDPOINTS))
        model.to(device)

        opt = torch.optim.AdamW(model.parameters(), lr=args.lr)

        # Handle class imbalance per task using pos_weight = neg/pos on labeled samples.
        # (Masking ensures missing labels do not influence weights or loss.)
        train_labels = train_df[ENDPOINTS].to_numpy(dtype=np.float32)
        pos_weight = []
        for j in range(len(ENDPOINTS)):
            col = train_labels[:, j]
            m = ~np.isnan(col)
            y = col[m]
            pos = float((y == 1).sum())
            neg = float((y == 0).sum())
            if pos <= 0:
                pos_weight.append(1.0)
            else:
                pos_weight.append(max(neg / pos, 1.0))
        pos_weight_t = torch.tensor(pos_weight, dtype=torch.float32, device=device)

        loss_fn = nn.BCEWithLogitsLoss(reduction="none", pos_weight=pos_weight_t)

        best_val_auc = -1.0

        for epoch in range(1, args.epochs + 1):
            model.train()
            total_loss = 0.0
            total_weight = 0.0

            for batch in train_loader:
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                labels = batch["labels"].to(device)
                label_mask = batch["label_mask"].to(device)

                logits = model(input_ids, attention_mask)
                per_entry = loss_fn(logits, labels)
                weighted = per_entry * label_mask
                denom = label_mask.sum().clamp_min(1.0)
                loss = weighted.sum() / denom

                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()

                total_loss += float(loss.item())
                total_weight += 1.0

            avg_loss = total_loss / max(total_weight, 1.0)
            _, val_overall = evaluate(model, val_loader, device)
            val_auc = val_overall["macro_auc"]
            print(f"Epoch {epoch}/{args.epochs}  loss={avg_loss:.4f}  val_macro_auc={val_auc:.4f}")

            if np.isfinite(val_auc) and val_auc > best_val_auc:
                best_val_auc = float(val_auc)
                torch.save({
                    "state_dict": model.state_dict(),
                    "pretrained": args.pretrained,
                    "endpoints": ENDPOINTS,
                    "max_length": int(args.max_length),
                }, best_path)

    if not best_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {best_path}. Run without --eval-only first.")

    ckpt = torch.load(best_path, map_location=device)
    model = ChemBERTaMultiTask(ckpt.get("pretrained", args.pretrained), num_tasks=len(ENDPOINTS))
    model.load_state_dict(ckpt["state_dict"])
    model.to(device)

    test_metrics, test_overall = evaluate(model, test_loader, device)
    test_metrics.insert(1, "model", "ChemBERTa_Multitask")
    test_metrics.insert(2, "split", "test")

    out_csv = DATA_DIR / "metrics_chemberta_multitask.csv"
    test_metrics.to_csv(out_csv, index=False)

    print("\nSaved:", out_csv)
    print("Overall (macro averages on labeled samples):")
    for k, v in test_overall.items():
        print(f"  {k}: {v:.4f}")


if __name__ == "__main__":
    main()
