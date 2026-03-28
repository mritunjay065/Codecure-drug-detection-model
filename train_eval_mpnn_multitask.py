#!/usr/bin/env python
"""Train + evaluate a lightweight multi-task MPNN (D-MPNN-like) on Tox21.

Why this exists:
- Your current ChemProp/D-MPNN import is blocked by a broken torchvision install.
- This script provides a scientifically valid *graph neural network* baseline that:
  - trains on the same train/val/test splits,
  - predicts all 12 endpoints,
  - masks missing labels in loss + metrics,
  - requires only torch + rdkit (no chemprop/lightning/torchvision).

Outputs:
- models/mpnn_multitask/best.pt
- data/processed/metrics_mpnn_multitask.csv

Note:
- This is an MPNN baseline, not a full ChemProp D-MPNN reimplementation.
  For a paper-grade D-MPNN comparison, ChemProp must import cleanly.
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

from rdkit import Chem


REPO_DIR = Path(__file__).resolve().parent
DATA_DIR = REPO_DIR / "data" / "processed"
MODELS_DIR = REPO_DIR / "models" / "mpnn_multitask"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

ENDPOINTS: List[str] = [
    "NR-AR", "NR-AhR", "NR-AR-LBD", "NR-ER", "NR-ER-LBD",
    "NR-PPAR-gamma", "SR-ARE", "SR-ATAD5", "SR-HSE", "SR-MMP",
    "SR-p53", "NR-Aromatase",
]


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def _safe_roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    try:
        from sklearn.metrics import roc_auc_score

        if len(np.unique(y_true)) < 2:
            return float("nan")
        return float(roc_auc_score(y_true, y_score))
    except Exception:
        return float("nan")


def _safe_pr_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    try:
        from sklearn.metrics import average_precision_score

        if len(np.unique(y_true)) < 2:
            return float("nan")
        return float(average_precision_score(y_true, y_score))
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


def _tune_threshold(y_true: np.ndarray, y_score: np.ndarray, metric: str = "accuracy", steps: int = 101) -> float:
    """Tune a decision threshold on validation labels/scores.

    This is a standard way to improve thresholded metrics under class imbalance.
    We select the threshold that maximizes the chosen metric on the validation set.
    """
    if y_true.size == 0:
        return 0.5

    thresholds = np.linspace(0.0, 1.0, int(steps))
    best_t = 0.5
    best_v = -1e9

    for t in thresholds:
        m = _binary_metrics(y_true, y_score, threshold=float(t))
        v = float(m.get(metric, float("nan")))
        if not np.isfinite(v):
            continue
        if v > best_v:
            best_v = v
            best_t = float(t)

    return best_t


def atom_features(atom: Chem.Atom) -> List[float]:
    # Small, stable feature set (no external deps)
    atomic_num = atom.GetAtomicNum()
    degree = atom.GetTotalDegree()
    formal_charge = atom.GetFormalCharge()
    is_aromatic = 1.0 if atom.GetIsAromatic() else 0.0
    in_ring = 1.0 if atom.IsInRing() else 0.0
    num_h = float(atom.GetTotalNumHs())

    # One-hot for common elements, then fallback bucket
    common = [6, 7, 8, 9, 15, 16, 17, 35, 53]  # C N O F P S Cl Br I
    one_hot = [1.0 if atomic_num == z else 0.0 for z in common]
    other = 1.0 if atomic_num not in common else 0.0

    return one_hot + [other, float(degree), float(formal_charge), is_aromatic, in_ring, num_h]


def bond_features(bond: Chem.Bond) -> List[float]:
    bt = bond.GetBondType()
    is_single = 1.0 if bt == Chem.BondType.SINGLE else 0.0
    is_double = 1.0 if bt == Chem.BondType.DOUBLE else 0.0
    is_triple = 1.0 if bt == Chem.BondType.TRIPLE else 0.0
    is_arom = 1.0 if bt == Chem.BondType.AROMATIC else 0.0
    is_conj = 1.0 if bond.GetIsConjugated() else 0.0
    in_ring = 1.0 if bond.IsInRing() else 0.0
    return [is_single, is_double, is_triple, is_arom, is_conj, in_ring]


@dataclass
class Graph:
    x: torch.Tensor  # [N, F]
    edge_index: torch.Tensor  # [2, E]
    edge_attr: torch.Tensor  # [E, B]


def smiles_to_graph(smiles: str) -> Graph | None:
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        return None

    xs = [atom_features(a) for a in mol.GetAtoms()]
    x = torch.tensor(xs, dtype=torch.float32)

    send = []
    recv = []
    eattr = []
    for b in mol.GetBonds():
        i = b.GetBeginAtomIdx()
        j = b.GetEndAtomIdx()
        bf = bond_features(b)

        # add both directions
        send.extend([i, j])
        recv.extend([j, i])
        eattr.extend([bf, bf])

    if len(send) == 0:
        edge_index = torch.zeros((2, 0), dtype=torch.long)
        edge_attr = torch.zeros((0, 6), dtype=torch.float32)
    else:
        edge_index = torch.tensor([send, recv], dtype=torch.long)
        edge_attr = torch.tensor(eattr, dtype=torch.float32)

    return Graph(x=x, edge_index=edge_index, edge_attr=edge_attr)


class Tox21GraphDataset(Dataset):
    def __init__(self, df: pd.DataFrame) -> None:
        self.smiles = df["smiles"].astype(str).tolist()

        labels = df[ENDPOINTS].to_numpy(dtype=np.float32, copy=True)
        label_mask = ~np.isnan(labels)
        labels = np.nan_to_num(labels, nan=0.0)

        self.labels = labels
        self.label_mask = label_mask.astype(np.float32)

        # Prebuild graphs once (small dataset)
        graphs: List[Graph | None] = []
        for s in self.smiles:
            graphs.append(smiles_to_graph(s))
        self.graphs = graphs

    def __len__(self) -> int:
        return len(self.smiles)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        g = self.graphs[idx]
        if g is None:
            # return empty graph; mask all tasks off so it won't contribute
            return {
                "x": torch.zeros((1, 1), dtype=torch.float32),
                "edge_index": torch.zeros((2, 0), dtype=torch.long),
                "edge_attr": torch.zeros((0, 6), dtype=torch.float32),
                "labels": torch.tensor(self.labels[idx], dtype=torch.float32),
                "label_mask": torch.zeros((len(ENDPOINTS),), dtype=torch.float32),
            }
        return {
            "x": g.x,
            "edge_index": g.edge_index,
            "edge_attr": g.edge_attr,
            "labels": torch.tensor(self.labels[idx], dtype=torch.float32),
            "label_mask": torch.tensor(self.label_mask[idx], dtype=torch.float32),
        }


def collate_graphs(batch: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    xs = []
    edge_indices = []
    edge_attrs = []
    batch_index = []
    labels = []
    masks = []

    node_offset = 0
    for i, item in enumerate(batch):
        x = item["x"]
        ei = item["edge_index"]
        ea = item["edge_attr"]

        xs.append(x)
        if ei.numel() > 0:
            edge_indices.append(ei + node_offset)
            edge_attrs.append(ea)
        batch_index.append(torch.full((x.shape[0],), i, dtype=torch.long))
        node_offset += x.shape[0]

        labels.append(item["labels"].unsqueeze(0))
        masks.append(item["label_mask"].unsqueeze(0))

    x_cat = torch.cat(xs, dim=0)
    batch_cat = torch.cat(batch_index, dim=0)

    if len(edge_indices) == 0:
        edge_index = torch.zeros((2, 0), dtype=torch.long)
        edge_attr = torch.zeros((0, 6), dtype=torch.float32)
    else:
        edge_index = torch.cat(edge_indices, dim=1)
        edge_attr = torch.cat(edge_attrs, dim=0)

    return {
        "x": x_cat,
        "edge_index": edge_index,
        "edge_attr": edge_attr,
        "batch": batch_cat,
        "labels": torch.cat(labels, dim=0),
        "label_mask": torch.cat(masks, dim=0),
    }


class MPNNLayer(nn.Module):
    def __init__(self, hidden_dim: int, edge_dim: int) -> None:
        super().__init__()
        self.msg = nn.Linear(hidden_dim + edge_dim, hidden_dim)
        self.upd = nn.Linear(hidden_dim + hidden_dim, hidden_dim)

    def forward(self, h: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor) -> torch.Tensor:
        if edge_index.numel() == 0:
            return h

        src = edge_index[0]
        dst = edge_index[1]

        m_in = torch.cat([h[src], edge_attr], dim=1)
        m = torch.relu(self.msg(m_in))

        agg = torch.zeros_like(h)
        agg.index_add_(0, dst, m)

        h_new = torch.relu(self.upd(torch.cat([h, agg], dim=1)))
        return h_new


class MPNNMultiTask(nn.Module):
    def __init__(self, in_dim: int, edge_dim: int, hidden_dim: int, num_layers: int, num_tasks: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.node_in = nn.Linear(in_dim, hidden_dim)
        self.layers = nn.ModuleList([MPNNLayer(hidden_dim, edge_dim) for _ in range(num_layers)])
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(hidden_dim, num_tasks)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor, batch: torch.Tensor) -> torch.Tensor:
        h = torch.relu(self.node_in(x))
        for layer in self.layers:
            h = layer(h, edge_index, edge_attr)
            h = self.dropout(h)

        # mean pool per graph
        num_graphs = int(batch.max().item()) + 1 if batch.numel() else 0
        pooled = torch.zeros((num_graphs, h.size(1)), device=h.device)
        pooled.index_add_(0, batch, h)
        counts = torch.bincount(batch, minlength=num_graphs).clamp_min(1).unsqueeze(1)
        pooled = pooled / counts

        return self.head(pooled)


def _predict_all(model: nn.Module, loader: DataLoader, device: torch.device) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    model.eval()

    all_logits: List[np.ndarray] = []
    all_labels: List[np.ndarray] = []
    all_masks: List[np.ndarray] = []

    with torch.no_grad():
        for batch in loader:
            x = batch["x"].to(device)
            edge_index = batch["edge_index"].to(device)
            edge_attr = batch["edge_attr"].to(device)
            b = batch["batch"].to(device)
            logits = model(x, edge_index, edge_attr, b)

            all_logits.append(logits.detach().cpu().numpy())
            all_labels.append(batch["labels"].numpy())
            all_masks.append(batch["label_mask"].numpy())

    logits = np.concatenate(all_logits, axis=0)
    labels = np.concatenate(all_labels, axis=0)
    masks = np.concatenate(all_masks, axis=0).astype(bool)

    probs = _sigmoid(logits)

    return probs, labels, masks


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    thresholds: Dict[str, float] | None = None,
    default_threshold: float = 0.5,
) -> Tuple[pd.DataFrame, Dict[str, float]]:
    probs, labels, masks = _predict_all(model, loader, device)

    rows = []
    for j, ep in enumerate(ENDPOINTS):
        m = masks[:, j]
        y_true = labels[m, j].astype(int)
        y_score = probs[m, j]
        t = float(thresholds.get(ep, default_threshold)) if thresholds else float(default_threshold)
        rows.append({
            "endpoint": ep,
            "n": int(m.sum()),
            "threshold": t,
            "auc": _safe_roc_auc(y_true, y_score),
            "pr_auc": _safe_pr_auc(y_true, y_score),
            **_binary_metrics(y_true, y_score, threshold=t),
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
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--hidden-dim", type=int, default=128)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--tune-thresholds", action="store_true", help="Tune per-endpoint thresholds on val split for higher thresholded metrics")
    ap.add_argument("--tune-metric", type=str, default="accuracy", choices=["accuracy", "mcc", "f1"], help="Metric to maximize when tuning thresholds")
    ap.add_argument("--tune-steps", type=int, default=101, help="Number of threshold candidates from 0..1")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--eval-only", action="store_true", help="Skip training and only evaluate using models/mpnn_multitask/best.pt")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    train_df = pd.read_csv(DATA_DIR / "train.csv")
    val_df = pd.read_csv(DATA_DIR / "val.csv")
    test_df = pd.read_csv(DATA_DIR / "test.csv")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    train_ds = Tox21GraphDataset(train_df)
    val_ds = Tox21GraphDataset(val_df)
    test_ds = Tox21GraphDataset(test_df)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate_graphs)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_graphs)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_graphs)

    # infer dims
    sample = next(iter(train_loader))
    in_dim = int(sample["x"].shape[1])
    edge_dim = int(sample["edge_attr"].shape[1])

    best_path = MODELS_DIR / "best.pt"

    if not args.eval_only:
        model = MPNNMultiTask(in_dim=in_dim, edge_dim=edge_dim, hidden_dim=args.hidden_dim, num_layers=args.layers, num_tasks=len(ENDPOINTS), dropout=args.dropout)
        model.to(device)

        # pos_weight per task
        train_labels = train_df[ENDPOINTS].to_numpy(dtype=np.float32)
        pos_weight = []
        for j in range(len(ENDPOINTS)):
            col = train_labels[:, j]
            m = ~np.isnan(col)
            y = col[m]
            pos = float((y == 1).sum())
            neg = float((y == 0).sum())
            pos_weight.append(max(neg / max(pos, 1.0), 1.0))
        pos_weight_t = torch.tensor(pos_weight, dtype=torch.float32, device=device)

        loss_fn = nn.BCEWithLogitsLoss(reduction="none", pos_weight=pos_weight_t)
        opt = torch.optim.Adam(model.parameters(), lr=args.lr)

        best_val_auc = -1.0

        for epoch in range(1, args.epochs + 1):
            model.train()
            total_loss = 0.0
            total_steps = 0

            for batch in train_loader:
                x = batch["x"].to(device)
                edge_index = batch["edge_index"].to(device)
                edge_attr = batch["edge_attr"].to(device)
                b = batch["batch"].to(device)
                labels = batch["labels"].to(device)
                mask = batch["label_mask"].to(device)

                logits = model(x, edge_index, edge_attr, b)
                per_entry = loss_fn(logits, labels)
                weighted = per_entry * mask
                denom = mask.sum().clamp_min(1.0)
                loss = weighted.sum() / denom

                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()

                total_loss += float(loss.item())
                total_steps += 1

            avg_loss = total_loss / max(total_steps, 1)
            _, val_overall = evaluate(model, val_loader, device, default_threshold=float(args.threshold))
            val_auc = val_overall["macro_auc"]
            print(f"Epoch {epoch}/{args.epochs}  loss={avg_loss:.4f}  val_macro_auc={val_auc:.4f}")

            if np.isfinite(val_auc) and val_auc > best_val_auc:
                best_val_auc = float(val_auc)
                torch.save({
                    "state_dict": model.state_dict(),
                    "in_dim": in_dim,
                    "edge_dim": edge_dim,
                    "hidden_dim": int(args.hidden_dim),
                    "layers": int(args.layers),
                    "dropout": float(args.dropout),
                    "endpoints": ENDPOINTS,
                }, best_path)

    if not best_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {best_path}. Run without --eval-only first.")

    ckpt = torch.load(best_path, map_location=device)
    model = MPNNMultiTask(
        in_dim=int(ckpt.get("in_dim", in_dim)),
        edge_dim=int(ckpt.get("edge_dim", edge_dim)),
        hidden_dim=int(ckpt.get("hidden_dim", args.hidden_dim)),
        num_layers=int(ckpt.get("layers", args.layers)),
        num_tasks=len(ENDPOINTS),
        dropout=float(ckpt.get("dropout", args.dropout)),
    )
    model.load_state_dict(ckpt["state_dict"])
    model.to(device)

    tuned_thresholds: Dict[str, float] | None = None
    if args.tune_thresholds:
        val_probs, val_labels, val_masks = _predict_all(model, val_loader, device)
        tuned_thresholds = {}
        for j, ep in enumerate(ENDPOINTS):
            m = val_masks[:, j]
            y_true = val_labels[m, j].astype(int)
            y_score = val_probs[m, j]
            tuned_thresholds[ep] = _tune_threshold(y_true, y_score, metric=str(args.tune_metric), steps=int(args.tune_steps))

        mean_t = float(np.mean(list(tuned_thresholds.values()))) if tuned_thresholds else float(args.threshold)
        print(f"Tuned thresholds on val to maximize {args.tune_metric}. Mean threshold={mean_t:.3f}")

    test_metrics, test_overall = evaluate(
        model,
        test_loader,
        device,
        thresholds=tuned_thresholds,
        default_threshold=float(args.threshold),
    )
    test_metrics.insert(1, "model", "MPNN_Multitask")
    test_metrics.insert(2, "split", "test")

    out_csv = DATA_DIR / "metrics_mpnn_multitask.csv"
    test_metrics.to_csv(out_csv, index=False)

    print("\nSaved:", out_csv)
    print("Overall (macro averages on labeled samples):")
    for k, v in test_overall.items():
        print(f"  {k}: {v:.4f}")


if __name__ == "__main__":
    main()
