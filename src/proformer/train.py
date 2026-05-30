from __future__ import annotations

import argparse
import copy
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from tqdm import tqdm

from .data import (
    LabeledData,
    load_labeled_data,
    load_training_data,
    pad_features,
    split_bias_and_sequence_features,
)
from .model import ProFormer


class ProteomicDataset(Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray, eids: np.ndarray) -> None:
        self.X = torch.as_tensor(X, dtype=torch.float32)
        self.y = torch.as_tensor(y, dtype=torch.float32)
        self.eids = np.asarray(eids)

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, idx: int):
        return self.X[idx], self.y[idx], self.eids[idx]


@dataclass
class Metrics:
    loss: float
    auc: float | None
    accuracy: float
    precision: float
    recall: float
    f1: float
    tn: int
    fp: int
    fn: int
    tp: int


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def choose_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def can_stratify(labels: np.ndarray) -> bool:
    counts = np.bincount(labels.astype(int), minlength=2)
    return bool(np.all(counts >= 2))


def create_sampler(labels: np.ndarray) -> WeightedRandomSampler | None:
    counts = np.bincount(labels.astype(int), minlength=2)
    if np.any(counts == 0):
        return None
    class_weights = 1.0 / counts
    weights = class_weights[labels.astype(int)]
    return WeightedRandomSampler(weights=torch.as_tensor(weights, dtype=torch.double), num_samples=len(weights), replacement=True)


def build_pos_weight(labels: np.ndarray, device: torch.device) -> torch.Tensor | None:
    counts = np.bincount(labels.astype(int), minlength=2)
    if counts[1] == 0:
        return None
    return torch.tensor(counts[0] / max(counts[1], 1), dtype=torch.float32, device=device)


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray, loss: float) -> Metrics:
    y_true_i = y_true.astype(int)
    y_pred = (y_prob >= 0.5).astype(int)
    auc = None
    if len(np.unique(y_true_i)) == 2:
        auc = float(roc_auc_score(y_true_i, y_prob))
    cm = confusion_matrix(y_true_i, y_pred, labels=[0, 1])
    tn, fp, fn, tp = [int(x) for x in cm.ravel()]
    return Metrics(
        loss=float(loss),
        auc=auc,
        accuracy=float(accuracy_score(y_true_i, y_pred)),
        precision=float(precision_score(y_true_i, y_pred, zero_division=0)),
        recall=float(recall_score(y_true_i, y_pred, zero_division=0)),
        f1=float(f1_score(y_true_i, y_pred, zero_division=0)),
        tn=tn,
        fp=fp,
        fn=fn,
        tp=tp,
    )


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
) -> tuple[Metrics, np.ndarray, np.ndarray, np.ndarray]:
    is_train = optimizer is not None
    model.train(is_train)
    total_loss = 0.0
    probabilities = []
    targets = []
    eids = []

    iterator_label = "Training" if is_train else "Evaluating"
    for X_batch, y_batch, eid_batch in tqdm(loader, desc=iterator_label, leave=False):
        X_batch = X_batch.to(device)
        y_batch = y_batch.to(device)
        if is_train:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(is_train):
            logits = model(X_batch)
            loss = criterion(logits, y_batch)
            if is_train:
                loss.backward()
                optimizer.step()

        total_loss += float(loss.detach().cpu()) * X_batch.size(0)
        probabilities.append(torch.sigmoid(logits).detach().cpu().numpy())
        targets.append(y_batch.detach().cpu().numpy())
        eids.extend(np.asarray(eid_batch).tolist())

    y_prob = np.concatenate(probabilities)
    y_true = np.concatenate(targets)
    mean_loss = total_loss / max(len(loader.dataset), 1)
    return compute_metrics(y_true, y_prob, mean_loss), y_prob, y_true, np.asarray(eids)


def write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def save_predictions(path: Path, eids: np.ndarray, y_true: np.ndarray, y_prob: np.ndarray) -> None:
    pd.DataFrame({"eid": eids, "label": y_true.astype(int), "probability": y_prob}).to_csv(path, index=False)


def extract_attention(
    model: ProFormer,
    loader: DataLoader,
    protein_names: list[str],
    segment_size: int,
    device: torch.device,
) -> pd.DataFrame:
    model.eval()
    num_segments = model.num_segments
    sums: list[torch.Tensor | None] = [None] * num_segments
    total = 0

    with torch.no_grad():
        for X_batch, _, _ in tqdm(loader, desc="Extracting attention", leave=False):
            X_batch = X_batch.to(device)
            _, _, attention_outputs = model(X_batch, return_attention=True)
            batch_size = X_batch.size(0)
            for segment_idx, layer_attention in enumerate(attention_outputs):
                stacked = torch.stack(layer_attention, dim=0)
                avg = stacked.mean(dim=0)
                cls_to_proteins = avg[:, :, 0, 1:].mean(dim=0).mean(dim=0)
                if sums[segment_idx] is None:
                    sums[segment_idx] = cls_to_proteins.detach().cpu() * batch_size
                else:
                    sums[segment_idx] += cls_to_proteins.detach().cpu() * batch_size
            total += batch_size

    rows = []
    for segment_idx, attn_sum in enumerate(sums):
        if attn_sum is None:
            continue
        start = segment_idx * segment_size
        end = min((segment_idx + 1) * segment_size, len(protein_names))
        values = (attn_sum / max(total, 1))[: end - start].numpy()
        for protein, value in zip(protein_names[start:end], values):
            rows.append({"protein": protein, "average_cls_attention": float(value)})
    return pd.DataFrame(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train ProFormer on labeled proteomic profiles.")
    parser.add_argument("--train-expression", required=True, help="CSV with eid and protein expression columns.")
    parser.add_argument("--train-labels", required=True, help="CSV with eid and binary label columns.")
    parser.add_argument("--test-expression", help="Optional external test expression CSV.")
    parser.add_argument("--test-labels", help="Optional external test labels CSV.")
    parser.add_argument("--protein-embeddings", required=True, help="NPZ file with one ProteinBERT embedding per protein.")
    parser.add_argument("--protein-correlation", help="Optional square CSV protein-protein attention-bias matrix.")
    parser.add_argument("--output-dir", default="outputs/proformer_run", help="Directory for metrics, predictions, and checkpoints.")
    parser.add_argument("--target-name", default="disease", help="Name used in output metadata.")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--validation-size", type=float, default=0.2)
    parser.add_argument("--segment-size", type=int, default=512)
    parser.add_argument("--d-token", type=int, default=512)
    parser.add_argument("--n-heads", type=int, default=8)
    parser.add_argument("--n-layers", type=int, default=6)
    parser.add_argument("--dim-feedforward", type=int, default=2048)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--sequence-fusion", choices=["add", "multiply"], default="add")
    parser.add_argument("--device", default="auto", help="'auto', 'cpu', or a torch device such as 'cuda:0'.")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save-attention", action="store_true")
    parser.add_argument("--no-standardize", dest="standardize", action="store_false")
    parser.add_argument("--no-balanced-sampler", dest="balanced_sampler", action="store_false")
    parser.set_defaults(standardize=True, balanced_sampler=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if bool(args.test_expression) != bool(args.test_labels):
        raise ValueError("Provide both --test-expression and --test-labels, or neither.")

    set_seed(args.seed)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = choose_device(args.device)

    training_data = load_training_data(
        expression_path=args.train_expression,
        labels_path=args.train_labels,
        embeddings_path=args.protein_embeddings,
        correlation_path=args.protein_correlation,
    )

    split_kwargs = {"test_size": args.validation_size, "random_state": args.seed}
    if can_stratify(training_data.y):
        split_kwargs["stratify"] = training_data.y
    X_fit, X_val, y_fit, y_val, eid_fit, eid_val = train_test_split(
        training_data.X,
        training_data.y,
        training_data.eids,
        **split_kwargs,
    )

    scaler = StandardScaler()
    if args.standardize:
        X_fit = scaler.fit_transform(X_fit).astype(np.float32)
        X_val = scaler.transform(X_val).astype(np.float32)
    else:
        scaler.fit(X_fit)

    if args.test_expression and args.test_labels:
        test_data = load_labeled_data(args.test_expression, args.test_labels, training_data.protein_names)
        X_test = scaler.transform(test_data.X).astype(np.float32) if args.standardize else test_data.X
        external_test = LabeledData(X=X_test, y=test_data.y, eids=test_data.eids)
    else:
        external_test = None

    bias_segments, seq_segments, num_segments, total_features = split_bias_and_sequence_features(
        training_data.correlation_matrix,
        training_data.sequence_features,
        args.segment_size,
    )

    X_fit = pad_features(X_fit, total_features)
    X_val = pad_features(X_val, total_features)
    if external_test is not None:
        external_test = LabeledData(X=pad_features(external_test.X, total_features), y=external_test.y, eids=external_test.eids)

    train_dataset = ProteomicDataset(X_fit, y_fit, eid_fit)
    val_dataset = ProteomicDataset(X_val, y_val, eid_val)
    test_dataset = ProteomicDataset(external_test.X, external_test.y, external_test.eids) if external_test is not None else None

    sampler = create_sampler(y_fit) if args.balanced_sampler else None
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        sampler=sampler,
        shuffle=sampler is None,
        num_workers=args.num_workers,
    )
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
    test_loader = (
        DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
        if test_dataset is not None
        else None
    )

    model = ProFormer(
        segment_size=args.segment_size,
        num_segments=num_segments,
        d_token=args.d_token,
        n_heads=args.n_heads,
        n_layers=args.n_layers,
        dim_feedforward=args.dim_feedforward,
        dropout=args.dropout,
        bias_matrices=bias_segments,
        sequence_feature_segments=seq_segments,
        sequence_fusion=args.sequence_fusion,
    ).to(device)

    pos_weight = build_pos_weight(y_fit, device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    best_auc = -1.0
    best_epoch = 0
    best_state = copy.deepcopy(model.state_dict())
    history = []

    for epoch in range(1, args.epochs + 1):
        train_metrics, _, _, _ = run_epoch(model, train_loader, criterion, device, optimizer)
        val_metrics, _, _, _ = run_epoch(model, val_loader, criterion, device)
        history.append(
            {
                "epoch": epoch,
                "train": asdict(train_metrics),
                "validation": asdict(val_metrics),
            }
        )
        score = val_metrics.auc if val_metrics.auc is not None else val_metrics.f1
        if score > best_auc:
            best_auc = score
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())

        auc_text = "NA" if val_metrics.auc is None else f"{val_metrics.auc:.4f}"
        print(
            f"Epoch {epoch:03d} | train_loss={train_metrics.loss:.4f} "
            f"val_loss={val_metrics.loss:.4f} val_auc={auc_text} val_f1={val_metrics.f1:.4f}"
        )

    model.load_state_dict(best_state)
    val_metrics, val_prob, val_true, val_eids = run_epoch(model, val_loader, criterion, device)
    save_predictions(output_dir / "predictions_validation.csv", val_eids, val_true, val_prob)
    write_json(output_dir / "metrics_validation.json", asdict(val_metrics))

    test_metrics = None
    if test_loader is not None:
        test_metrics, test_prob, test_true, test_eids = run_epoch(model, test_loader, criterion, device)
        save_predictions(output_dir / "predictions_test.csv", test_eids, test_true, test_prob)
        write_json(output_dir / "metrics_test.json", asdict(test_metrics))

    checkpoint = {
        "model_state_dict": best_state,
        "protein_names": training_data.protein_names,
        "segment_size": args.segment_size,
        "num_segments": num_segments,
        "d_token": args.d_token,
        "n_heads": args.n_heads,
        "n_layers": args.n_layers,
        "dim_feedforward": args.dim_feedforward,
        "dropout": args.dropout,
        "sequence_fusion": args.sequence_fusion,
        "scaler_mean": scaler.mean_.tolist(),
        "scaler_scale": scaler.scale_.tolist(),
    }
    torch.save(checkpoint, output_dir / "best_model.pt")

    pd.DataFrame(
        [
            {
                "protein": protein,
                "protein_index": idx,
                "embedding_dim": int(training_data.sequence_features.shape[1]),
            }
            for idx, protein in enumerate(training_data.protein_names)
        ]
    ).to_csv(output_dir / "protein_features.csv", index=False)

    pd.json_normalize(history).to_csv(output_dir / "metrics_history.csv", index=False)
    write_json(
        output_dir / "run_summary.json",
        {
            "target_name": args.target_name,
            "best_epoch": best_epoch,
            "device": str(device),
            "n_train": int(len(train_dataset)),
            "n_validation": int(len(val_dataset)),
            "n_test": int(len(test_dataset)) if test_dataset is not None else 0,
            "n_proteins": int(len(training_data.protein_names)),
            "protein_embedding_dim": int(training_data.sequence_features.shape[1]),
            "num_segments": int(num_segments),
            "attention_bias": "protein_correlation" if args.protein_correlation else "none",
        },
    )

    if args.save_attention:
        attention_loader = test_loader if test_loader is not None else val_loader
        attention_df = extract_attention(model, attention_loader, training_data.protein_names, args.segment_size, device)
        attention_df.to_csv(output_dir / "protein_attention.csv", index=False)

    final_metrics = test_metrics if test_metrics is not None else val_metrics
    final_auc = "NA" if final_metrics.auc is None else f"{final_metrics.auc:.4f}"
    print(f"Best epoch: {best_epoch}")
    print(f"Final AUC: {final_auc} | Final F1: {final_metrics.f1:.4f}")
    print(f"Artifacts written to: {output_dir}")


if __name__ == "__main__":
    main()
