from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


def standardize_name(name: object) -> str:
    return str(name).strip().lower()


@dataclass
class TrainingData:
    X: np.ndarray
    y: np.ndarray
    eids: np.ndarray
    protein_names: list[str]
    sequence_features: np.ndarray
    correlation_matrix: np.ndarray


@dataclass
class LabeledData:
    X: np.ndarray
    y: np.ndarray
    eids: np.ndarray


def _read_labeled_expression(expression_path: str | Path, labels_path: str | Path) -> pd.DataFrame:
    expr_df = pd.read_csv(expression_path)
    labels_df = pd.read_csv(labels_path)

    if "eid" not in expr_df.columns:
        raise ValueError("Expression file must contain an 'eid' column.")
    if "eid" not in labels_df.columns or "label" not in labels_df.columns:
        raise ValueError("Label file must contain 'eid' and 'label' columns.")

    expr_df = expr_df.drop_duplicates(subset=["eid"])
    labels_df = labels_df[["eid", "label"]].drop_duplicates(subset=["eid"])
    df = pd.merge(expr_df, labels_df, on="eid", how="inner")
    df = df.dropna(axis=0)
    if df.empty:
        raise ValueError("No overlapping samples were found between expression and label files.")
    return df


def _unique_standard_name_map(names: Iterable[object], source: str) -> dict[str, str]:
    mapping: dict[str, str] = {}
    duplicates: set[str] = set()
    for name in names:
        key = standardize_name(name)
        if key in mapping:
            duplicates.add(key)
        mapping[key] = str(name)
    if duplicates:
        dup = ", ".join(sorted(duplicates)[:5])
        raise ValueError(f"Duplicate standardized names in {source}: {dup}")
    return mapping


def load_npz_embeddings(path: str | Path) -> dict[str, np.ndarray]:
    with np.load(path) as data:
        return {key: np.asarray(data[key], dtype=np.float32).reshape(-1) for key in data.files}


def _load_correlation_matrix(path: str | Path) -> pd.DataFrame:
    corr_df = pd.read_csv(path, index_col=0)
    corr_df = corr_df.fillna(0.0)
    return corr_df


def load_training_data(
    expression_path: str | Path,
    labels_path: str | Path,
    embeddings_path: str | Path,
    correlation_path: str | Path | None = None,
) -> TrainingData:
    """Load and align expression, labels, ProteinBERT embeddings, and optional protein bias matrix."""

    df = _read_labeled_expression(expression_path, labels_path)
    embedding_dict = load_npz_embeddings(embeddings_path)
    embedding_map = _unique_standard_name_map(embedding_dict.keys(), "embedding file")

    expression_proteins = [col for col in df.columns if col not in {"eid", "label"}]
    expression_map = _unique_standard_name_map(expression_proteins, "expression file")

    common_keys = set(expression_map) & set(embedding_map)

    corr_df: pd.DataFrame | None = None
    corr_map: dict[str, str] | None = None
    if correlation_path is not None:
        corr_df = _load_correlation_matrix(correlation_path)
        corr_map = _unique_standard_name_map(corr_df.index, "correlation matrix")
        common_keys &= set(corr_map)

    if not common_keys:
        raise ValueError("No common proteins were found across expression data and embeddings.")

    protein_names = [name for name in expression_proteins if standardize_name(name) in common_keys]
    X = df[protein_names].to_numpy(dtype=np.float32)
    y = df["label"].to_numpy(dtype=np.float32)
    eids = df["eid"].to_numpy()

    sequence_features = np.stack(
        [embedding_dict[embedding_map[standardize_name(name)]] for name in protein_names],
        axis=0,
    ).astype(np.float32)

    if corr_df is not None and corr_map is not None:
        corr_names = [corr_map[standardize_name(name)] for name in protein_names]
        corr = corr_df.loc[corr_names, corr_names].to_numpy(dtype=np.float32)
    else:
        corr = np.zeros((len(protein_names), len(protein_names)), dtype=np.float32)

    np.fill_diagonal(corr, 0.0)
    return TrainingData(
        X=X,
        y=y,
        eids=eids,
        protein_names=protein_names,
        sequence_features=sequence_features,
        correlation_matrix=corr,
    )


def load_labeled_data(
    expression_path: str | Path,
    labels_path: str | Path,
    protein_names: list[str],
) -> LabeledData:
    """Load a validation or external test cohort using the training protein order."""

    df = _read_labeled_expression(expression_path, labels_path)
    expression_map = _unique_standard_name_map(
        [col for col in df.columns if col not in {"eid", "label"}],
        "expression file",
    )

    missing = [name for name in protein_names if standardize_name(name) not in expression_map]
    if missing:
        preview = ", ".join(missing[:5])
        raise ValueError(f"Expression file is missing required proteins: {preview}")

    ordered_columns = [expression_map[standardize_name(name)] for name in protein_names]
    X = df[ordered_columns].to_numpy(dtype=np.float32)
    y = df["label"].to_numpy(dtype=np.float32)
    eids = df["eid"].to_numpy()
    return LabeledData(X=X, y=y, eids=eids)


def pad_features(X: np.ndarray, total_features: int) -> np.ndarray:
    current_features = X.shape[1]
    pad_size = total_features - current_features
    if pad_size <= 0:
        return X.astype(np.float32, copy=False)
    return np.pad(X, ((0, 0), (0, pad_size)), mode="constant", constant_values=0).astype(np.float32)


def split_bias_and_sequence_features(
    correlation_matrix: np.ndarray,
    sequence_features: np.ndarray,
    segment_size: int,
) -> tuple[list[np.ndarray], list[np.ndarray], int, int]:
    """Split proteins into fixed-size Transformer segments and pad the last segment."""

    n_proteins = correlation_matrix.shape[0]
    if correlation_matrix.shape != (n_proteins, n_proteins):
        raise ValueError("Correlation matrix must be square.")
    if sequence_features.shape[0] != n_proteins:
        raise ValueError("Sequence feature count must match the number of proteins.")

    num_segments = int(np.ceil(n_proteins / segment_size))
    total_features = num_segments * segment_size

    bias_matrices: list[np.ndarray] = []
    sequence_feature_segments: list[np.ndarray] = []

    for segment_idx in range(num_segments):
        start = segment_idx * segment_size
        end = min((segment_idx + 1) * segment_size, n_proteins)
        pad_rows = segment_size - (end - start)

        bias_segment = correlation_matrix[start:end, start:end]
        if pad_rows:
            bias_segment = np.pad(bias_segment, ((0, pad_rows), (0, pad_rows)), mode="constant")
        bias_segment = np.pad(bias_segment, ((1, 0), (1, 0)), mode="constant").astype(np.float32)
        bias_matrices.append(bias_segment)

        seq_segment = sequence_features[start:end, :]
        if pad_rows:
            seq_segment = np.pad(seq_segment, ((0, pad_rows), (0, 0)), mode="constant")
        sequence_feature_segments.append(seq_segment.astype(np.float32))

    return bias_matrices, sequence_feature_segments, num_segments, total_features
