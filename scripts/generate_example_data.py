from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


AMINO_ACIDS = np.array(list("ACDEFGHIKLMNPQRSTVWY"))

DEFAULT_PROTEINS = [
    "a1bg",
    "aamdc",
    "aarsd1",
    "abca2",
    "abhd14b",
    "abl1",
    "abo",
    "abraxas2",
    "acaa1",
    "acadm",
    "acadsb",
    "acan",
    "ace",
    "ace2",
    "ache",
    "acot13",
    "acox1",
    "acp1",
    "acp5",
    "acp6",
    "acrbp",
    "acrv1",
    "acsl1",
    "acta2",
    "actn2",
    "actn4",
    "acvrl1",
    "acy1",
    "acy3",
    "acyp1",
    "ada",
    "ada2",
    "adam12",
    "adam15",
    "adam22",
    "adam23",
    "adam8",
    "adam9",
    "adamts1",
    "adamts13",
    "adamts15",
    "adamts16",
    "adamts4",
    "adamts8",
    "adamtsl2",
    "adamtsl4",
    "adamtsl5",
    "adcyap1r1",
    "add1",
    "adgrb3",
    "adgrd1",
    "adgre1",
    "adgre2",
    "adgre5",
    "adgrf5",
    "adgrg1",
    "adgrg2",
    "adgrv1",
    "adh1b",
    "adh4",
    "adipoq",
    "adm",
    "adra2a",
    "afap1",
]


def random_sequences(rng: np.random.Generator, proteins: list[str]) -> pd.DataFrame:
    rows = []
    for protein in proteins:
        length = int(rng.integers(70, 180))
        sequence = "".join(rng.choice(AMINO_ACIDS, size=length))
        rows.append({"Protein": protein, "Sequence": sequence})
    return pd.DataFrame(rows)


def write_sequences(output_dir: Path, proteins: list[str], rng: np.random.Generator) -> None:
    sequence_path = output_dir / "protein_sequences.csv"
    if sequence_path.exists():
        existing = pd.read_csv(sequence_path)
        if {"Protein", "Sequence"}.issubset(existing.columns):
            existing_proteins = existing["Protein"].astype(str).tolist()
            if existing_proteins[: len(proteins)] == proteins:
                existing.loc[: len(proteins) - 1, ["Protein", "Sequence"]].to_csv(sequence_path, index=False)
                return

    random_sequences(rng, proteins).to_csv(sequence_path, index=False)


def make_expression(
    rng: np.random.Generator,
    n_samples: int,
    proteins: list[str],
    eid_start: int,
    coefficients: np.ndarray,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    X = rng.normal(0, 1, size=(n_samples, len(proteins))).astype(np.float32)
    logits = X[:, : len(coefficients)] @ coefficients + rng.normal(0, 0.7, size=n_samples)
    threshold = np.median(logits)
    y = (logits > threshold).astype(int)
    eids = np.arange(eid_start, eid_start + n_samples)
    expression = pd.DataFrame(X, columns=proteins)
    expression.insert(0, "eid", eids)
    labels = pd.DataFrame({"eid": eids, "label": y})
    return expression, labels


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate a small ProFormer example dataset.")
    parser.add_argument("--output-dir", default="data/example")
    parser.add_argument("--n-train", type=int, default=48)
    parser.add_argument("--n-test", type=int, default=24)
    parser.add_argument("--n-proteins", type=int, default=64)
    parser.add_argument("--embedding-dim", type=int, default=32)
    parser.add_argument("--write-correlation", action="store_true")
    parser.add_argument("--seed", type=int, default=7)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rng = np.random.default_rng(args.seed)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.n_proteins > len(DEFAULT_PROTEINS):
        raise ValueError(f"--n-proteins can be at most {len(DEFAULT_PROTEINS)} for the bundled example list.")
    proteins = DEFAULT_PROTEINS[: args.n_proteins]
    coefficients = np.array([1.2, -1.0, 0.8, 0.6], dtype=np.float32)

    train_expression, train_labels = make_expression(rng, args.n_train, proteins, 1, coefficients)
    test_expression, test_labels = make_expression(rng, args.n_test, proteins, args.n_train + 1, coefficients)

    train_expression.to_csv(output_dir / "train_expression.csv", index=False)
    train_labels.to_csv(output_dir / "train_labels.csv", index=False)
    test_expression.to_csv(output_dir / "test_expression.csv", index=False)
    test_labels.to_csv(output_dir / "test_labels.csv", index=False)

    write_sequences(output_dir, proteins, rng)

    embeddings = {
        protein: rng.normal(0, 1, size=args.embedding_dim).astype(np.float32)
        for protein in proteins
    }
    np.savez(output_dir / "protein_embeddings.npz", **embeddings)

    if args.write_correlation:
        corr = np.corrcoef(train_expression[proteins].to_numpy(dtype=np.float32), rowvar=False)
        corr = np.nan_to_num(corr, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        np.fill_diagonal(corr, 0.0)
        pd.DataFrame(corr, index=proteins, columns=proteins).to_csv(output_dir / "protein_correlation_matrix.csv")

    print(f"Example data written to {output_dir}")


if __name__ == "__main__":
    main()
