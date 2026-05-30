from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract global protein representations with a pretrained ProteinBERT model.")
    parser.add_argument("--sequence-csv", required=True, help="CSV containing protein identifiers and amino acid sequences.")
    parser.add_argument("--output", required=True, help="Output NPZ path. Each key is a protein identifier.")
    parser.add_argument("--excluded-output", default="excluded_sequences.txt", help="Text file for sequences longer than --max-seq-len.")
    parser.add_argument("--proteinbert-dir", required=True, help="Directory containing the ProteinBERT model dump.")
    parser.add_argument("--model-file", required=True, help="ProteinBERT pretrained model dump file name.")
    parser.add_argument("--id-column", default="Protein")
    parser.add_argument("--sequence-column", default="Sequence")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--max-seq-len", type=int, default=16384)
    parser.add_argument("--cuda-visible-devices", default=None, help="Optional CUDA_VISIBLE_DEVICES value.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.cuda_visible_devices is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.cuda_visible_devices

    try:
        from proteinbert import load_pretrained_model
        from proteinbert.conv_and_global_attention_model import get_model_with_hidden_layers_as_outputs
    except ImportError as exc:
        raise SystemExit(
            "ProteinBERT is not installed. Install ProteinBERT and its TensorFlow/Keras dependencies, "
            "then rerun this script."
        ) from exc

    df = pd.read_csv(args.sequence_csv)
    for column in [args.id_column, args.sequence_column]:
        if column not in df.columns:
            raise ValueError(f"Missing required column: {column}")

    ids: list[str] = []
    sequences: list[str] = []
    excluded_ids: list[str] = []

    for _, row in df.iterrows():
        protein_id = str(row[args.id_column])
        sequence = str(row[args.sequence_column]).strip()
        if len(sequence) > args.max_seq_len:
            excluded_ids.append(protein_id)
            continue
        ids.append(protein_id)
        sequences.append(sequence)

    Path(args.excluded_output).write_text("\n".join(excluded_ids), encoding="utf-8")

    pretrained_model_generator, input_encoder = load_pretrained_model(
        local_model_dump_dir=args.proteinbert_dir,
        local_model_dump_file_name=args.model_file,
    )
    model = get_model_with_hidden_layers_as_outputs(pretrained_model_generator.create_model(args.max_seq_len))

    features: dict[str, np.ndarray] = {}
    for start in tqdm(range(0, len(ids), args.batch_size), desc="ProteinBERT batches"):
        batch_ids = ids[start : start + args.batch_size]
        batch_sequences = sequences[start : start + args.batch_size]
        encoded = input_encoder.encode_X(batch_sequences, args.max_seq_len)
        _, batch_embeddings = model.predict(encoded, batch_size=args.batch_size, verbose=0)
        for protein_id, representation in zip(batch_ids, batch_embeddings):
            features[protein_id] = np.asarray(representation, dtype=np.float32)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(output_path, **features)
    print(f"Saved {len(features)} protein embeddings to {output_path}")
    print(f"Excluded {len(excluded_ids)} sequences longer than {args.max_seq_len}")


if __name__ == "__main__":
    main()
