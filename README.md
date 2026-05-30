# ProFormer

**ProFormer** is a segmented Transformer for disease prediction from proteomic
profiles. It represents each protein as an expression token and enriches that
token with a sequence-derived protein embedding, such as a global representation
from a pretrained ProteinBERT model.

```text
protein expression + ProteinBERT embedding -> segmented self-attention -> disease probability
```

## Highlights

| Feature | What it does |
| --- | --- |
| Sequence-aware protein tokens | Adds ProteinBERT-derived protein structure/function information to expression values |
| Standard attention by default | Uses conventional scaled dot-product self-attention |
| Optional attention bias | Accepts an external protein-protein bias matrix when desired |
| Segmented encoder | Splits large proteomic panels into fixed-size Transformer segments |
| External test workflow | Trains on one expression table and evaluates on an independent test table |
| Attention export | Can save average `[CLS]` attention scores for proteins |

## Architecture

ProFormer aligns three required inputs:

| Input | Format | Description |
| --- | --- | --- |
| Protein expression | CSV with `eid` and protein columns | One row per sample |
| Disease label | CSV with `eid,label` | Binary classification target |
| Protein embedding | `.npz` keyed by protein name | One sequence embedding vector per protein |

An optional square protein-protein matrix can be supplied as an additive
attention bias. If it is not supplied, ProFormer uses standard self-attention.

For each segment, ProFormer creates expression tokens, prepends a `[CLS]` token,
fuses protein sequence embeddings into protein tokens, applies self-attention,
and concatenates segment-level `[CLS]` representations for classification.

## Repository Layout

```text
.
+-- data/example/                      # runnable example inputs
+-- scripts/
|   +-- extract_proteinbert_embeddings.py
|   +-- generate_example_data.py
+-- src/proformer/
|   +-- data.py
|   +-- model.py
|   +-- train.py
+-- pyproject.toml
+-- requirements.txt
+-- README.md
```

## Installation

```bash
git clone https://github.com/Qiu-Shizheng/Proformer.git
cd Proformer
python -m pip install -e .
```

Core dependencies:

```bash
python -m pip install -r requirements.txt
```

ProteinBERT embedding extraction also requires ProteinBERT and its
TensorFlow/Keras dependencies. Install ProteinBERT following the upstream
ProteinBERT instructions before running `scripts/extract_proteinbert_embeddings.py`.

## Quick Start

Generate the example files:

```bash
python scripts/generate_example_data.py --output-dir data/example
```

Train a compact model. The default device is `auto`, which uses CUDA when a GPU
is available and falls back to CPU otherwise.

```bash
python -m proformer.train \
  --train-expression data/example/train_expression.csv \
  --train-labels data/example/train_labels.csv \
  --test-expression data/example/test_expression.csv \
  --test-labels data/example/test_labels.csv \
  --protein-embeddings data/example/protein_embeddings.npz \
  --output-dir outputs/example_run \
  --epochs 2 \
  --batch-size 4 \
  --segment-size 16 \
  --d-token 16 \
  --n-heads 4 \
  --n-layers 1 \
  --dim-feedforward 64
```

Expected output:

```text
outputs/example_run/
+-- best_model.pt
+-- metrics_history.csv
+-- metrics_validation.json
+-- metrics_test.json
+-- predictions_validation.csv
+-- predictions_test.csv
+-- protein_features.csv
+-- run_summary.json
```

Prediction files contain one row per sample:

| eid | label | probability |
| --- | ---: | ---: |
| 49 | 1 | 0.61 |
| 50 | 0 | 0.44 |
| 51 | 1 | 0.58 |

## Input Files

### Expression Matrix

CSV with `eid` followed by protein expression columns. Protein columns should
use the same identifiers as the embedding file.

```csv
eid,a1bg,aamdc,aarsd1,abca2
1,0.13,-1.22,0.41,0.08
2,-0.64,0.35,1.08,-0.44
3,1.42,0.18,-0.72,0.91
```

### Labels

```csv
eid,label
1,0
2,1
3,0
```

### Protein Sequences

Input for ProteinBERT embedding extraction:

```csv
Protein,Sequence
a1bg,MSMLVVFLLLWGVTWGPVTEAAIFYETQPSLWAESESLLK...
aamdc,MTSPEIASLSWGQMKVKGSNTTYKDCKVWPGGSRTWDW...
aarsd1,MAFWCQRDSYAREFTTTVVSCCPAELQTEGSNGKKE...
```

### Protein Embeddings

The `.npz` file should contain one array per protein, keyed by protein name:

```python
import numpy as np

with np.load("data/example/protein_embeddings.npz") as data:
    print(data.files[:4])
    print(data["a1bg"].shape)
```

Protein names are matched after lowercasing and trimming whitespace. The
ProteinBERT embedding dimension is inferred automatically and projected to the
configured Transformer token dimension.

## ProteinBERT Embedding Extraction

After installing ProteinBERT and downloading a pretrained ProteinBERT model
dump:

```bash
python scripts/extract_proteinbert_embeddings.py \
  --sequence-csv data/example/protein_sequences.csv \
  --output data/example/protein_embeddings.npz \
  --excluded-output outputs/excluded_sequences.txt \
  --proteinbert-dir path/to/proteinbert_model_dir \
  --model-file pretrained_model.pkl \
  --batch-size 64 \
  --max-seq-len 16384
```

The output `.npz` contains one global representation vector for each accepted
protein sequence.

## Standard Training

This command uses standard self-attention:

```bash
python -m proformer.train \
  --train-expression data/study/train_expression.csv \
  --train-labels data/study/train_labels.csv \
  --test-expression data/study/test_expression.csv \
  --test-labels data/study/test_labels.csv \
  --protein-embeddings data/study/protein_embeddings.npz \
  --output-dir outputs/study_run \
  --epochs 15 \
  --batch-size 8 \
  --segment-size 512 \
  --d-token 512 \
  --n-heads 8 \
  --n-layers 6 \
  --dim-feedforward 2048
```

If `--test-expression` and `--test-labels` are omitted, ProFormer creates a
validation split from the training data.

## Optional Attention Bias

To add an external protein-protein attention bias, pass a square matrix whose
rows and columns are protein names:

```bash
python -m proformer.train \
  --train-expression data/study/train_expression.csv \
  --train-labels data/study/train_labels.csv \
  --protein-embeddings data/study/protein_embeddings.npz \
  --protein-correlation data/study/protein_correlation_matrix.csv \
  --output-dir outputs/biased_attention_run
```

Without `--protein-correlation`, the attention bias is a zero matrix and the
model is equivalent to conventional self-attention within each segment.

## GPU and Memory Guide

The default device is `auto`: CUDA is used when available. To force a specific
device:

```bash
python -m proformer.train ... --device cuda:0
python -m proformer.train ... --device cpu
```

Approximate peak GPU memory depends on the number of proteins, segment size,
token dimension, layers, batch size, and embedding dimension. These estimates
are for float32 training and should be treated as rough starting points:

| Proteins | Segment size | `d-token` | Layers | Batch size | Estimated GPU memory |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | 16 | 16 | 1 | 4 | < 1 GB |
| 2,900 | 512 | 256 | 4 | 4 | 6-10 GB |
| 2,900 | 512 | 512 | 6 | 4 | 14-22 GB |
| 2,900 | 512 | 512 | 6 | 8 | 22-34 GB |

For constrained GPUs, reduce `--batch-size` first, then `--d-token`,
`--n-layers`, or `--segment-size`.

## Main Arguments

| Argument | Default | Description |
| --- | --- | --- |
| `--batch-size` | `8` | Mini-batch size |
| `--device` | `auto` | Uses GPU if available, otherwise CPU |
| `--segment-size` | `512` | Number of proteins per Transformer segment |
| `--d-token` | `512` | Token embedding dimension |
| `--n-heads` | `8` | Number of attention heads |
| `--n-layers` | `6` | Transformer layers per segment |
| `--sequence-fusion` | `add` | Use `add` or `multiply` for sequence embedding fusion |
| `--protein-correlation` | optional | External attention-bias matrix |
| `--save-attention` | off | Save average `[CLS]` attention per protein |

