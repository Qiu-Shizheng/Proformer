from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn


class ProteinTokenizer(nn.Module):
    """Convert protein expression values into tokens and add protein sequence embeddings."""

    def __init__(
        self,
        n_proteins: int,
        d_token: int,
        sequence_features: np.ndarray | torch.Tensor | None = None,
        sequence_fusion: str = "add",
    ) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(n_proteins + 1, d_token))
        self.bias = nn.Parameter(torch.empty(n_proteins + 1, d_token))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        nn.init.zeros_(self.bias)

        if sequence_fusion not in {"add", "multiply"}:
            raise ValueError("sequence_fusion must be 'add' or 'multiply'.")
        self.sequence_fusion = sequence_fusion

        if sequence_features is None:
            self.register_buffer("sequence_features", None)
            self.sequence_projection = None
        else:
            seq_tensor = torch.as_tensor(sequence_features, dtype=torch.float32)
            self.register_buffer("sequence_features", seq_tensor)
            self.sequence_projection = nn.Linear(seq_tensor.shape[1], d_token)
            self.sequence_norm = nn.LayerNorm(d_token)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        cls_values = torch.ones(values.size(0), 1, device=values.device, dtype=values.dtype)
        values_with_cls = torch.cat([cls_values, values], dim=1)
        tokens = self.weight.unsqueeze(0) * values_with_cls.unsqueeze(-1) + self.bias.unsqueeze(0)

        if self.sequence_features is not None and self.sequence_projection is not None:
            sequence_tokens = self.sequence_projection(self.sequence_features.to(values.device))
            sequence_tokens = self.sequence_norm(sequence_tokens)
            if self.sequence_fusion == "add":
                tokens[:, 1:, :] = tokens[:, 1:, :] + sequence_tokens.unsqueeze(0)
            else:
                tokens[:, 1:, :] = tokens[:, 1:, :] * torch.sigmoid(sequence_tokens).unsqueeze(0)
        return tokens


class BiasMultiheadAttention(nn.Module):
    """Multi-head self-attention with an additive protein-protein bias matrix."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        dropout: float,
        bias_matrix: np.ndarray,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads.")
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.scale = self.head_dim**-0.5

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)
        self.register_buffer("bias_matrix", torch.as_tensor(bias_matrix, dtype=torch.float32))
        self.last_attention: torch.Tensor | None = None

    def _project(self, x: torch.Tensor, layer: nn.Linear) -> torch.Tensor:
        batch_size, seq_len, _ = x.shape
        x = layer(x)
        x = x.view(batch_size, seq_len, self.n_heads, self.head_dim)
        return x.transpose(1, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        q = self._project(x, self.q_proj)
        k = self._project(x, self.k_proj)
        v = self._project(x, self.v_proj)

        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        scores = scores + self.bias_matrix.to(scores.device).unsqueeze(0).unsqueeze(0)
        attn = torch.softmax(scores, dim=-1)
        attn = self.dropout(attn)
        self.last_attention = attn.detach()

        context = torch.matmul(attn, v)
        context = context.transpose(1, 2).contiguous().view(x.size(0), x.size(1), self.d_model)
        return self.out_proj(context)


class EncoderBlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        dim_feedforward: int,
        dropout: float,
        bias_matrix: np.ndarray,
    ) -> None:
        super().__init__()
        self.attention = BiasMultiheadAttention(d_model, n_heads, dropout, bias_matrix)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.norm1(x + self.dropout(self.attention(x)))
        x = self.norm2(x + self.dropout(self.ffn(x)))
        return x


class SegmentEncoder(nn.Module):
    def __init__(
        self,
        segment_size: int,
        d_token: int,
        n_heads: int,
        n_layers: int,
        dim_feedforward: int,
        dropout: float,
        bias_matrix: np.ndarray,
        sequence_features: np.ndarray,
        sequence_fusion: str,
    ) -> None:
        super().__init__()
        self.tokenizer = ProteinTokenizer(
            n_proteins=segment_size,
            d_token=d_token,
            sequence_features=sequence_features,
            sequence_fusion=sequence_fusion,
        )
        expected_shape = (segment_size + 1, segment_size + 1)
        if bias_matrix.shape != expected_shape:
            raise ValueError(f"Expected bias matrix shape {expected_shape}, got {bias_matrix.shape}.")
        self.layers = nn.ModuleList(
            [
                EncoderBlock(
                    d_model=d_token,
                    n_heads=n_heads,
                    dim_feedforward=dim_feedforward,
                    dropout=dropout,
                    bias_matrix=bias_matrix,
                )
                for _ in range(n_layers)
            ]
        )

    def forward(self, values: torch.Tensor, return_attention: bool = False):
        tokens = self.tokenizer(values)
        attentions = []
        for layer in self.layers:
            tokens = layer(tokens)
            if return_attention:
                attentions.append(layer.attention.last_attention)
        cls_token = tokens[:, 0, :]
        if return_attention:
            return cls_token, attentions
        return cls_token


class ProFormer(nn.Module):
    """Segmented Transformer for proteomic risk prediction."""

    def __init__(
        self,
        segment_size: int,
        num_segments: int,
        d_token: int,
        n_heads: int,
        n_layers: int,
        dim_feedforward: int,
        dropout: float,
        bias_matrices: list[np.ndarray],
        sequence_feature_segments: list[np.ndarray],
        sequence_fusion: str = "add",
    ) -> None:
        super().__init__()
        self.segment_size = segment_size
        self.num_segments = num_segments
        self.segment_encoders = nn.ModuleList(
            [
                SegmentEncoder(
                    segment_size=segment_size,
                    d_token=d_token,
                    n_heads=n_heads,
                    n_layers=n_layers,
                    dim_feedforward=dim_feedforward,
                    dropout=dropout,
                    bias_matrix=bias_matrices[idx],
                    sequence_features=sequence_feature_segments[idx],
                    sequence_fusion=sequence_fusion,
                )
                for idx in range(num_segments)
            ]
        )
        self.classifier = nn.Linear(d_token * num_segments, 1)

    def forward(
        self,
        values: torch.Tensor,
        return_features: bool = False,
        return_attention: bool = False,
    ):
        segment_outputs = []
        attention_outputs = []
        for idx, encoder in enumerate(self.segment_encoders):
            start = idx * self.segment_size
            end = (idx + 1) * self.segment_size
            segment_values = values[:, start:end]
            if return_attention:
                segment_output, attentions = encoder(segment_values, return_attention=True)
                attention_outputs.append(attentions)
            else:
                segment_output = encoder(segment_values)
            segment_outputs.append(segment_output)

        features = torch.cat(segment_outputs, dim=1)
        logits = self.classifier(features).squeeze(1)
        if return_attention:
            return logits, features, attention_outputs
        if return_features:
            return logits, features
        return logits
