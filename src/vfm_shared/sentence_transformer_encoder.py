"""Frozen sentence-transformer text encoder (mean-pool + L2-norm)."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class SentenceTransformerLanguageEncoder(nn.Module):
    """Frozen sentence-transformer text encoder.

    Uses ``transformers.AutoModel`` directly (no ``sentence-transformers`` dep).
    Matches the canonical sentence-transformers inference: attention-mask-weighted
    mean-pool over tokens, then L2-normalize.

    Args:
        model_name: HuggingFace model name (e.g. "sentence-transformers/all-MiniLM-L6-v2").
        max_length: Maximum token sequence length.
        output_dim: Output feature dimension. If ``None``, returns native hidden
            size (384 for MiniLM-L6-v2). Otherwise a learned linear projection
            is applied on top of the L2-normalized pooled vector.
    """

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        max_length: int = 128,
        output_dim: int | None = None,
    ):
        super().__init__()
        from transformers import AutoModel, AutoTokenizer

        self.max_length = max_length

        self.model = AutoModel.from_pretrained(model_name)
        for p in self.model.parameters():
            p.requires_grad = False

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)

        native_dim = self.model.config.hidden_size
        self._output_dim = output_dim if output_dim is not None else native_dim
        self.projection = nn.Linear(native_dim, self._output_dim) if output_dim is not None else None

    @property
    def output_dim(self) -> int:
        return self._output_dim

    def forward(self, texts: list[str], device: torch.device) -> Tensor:
        """Encode a batch of text strings to L2-normalized mean-pooled features.

        Returns:
            (B, output_dim) tensor of mean-pooled, L2-normalized sentence embeddings.
        """
        tokens = self.tokenizer(
            texts,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        tokens = {k: v.to(device) for k, v in tokens.items()}

        with torch.no_grad():
            outputs = self.model(**tokens)

        last_hidden = outputs.last_hidden_state  # (B, L, D)
        mask = tokens["attention_mask"].unsqueeze(-1).float()  # (B, L, 1)
        pooled = (last_hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
        pooled = F.normalize(pooled, p=2, dim=1)

        if self.projection is not None:
            pooled = self.projection(pooled)
        return pooled
