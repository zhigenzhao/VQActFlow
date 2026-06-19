"""Frozen CLIP text encoder wrapper for language-conditioned observation encoding."""

import torch
import torch.nn as nn
from torch import Tensor


class CLIPLanguageEncoder(nn.Module):
    """Frozen CLIP text encoder with optional learned projection.

    Analogous to RgbEncoder for vision: encodes raw text inputs to a fixed-dim
    feature vector suitable for concatenation with other observation features.

    Args:
        model_name: HuggingFace CLIP model name (e.g. "openai/clip-vit-base-patch32").
        max_length: Maximum token sequence length for CLIP tokenizer.
        output_dim: Output feature dimension. If None or equal to native CLIP dim,
            no projection is applied. Otherwise a learned linear projection is added.
    """

    def __init__(
        self,
        model_name: str = "openai/clip-vit-base-patch32",
        max_length: int = 77,
        output_dim: int | None = None,
        use_full_sequence: bool = False,
    ):
        super().__init__()
        from transformers import AutoTokenizer, CLIPTextModel

        self.max_length = max_length
        self.use_full_sequence = use_full_sequence

        # Load CLIP text model and freeze all parameters
        self.clip_model = CLIPTextModel.from_pretrained(model_name)
        for p in self.clip_model.parameters():
            p.requires_grad = False

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)

        # Native CLIP output dimension (512 for clip-vit-base-patch32)
        native_dim = self.clip_model.config.hidden_size
        self._output_dim = output_dim if output_dim is not None else native_dim

        # Optional learned projection (created when output_dim is explicitly set,
        # even if equal to native dim — acts as a task-specific adapter)
        if output_dim is not None:
            self.projection = nn.Linear(native_dim, self._output_dim)
        else:
            self.projection = None

        # Learnable null text embedding for classifier-free guidance dropout
        if use_full_sequence:
            self.null_text_embedding = nn.Parameter(torch.randn(1, max_length, self._output_dim) * 0.02)
        else:
            self.null_text_embedding = nn.Parameter(torch.randn(1, self._output_dim) * 0.02)

    @property
    def output_dim(self) -> int:
        return self._output_dim

    def forward(self, texts: list[str], device: torch.device) -> Tensor:
        """Encode a batch of text strings to feature vectors.

        Args:
            texts: List of B text strings.
            device: Device to place output tensors on.

        Returns:
            Pooled mode: (B, output_dim) pooled text features.
            Sequence mode: (B, max_length, output_dim) per-token features.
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
            outputs = self.clip_model(**tokens)

        if self.use_full_sequence:
            hidden = outputs.last_hidden_state  # (B, max_length, native_dim)
            if self.projection is not None:
                hidden = self.projection(hidden)
            return hidden
        else:
            pooled = outputs.pooler_output  # (B, native_dim)
            if self.projection is not None:
                pooled = self.projection(pooled)
            return pooled
