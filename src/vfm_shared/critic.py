"""Codebook-space feasibility critic for inference-time guidance."""

import math

import torch
import torch.nn as nn
from torch import Tensor


class CodebookSpaceCritic(nn.Module):
    """Feasibility critic operating on simplex probabilities over VQVAE codebook.

    Scores (obs, code_sequence, timestep) tuples for contrastive training.
    Designed so autograd.grad(score, x_t) produces valid gradients for guidance.

    Args:
        n_embed: VQVAE codebook size (K).
        max_target_tokens: Maximum code sequence length (L).
        obs_dim: Flat observation dimension (state + image features).
        d_model: Transformer hidden dimension.
        n_heads: Number of attention heads.
        n_layers: Number of transformer encoder layers.
        dropout: Dropout rate.
    """

    def __init__(
        self,
        n_embed: int,
        max_target_tokens: int,
        obs_dim: int,
        d_model: int = 128,
        n_heads: int = 4,
        n_layers: int = 3,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.n_embed = n_embed
        self.max_target_tokens = max_target_tokens
        self.d_model = d_model

        # Simplex vector -> features (nn.Linear creates new tensor, no in-place)
        self.simplex_embed = nn.Linear(n_embed, d_model)

        # Observation encoder: flat obs -> d_model
        self.obs_encoder = nn.Sequential(
            nn.Linear(obs_dim, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )

        # Learnable positional encoding for code tokens
        self.code_pos_embed = nn.Embedding(max_target_tokens, d_model)

        # Timestep embedding: sinusoidal -> MLP
        self.time_sinusoidal_dim = d_model
        self.time_mlp = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )

        # Transformer encoder (pre-norm)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=2 * d_model,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)

        # Score head: mean pool -> MLP -> scalar
        self.score_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.SiLU(),
            nn.Linear(d_model // 2, 1),
        )

    def _sinusoidal_embedding(self, t: Tensor) -> Tensor:
        """Sinusoidal timestep encoding. (B,) -> (B, d_model)"""
        half_dim = self.time_sinusoidal_dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half_dim, device=t.device, dtype=t.dtype) / half_dim
        )
        args = t.unsqueeze(-1) * freqs.unsqueeze(0)
        return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)

    def forward(self, obs: Tensor, x_t: Tensor, t: Tensor) -> Tensor:
        """Score a (observation, code sequence, timestep) tuple.

        Args:
            obs: (B, obs_dim) flat observation vector.
            x_t: (B, L, K) simplex probabilities over codebook.
            t: (B,) flow timestep in [0, 1].

        Returns:
            score: (B, 1) feasibility score.
        """
        B, L, _ = x_t.shape

        # Embed observation -> (B, d_model)
        obs_token = self.obs_encoder(obs)

        # Embed code tokens -> (B, L, d_model)
        code_tokens = self.simplex_embed(x_t)
        positions = torch.arange(L, device=x_t.device).unsqueeze(0).expand(B, -1)
        code_tokens = code_tokens + self.code_pos_embed(positions)

        # Timestep embedding -> (B, d_model)
        t_emb = self.time_mlp(self._sinusoidal_embedding(t))

        # Build sequence: [obs_token, code_1, ..., code_L]
        obs_token = obs_token.unsqueeze(1)  # (B, 1, d_model)
        sequence = torch.cat([obs_token, code_tokens], dim=1)  # (B, L+1, d_model)

        # Add timestep embedding to all tokens
        sequence = sequence + t_emb.unsqueeze(1)

        # Transformer
        sequence = self.transformer(sequence)

        # Mean pool -> score
        pooled = sequence.mean(dim=1)  # (B, d_model)
        return self.score_head(pooled)  # (B, 1)
