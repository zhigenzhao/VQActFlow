"""VFM DiT blocks for variational flow matching with categorical output.

Key difference from discrete DiT: input is continuous embeddings (nn.Linear),
output is logits over codebook indices (categorical posterior).
"""

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from flow_matching.utils import ModelWrapper
from torch import Tensor


class VFMTimestepEmbedding(nn.Module):
    """Sinusoidal time embedding for flow matching t in [0,1]."""

    def __init__(self, dim: int, min_period: float = 4e-3, max_period: float = 4.0):
        super().__init__()
        if dim % 2 != 0:
            raise ValueError(f"dim ({dim}) must be divisible by 2")

        self.dim = dim
        half_dim = dim // 2
        freqs = torch.exp(torch.linspace(math.log(min_period), math.log(max_period), half_dim))
        self.register_buffer("freqs", freqs)

    def forward(self, t: Tensor) -> Tensor:
        """(B,) -> (B, dim)"""
        if t.dim() == 0:
            t = t.unsqueeze(0)
        args = t.unsqueeze(-1) / self.freqs.unsqueeze(0) * 2 * math.pi
        return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


class VFMDiTBlock(nn.Module):
    """DiT block for VFM with AdaLN modulation and cross-attention.

    Generates 6 modulation parameters from conditioning vector (timestep, or
    timestep concatenated with state embedding when state AdaLN is enabled):
    self_scale, self_gate, cross_scale, cross_gate, mlp_scale, mlp_gate
    """

    def __init__(
        self,
        hidden_size: int,
        num_attention_heads: int,
        cross_attention_dim: int,
        attention_dropout: float = 0.0,
        conditioning_dim: int = 256,
        norm_eps: float = 1e-6,
    ):
        super().__init__()

        self.norm1 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=norm_eps)
        self.norm2 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=norm_eps)
        self.norm3 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=norm_eps)

        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(conditioning_dim, 6 * hidden_size, bias=True),
        )

        self.self_attn = nn.MultiheadAttention(
            embed_dim=hidden_size,
            num_heads=num_attention_heads,
            dropout=attention_dropout,
            batch_first=True,
        )

        self.cross_attn = nn.MultiheadAttention(
            embed_dim=hidden_size,
            num_heads=num_attention_heads,
            kdim=cross_attention_dim,
            vdim=cross_attention_dim,
            dropout=attention_dropout,
            batch_first=True,
        )

        self.mlp = nn.Sequential(
            nn.Linear(hidden_size, 4 * hidden_size),
            nn.GELU(),
            nn.Dropout(attention_dropout),
            nn.Linear(4 * hidden_size, hidden_size),
            nn.Dropout(attention_dropout),
        )

    def forward(
        self,
        hidden_states: Tensor,
        conditioning_emb: Tensor,
        encoder_hidden_states: Optional[Tensor] = None,
    ) -> Tensor:
        self_scale, self_gate, cross_scale, cross_gate, mlp_scale, mlp_gate = (
            self.adaLN_modulation(conditioning_emb).chunk(6, dim=1)
        )

        # Self-attention
        modulated = self.norm1(hidden_states) * (1 + self_scale.unsqueeze(1))
        attn_out, _ = self.self_attn(modulated, modulated, modulated, need_weights=False)
        hidden_states = hidden_states + self_gate.unsqueeze(1) * attn_out

        # Cross-attention
        if encoder_hidden_states is not None:
            modulated = self.norm2(hidden_states) * (1 + cross_scale.unsqueeze(1))
            cross_out, _ = self.cross_attn(
                modulated, encoder_hidden_states, encoder_hidden_states, need_weights=False
            )
            hidden_states = hidden_states + cross_gate.unsqueeze(1) * cross_out

        # MLP
        modulated = self.norm3(hidden_states) * (1 + mlp_scale.unsqueeze(1))
        mlp_out = self.mlp(modulated)
        hidden_states = hidden_states + mlp_gate.unsqueeze(1) * mlp_out

        return hidden_states


class VFMDiT(nn.Module):
    """VFM DiT model: continuous embedding input, categorical logits output.

    Args:
        embedding_dim: VQVAE embedding dim (input to nn.Linear).
        hidden_size: DiT hidden dimension.
        num_layers: Number of transformer blocks.
        num_attention_heads: Attention heads per block.
        cross_attention_dim: Obs conditioning dimension.
        attention_dropout: Dropout rate.
        n_embed: Codebook size (output logits dimension).
        max_tokens: Max sequence length for position embeddings.
        fm_time_embed_dim: Time embedding dimension.
        fm_min_period: Min period for sinusoidal time encoding.
        fm_max_period: Max period for sinusoidal time encoding.
        state_adaln_dim_input: Raw flat state dim (n_obs_steps * state_dim). 0 = disabled.
        state_adaln_dim: Projected state embedding dim for AdaLN concatenation. 0 = disabled.
    """

    def __init__(
        self,
        embedding_dim: int,
        hidden_size: int,
        num_layers: int,
        num_attention_heads: int,
        cross_attention_dim: int,
        attention_dropout: float,
        n_embed: int,
        max_tokens: int,
        fm_time_embed_dim: int = 256,
        fm_min_period: float = 4e-3,
        fm_max_period: float = 4.0,
        state_adaln_dim_input: int = 0,
        state_adaln_dim: int = 0,
    ):
        super().__init__()

        self.n_embed = n_embed

        # Continuous input -> hidden
        self.input_embed = nn.Linear(embedding_dim, hidden_size)
        self.position_embeddings = nn.Embedding(max_tokens, hidden_size)
        self.dropout = nn.Dropout(attention_dropout)

        # Time embedding
        self.time_embed = VFMTimestepEmbedding(fm_time_embed_dim, fm_min_period, fm_max_period)
        self.time_proj = nn.Sequential(
            nn.Linear(fm_time_embed_dim, fm_time_embed_dim * 4),
            nn.SiLU(),
            nn.Linear(fm_time_embed_dim * 4, fm_time_embed_dim),
        )

        # State AdaLN projection (concatenated with time embedding)
        self._has_state_adaln = state_adaln_dim_input > 0 and state_adaln_dim > 0
        if self._has_state_adaln:
            self.state_proj = nn.Sequential(
                nn.Linear(state_adaln_dim_input, state_adaln_dim),
                nn.SiLU(),
                nn.Linear(state_adaln_dim, state_adaln_dim),
            )

        conditioning_dim = fm_time_embed_dim + (state_adaln_dim if state_adaln_dim > 0 else 0)

        # Transformer blocks
        self.transformer_blocks = nn.ModuleList(
            [
                VFMDiTBlock(
                    hidden_size=hidden_size,
                    num_attention_heads=num_attention_heads,
                    cross_attention_dim=cross_attention_dim,
                    attention_dropout=attention_dropout,
                    conditioning_dim=conditioning_dim,
                )
                for _ in range(num_layers)
            ]
        )

        self.final_layer_norm = nn.LayerNorm(hidden_size)
        self.output_projection = nn.Linear(hidden_size, n_embed)

        self._init_weights()

    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.LayerNorm):
                if module.weight is not None:
                    nn.init.ones_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, std=0.02)

        # Re-apply zero-init for adaLN modulation (after the general init above)
        for block in self.transformer_blocks:
            nn.init.zeros_(block.adaLN_modulation[-1].weight)
            nn.init.zeros_(block.adaLN_modulation[-1].bias)

        # Zero-init state_proj final layer so state contribution starts at zero
        if self._has_state_adaln:
            nn.init.zeros_(self.state_proj[-1].weight)
            nn.init.zeros_(self.state_proj[-1].bias)

    def forward(
        self,
        x_t: Tensor,
        timestep: Tensor,
        encoder_hidden_states: Optional[Tensor] = None,
        state_flat: Optional[Tensor] = None,
    ) -> Tensor:
        """
        Args:
            x_t: (B, tokens, embedding_dim) interpolated continuous embeddings
            timestep: (B,) time in [0,1]
            encoder_hidden_states: (B, n_obs_steps, cross_attention_dim) obs conditioning
            state_flat: (B, state_adaln_dim_input) flattened proprioceptive state for AdaLN, or None
        Returns:
            (B, tokens, n_embed) logits over codebook
        """
        B, seq_len, _ = x_t.shape

        hidden_states = self.input_embed(x_t)
        positions = torch.arange(seq_len, device=x_t.device).unsqueeze(0).expand(B, -1)
        hidden_states = hidden_states + self.position_embeddings(positions)
        hidden_states = self.dropout(hidden_states)

        time_emb = self.time_proj(self.time_embed(timestep))

        if self._has_state_adaln:
            if state_flat is not None:
                state_emb = self.state_proj(state_flat)
            else:
                state_emb = torch.zeros(B, self.state_proj[-1].out_features, device=x_t.device)
            conditioning = torch.cat([time_emb, state_emb], dim=-1)
        else:
            conditioning = time_emb

        for block in self.transformer_blocks:
            hidden_states = block(hidden_states, conditioning, encoder_hidden_states)

        hidden_states = self.final_layer_norm(hidden_states)
        return self.output_projection(hidden_states)


class VFMDiTWrapper(ModelWrapper):
    """Wrapper computing velocity from categorical posterior for ODE solver.

    v_t(x) = (mu_1 - x) / (1 - t)  where mu_1 = sum_k softmax(logits / tau)_k * codebook[k]
    """

    def __init__(self, dit: VFMDiT, codebook: Tensor, temperature: float = 1.0):
        super().__init__(dit)
        self.codebook = codebook  # (K, embed_dim)
        self.temperature = temperature

    def forward(self, x: Tensor, t: Tensor, **extras) -> Tensor:
        encoder_hidden_states = extras.get("encoder_hidden_states")
        state_flat = extras.get("state_flat")

        if t.dim() == 0:
            t = t.unsqueeze(0).expand(x.shape[0])

        logits = self.model(x, t, encoder_hidden_states, state_flat=state_flat)
        probs = F.softmax(logits / self.temperature, dim=-1)
        mu_1 = torch.einsum("btk,kd->btd", probs, self.codebook)

        t_expanded = t.view(-1, 1, 1)
        velocity = (mu_1 - x) / (1 - t_expanded + 1e-6)
        return velocity


class CFGVFMDiTWrapper(ModelWrapper):
    """Wrapper applying Classifier-Free Guidance on logits before velocity computation.

    Runs two DiT passes (conditional and unconditional), combines logits via
    the CFG formula, then computes velocity from the combined distribution.

    logits_cfg = logits_uncond + w * (logits_cond - logits_uncond)
    """

    def __init__(
        self,
        dit: VFMDiT,
        codebook: Tensor,
        obs_cond: Tensor,
        obs_uncond: Tensor,
        guidance_weight: float,
        state_flat: Optional[Tensor] = None,
        temperature: float = 1.0,
    ):
        super().__init__(dit)
        self.codebook = codebook
        self.obs_cond = obs_cond
        self.obs_uncond = obs_uncond
        self.guidance_weight = guidance_weight
        self.state_flat = state_flat
        self.temperature = temperature

    def forward(self, x: Tensor, t: Tensor, **extras) -> Tensor:
        if t.dim() == 0:
            t = t.unsqueeze(0).expand(x.shape[0])

        logits_cond = self.model(x, t, self.obs_cond, state_flat=self.state_flat)
        logits_uncond = self.model(x, t, self.obs_uncond, state_flat=self.state_flat)

        logits_cfg = logits_uncond + self.guidance_weight * (logits_cond - logits_uncond)

        probs = F.softmax(logits_cfg / self.temperature, dim=-1)
        mu_1 = torch.einsum("btk,kd->btd", probs, self.codebook)

        t_expanded = t.view(-1, 1, 1)
        velocity = (mu_1 - x) / (1 - t_expanded + 1e-6)
        return velocity
