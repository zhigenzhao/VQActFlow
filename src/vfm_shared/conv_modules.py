"""Temporal conv1d modules for VQVAE encoding and decoding of action sequences."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class ResidualBlock(nn.Module):
    """ResNet-style residual block for temporal encoding.

    Pattern: norm -> activation -> conv -> norm -> activation -> conv + skip
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        num_groups: int = 8,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels

        num_groups_in = min(num_groups, in_channels // 4) if in_channels >= 4 else 1
        num_groups_out = min(num_groups, out_channels // 4) if out_channels >= 4 else 1

        self.norm1 = nn.GroupNorm(num_groups_in, in_channels)
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size, padding=kernel_size // 2)
        self.norm2 = nn.GroupNorm(num_groups_out, out_channels)
        self.dropout = nn.Dropout(dropout)
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size, padding=kernel_size // 2)
        self.activation = nn.SiLU()

        if in_channels != out_channels:
            self.skip = nn.Conv1d(in_channels, out_channels, kernel_size=1)
        else:
            self.skip = nn.Identity()

    def forward(self, x: Tensor) -> Tensor:
        h = self.norm1(x)
        h = self.activation(h)
        h = self.conv1(h)

        h = self.norm2(h)
        h = self.activation(h)
        h = self.dropout(h)
        h = self.conv2(h)

        return self.skip(x) + h


class TemporalAttention(nn.Module):
    """Self-attention block for 1D temporal sequences."""

    def __init__(self, channels: int, num_heads: int = 4, num_groups: int = 8):
        super().__init__()
        self.channels = channels
        self.num_heads = num_heads
        self.head_dim = channels // num_heads

        num_groups = min(num_groups, channels // 4) if channels >= 4 else 1
        self.norm = nn.GroupNorm(num_groups, channels)

        self.q = nn.Conv1d(channels, channels, kernel_size=1)
        self.k = nn.Conv1d(channels, channels, kernel_size=1)
        self.v = nn.Conv1d(channels, channels, kernel_size=1)
        self.proj_out = nn.Conv1d(channels, channels, kernel_size=1)

        self.scale = self.head_dim**-0.5

    def forward(self, x: Tensor) -> Tensor:
        b, c, t = x.shape
        h = self.norm(x)

        q = self.q(h).view(b, self.num_heads, self.head_dim, t)
        k = self.k(h).view(b, self.num_heads, self.head_dim, t)
        v = self.v(h).view(b, self.num_heads, self.head_dim, t)

        q = q.permute(0, 1, 3, 2)  # (b, heads, t, head_dim)
        k = k.permute(0, 1, 2, 3)  # (b, heads, head_dim, t)

        attn = torch.matmul(q, k) * self.scale
        attn = F.softmax(attn, dim=-1)

        v = v.permute(0, 1, 3, 2)  # (b, heads, t, head_dim)
        out = torch.matmul(attn, v)  # (b, heads, t, head_dim)
        out = out.permute(0, 1, 3, 2).reshape(b, c, t)

        return x + self.proj_out(out)


class Downsample(nn.Module):
    """2x temporal downsampling with learnable conv."""

    def __init__(self, channels: int):
        super().__init__()
        self.conv = nn.Conv1d(channels, channels, kernel_size=4, stride=2, padding=1)

    def forward(self, x: Tensor) -> Tensor:
        return self.conv(x)


class Upsample(nn.Module):
    """2x temporal upsampling with interpolation + conv."""

    def __init__(self, channels: int):
        super().__init__()
        self.conv = nn.Conv1d(channels, channels, kernel_size=3, padding=1)

    def forward(self, x: Tensor) -> Tensor:
        x = F.interpolate(x, scale_factor=2, mode="nearest")
        return self.conv(x)


class TemporalEncoder(nn.Module):
    """Temporal encoder with residual blocks, selective downsampling, and bottleneck attention.

    Args:
        action_dim: Input action dimensionality.
        embedding_dim: Output embedding dimensionality.
        stage_channels: Channel dimensions for each encoder stage.
        downsample_stages: Which stages perform 2x downsampling.
        num_res_blocks: Number of residual blocks per stage.
        num_groups: Number of groups for GroupNorm.
        num_attention_heads: Number of attention heads at bottleneck.
        dropout: Dropout rate for residual blocks.
    """

    def __init__(
        self,
        action_dim: int,
        embedding_dim: int,
        stage_channels: list[int],
        downsample_stages: list[int],
        num_res_blocks: int = 2,
        num_groups: int = 8,
        num_attention_heads: int = 4,
        dropout: float = 0.0,
    ):
        super().__init__()

        self.stage_channels = stage_channels
        self.num_stages = len(stage_channels)
        self.downsample_stages = downsample_stages
        self.downsample_factor = 2 ** len(downsample_stages)

        self.input_proj = nn.Conv1d(action_dim, stage_channels[0], kernel_size=1)

        self.stages = nn.ModuleList()
        in_channels = stage_channels[0]

        for stage_idx in range(self.num_stages):
            out_channels = stage_channels[stage_idx]
            stage_modules = []

            for block_idx in range(num_res_blocks):
                block_in = in_channels if block_idx == 0 else out_channels
                stage_modules.append(
                    ResidualBlock(block_in, out_channels, num_groups=num_groups, dropout=dropout)
                )

            if stage_idx in downsample_stages:
                stage_modules.append(Downsample(out_channels))

            self.stages.append(nn.ModuleList(stage_modules))
            in_channels = out_channels

        self.bottleneck_attn = TemporalAttention(stage_channels[-1], num_attention_heads, num_groups)
        self.output_proj = nn.Conv1d(stage_channels[-1], embedding_dim, kernel_size=1)

    def forward(self, actions: Tensor) -> Tensor:
        """
        Args:
            actions: (B, seq_len, action_dim) action sequences
        Returns:
            (B, output_tokens, embedding_dim) temporal embeddings
        """
        x = actions.transpose(1, 2)  # (B, action_dim, seq_len)
        x = self.input_proj(x)

        for stage in self.stages:
            for module in stage:
                x = module(x)

        x = self.bottleneck_attn(x)
        x = self.output_proj(x)

        return x.transpose(1, 2)  # (B, output_tokens, embedding_dim)


class TemporalDecoder(nn.Module):
    """Temporal decoder with residual blocks, selective upsampling, and bottleneck attention.

    Mirrors the encoder architecture with upsampling instead of downsampling.

    Args:
        embedding_dim: Input embedding dimensionality.
        action_dim: Output action dimensionality.
        stage_channels: Channel dimensions for each stage (will be reversed internally).
        upsample_stages: Which encoder stages had downsampling (decoder reverses them).
        num_res_blocks: Number of residual blocks per stage.
        num_groups: Number of groups for GroupNorm.
        num_attention_heads: Number of attention heads at bottleneck.
        dropout: Dropout rate for residual blocks.
    """

    def __init__(
        self,
        embedding_dim: int,
        action_dim: int,
        stage_channels: list[int],
        upsample_stages: list[int],
        num_res_blocks: int = 2,
        num_groups: int = 8,
        num_attention_heads: int = 4,
        dropout: float = 0.0,
    ):
        super().__init__()

        self.stage_channels = list(reversed(stage_channels))
        self.num_stages = len(stage_channels)

        max_stage = self.num_stages - 1
        self.upsample_stages = [max_stage - s for s in upsample_stages]
        self.upsample_factor = 2 ** len(upsample_stages)

        self.input_proj = nn.Conv1d(embedding_dim, self.stage_channels[0], kernel_size=1)

        mid_channels = self.stage_channels[0]
        self.mid_block1 = ResidualBlock(mid_channels, mid_channels, num_groups=num_groups, dropout=dropout)
        self.mid_attn = TemporalAttention(mid_channels, num_attention_heads, num_groups)
        self.mid_block2 = ResidualBlock(mid_channels, mid_channels, num_groups=num_groups, dropout=dropout)

        self.stages = nn.ModuleList()
        in_channels = self.stage_channels[0]

        for stage_idx in range(self.num_stages):
            out_channels = self.stage_channels[stage_idx]
            stage_modules = []

            for block_idx in range(num_res_blocks):
                block_in = in_channels if block_idx == 0 else out_channels
                stage_modules.append(
                    ResidualBlock(block_in, out_channels, num_groups=num_groups, dropout=dropout)
                )

            if stage_idx in self.upsample_stages:
                stage_modules.append(Upsample(out_channels))

            self.stages.append(nn.ModuleList(stage_modules))
            in_channels = out_channels

        final_channels = self.stage_channels[-1]
        num_groups_final = min(num_groups, final_channels // 4) if final_channels >= 4 else 1
        self.norm_out = nn.GroupNorm(num_groups_final, final_channels)
        self.act_out = nn.SiLU()
        self.output_proj = nn.Conv1d(final_channels, action_dim, kernel_size=1)

    def forward(self, token_embeddings: Tensor) -> Tensor:
        """
        Args:
            token_embeddings: (B, input_tokens, embedding_dim) quantized embeddings
        Returns:
            (B, output_length, action_dim) reconstructed action sequences
        """
        x = token_embeddings.transpose(1, 2)  # (B, embedding_dim, input_tokens)
        x = self.input_proj(x)

        x = self.mid_block1(x)
        x = self.mid_attn(x)
        x = self.mid_block2(x)

        for stage in self.stages:
            for module in stage:
                x = module(x)

        x = self.norm_out(x)
        x = self.act_out(x)
        x = self.output_proj(x)

        return x.transpose(1, 2)  # (B, output_length, action_dim)
