"""Vector quantization wrapper and VQVAE nn.Module."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from vector_quantize_pytorch import VectorQuantize

from vfm_shared.conv_modules import TemporalDecoder, TemporalEncoder


class VQ(nn.Module):
    """Wrapper around vector-quantize-pytorch's VectorQuantize."""

    def __init__(
        self,
        dim: int,
        codebook_size: int,
        use_cosine_sim: bool = False,
        threshold_ema_dead_code: int = 2,
        kmeans_init: bool = True,
        commitment_weight: float = 1.0,
    ):
        super().__init__()
        self.dim = dim
        self.codebook_size = codebook_size

        self.vq = VectorQuantize(
            dim=dim,
            codebook_size=codebook_size,
            decay=0.99,
            commitment_weight=commitment_weight,
            use_cosine_sim=use_cosine_sim,
            threshold_ema_dead_code=threshold_ema_dead_code,
            kmeans_init=kmeans_init,
            kmeans_iters=10,
        )

        self.register_buffer("frozen", torch.tensor(False))

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """
        Args:
            x: (B, ..., dim) input tensor
        Returns:
            quantized: (B, ..., dim)
            indices: (B, ...) flat indices
            vq_loss: scalar
        """
        quantized, indices, vq_loss = self.vq(x)
        return quantized, indices, vq_loss

    def get_codebook_vectors(self, indices: Tensor) -> Tensor:
        """Get codebook vectors from indices.

        Args:
            indices: (B, ...) flat indices
        Returns:
            (B, ..., dim) codebook vectors
        """
        return self.vq.get_codes_from_indices(indices)

    @property
    def codebook(self) -> Tensor:
        """(K, dim) codebook vectors."""
        return self.vq.codebook

    def freeze(self):
        """Freeze VQ layers."""
        self.frozen = torch.tensor(True)
        self.vq.freeze_codebook = True
        for param in self.vq.parameters():
            param.requires_grad = False


class VQVAE(nn.Module):
    """VQVAE for action sequence discretization.

    Args:
        action_dim: Dimensionality of actions.
        embedding_dim: Dimensionality of VQ embeddings.
        n_embed: Number of codebook entries.
        encoder_channels: Channel dimensions for each encoder stage.
        downsample_stages: Which stages perform 2x downsampling.
        num_res_blocks: Residual blocks per stage.
        num_attention_heads: Attention heads in bottleneck.
        dropout: Dropout rate.
        num_groups: GroupNorm groups.
        use_cosine_sim: Use cosine similarity for VQ.
        threshold_ema_dead_code: Dead code replacement threshold.
        kmeans_init: Use k-means init for codebook.
        commitment_weight: Weight for VQ commitment loss.
    """

    def __init__(
        self,
        action_dim: int,
        embedding_dim: int = 256,
        n_embed: int = 2048,
        encoder_channels: list[int] | None = None,
        downsample_stages: list[int] | None = None,
        num_res_blocks: int = 2,
        num_attention_heads: int = 4,
        dropout: float = 0.0,
        num_groups: int = 8,
        use_cosine_sim: bool = False,
        threshold_ema_dead_code: int = 2,
        kmeans_init: bool = True,
        commitment_weight: float = 1.0,
    ):
        super().__init__()
        if encoder_channels is None:
            encoder_channels = [128, 256, 512]
        if downsample_stages is None:
            downsample_stages = [0, 1, 2]

        self.action_dim = action_dim
        self.embedding_dim = embedding_dim
        self.n_embed = n_embed
        self.encoder_channels = encoder_channels
        self.downsample_stages = downsample_stages

        self.encoder = TemporalEncoder(
            action_dim=action_dim,
            embedding_dim=embedding_dim,
            stage_channels=encoder_channels,
            downsample_stages=downsample_stages,
            num_res_blocks=num_res_blocks,
            num_groups=num_groups,
            num_attention_heads=num_attention_heads,
            dropout=dropout,
        )

        self.vq_layer = VQ(
            dim=embedding_dim,
            codebook_size=n_embed,
            use_cosine_sim=use_cosine_sim,
            threshold_ema_dead_code=threshold_ema_dead_code,
            kmeans_init=kmeans_init,
            commitment_weight=commitment_weight,
        )

        self.decoder = TemporalDecoder(
            embedding_dim=embedding_dim,
            action_dim=action_dim,
            stage_channels=encoder_channels,
            upsample_stages=downsample_stages,
            num_res_blocks=num_res_blocks,
            num_groups=num_groups,
            num_attention_heads=num_attention_heads,
            dropout=dropout,
        )

    def encode(self, actions: Tensor) -> Tensor:
        """Encode actions to continuous embeddings. (B, T, action_dim) -> (B, tokens, embed_dim)"""
        return self.encoder(actions)

    def quantize(self, z: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Quantize embeddings. Returns (quantized, indices, vq_loss)."""
        return self.vq_layer(z)

    def decode(self, z_q: Tensor) -> Tensor:
        """Decode quantized embeddings. (B, tokens, embed_dim) -> (B, T, action_dim)"""
        return self.decoder(z_q)

    def encode_to_indices(self, actions: Tensor) -> Tensor:
        """Encode actions to discrete indices. (B, T, action_dim) -> (B, tokens)"""
        z = self.encode(actions)
        _, indices, _ = self.quantize(z)
        return indices

    def decode_from_indices(self, indices: Tensor) -> Tensor:
        """Decode indices to actions. (B, tokens) -> (B, T, action_dim)"""
        z_q = self.vq_layer.get_codebook_vectors(indices)
        return self.decode(z_q)

    def forward(self, actions: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Full forward pass.

        Returns:
            (actions_recon, indices, vq_loss, recon_loss)
        """
        z = self.encode(actions)
        z_q, indices, vq_loss = self.quantize(z)
        actions_recon = self.decode(z_q)
        recon_loss = F.l1_loss(actions, actions_recon)
        return actions_recon, indices, vq_loss, recon_loss

    def freeze(self):
        """Freeze all VQVAE parameters."""
        self.vq_layer.freeze()
        for param in self.parameters():
            param.requires_grad = False
        self.eval()
