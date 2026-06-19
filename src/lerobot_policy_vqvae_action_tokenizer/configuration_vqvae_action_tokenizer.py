"""Configuration for VQVAEActionTokenizer policy."""

from dataclasses import dataclass, field

from lerobot.configs.policies import PreTrainedConfig
from lerobot.configs.types import NormalizationMode
from lerobot.optim.optimizers import AdamWConfig
from lerobot.optim.schedulers import DiffuserSchedulerConfig


@PreTrainedConfig.register_subclass("vqvae_action_tokenizer")
@dataclass
class VQVAEActionTokenizerConfig(PreTrainedConfig):
    """Configuration for standalone VQVAE action tokenizer training.

    This policy trains a VQVAE to discretize continuous action sequences into
    discrete tokens. The trained tokenizer can then be loaded by VQVFM/VQDFM
    policies for their action expert training stage.

    Args:
        n_obs_steps: Number of observation steps (used for dataset framing).
        horizon: Action prediction horizon (input sequence length to VQVAE).
        n_action_steps: Number of action steps to execute.
        vqvae_n_embed: Size of VQ codebook.
        vqvae_embedding_dim: Dimensionality of VQ embeddings.
        vqvae_encoder_channels: Channel dimensions for each encoder stage.
        vqvae_downsample_stages: Which stages perform 2x downsampling.
        vqvae_num_res_blocks: Residual blocks per stage.
        vqvae_num_attention_heads: Attention heads in bottleneck.
        vqvae_dropout: Dropout rate.
        vqvae_num_groups: GroupNorm groups.
        vqvae_use_cosine_sim: Use cosine similarity for VQ distance.
        vqvae_threshold_ema_dead_code: Dead code replacement threshold.
        vqvae_kmeans_init: Use k-means init for codebook.
        vqvae_commitment_beta: Weight for VQ commitment loss.
        lr: Learning rate.
        weight_decay: Weight decay.
    """

    # Input / output structure
    n_obs_steps: int = 2
    horizon: int = 16
    n_action_steps: int = 8

    normalization_mapping: dict[str, NormalizationMode] = field(
        default_factory=lambda: {
            "STATE": NormalizationMode.MIN_MAX,
            "ACTION": NormalizationMode.MIN_MAX,
        }
    )

    drop_n_last_frames: int = 7

    # VQVAE parameters
    vqvae_n_embed: int = 2048
    vqvae_embedding_dim: int = 256
    vqvae_encoder_channels: list[int] = field(default_factory=lambda: [128, 256, 512])
    vqvae_downsample_stages: list[int] = field(default_factory=lambda: [0, 1, 2])
    vqvae_num_res_blocks: int = 2
    vqvae_num_attention_heads: int = 4
    vqvae_dropout: float = 0.0
    vqvae_num_groups: int = 8
    vqvae_use_cosine_sim: bool = False
    vqvae_threshold_ema_dead_code: int = 2
    vqvae_kmeans_init: bool = True
    vqvae_commitment_beta: float = 0.25

    # Training
    lr: float = 1e-3
    weight_decay: float = 1e-4
    grad_clip_norm: float = 1.0
    scheduler_name: str = "cosine"
    scheduler_warmup_steps: int = 500

    def __post_init__(self):
        super().__post_init__()

        if self.vqvae_n_embed <= 0:
            raise ValueError(f"vqvae_n_embed must be positive, got {self.vqvae_n_embed}")
        if not self.vqvae_encoder_channels:
            raise ValueError("vqvae_encoder_channels cannot be empty")
        if any(ch <= 0 for ch in self.vqvae_encoder_channels):
            raise ValueError(f"All vqvae_encoder_channels must be positive, got {self.vqvae_encoder_channels}")

        num_stages = len(self.vqvae_encoder_channels)
        for stage in self.vqvae_downsample_stages:
            if stage < 0 or stage >= num_stages:
                raise ValueError(f"Downsample stage {stage} out of range [0, {num_stages})")

    @property
    def vqvae_target_tokens(self) -> int:
        """Number of output tokens from encoder."""
        return self.horizon // (2 ** len(self.vqvae_downsample_stages))

    def get_optimizer_preset(self) -> AdamWConfig:
        return AdamWConfig(
            lr=self.lr,
            betas=(0.9, 0.999),
            eps=1e-8,
            weight_decay=self.weight_decay,
            grad_clip_norm=self.grad_clip_norm,
        )

    def get_scheduler_preset(self) -> DiffuserSchedulerConfig:
        return DiffuserSchedulerConfig(
            name=self.scheduler_name,
            num_warmup_steps=self.scheduler_warmup_steps,
        )

    def validate_features(self) -> None:
        pass

    @property
    def observation_delta_indices(self) -> list:
        return list(range(1 - self.n_obs_steps, 1))

    @property
    def action_delta_indices(self) -> list:
        return list(range(1 - self.n_obs_steps, self.horizon))

    @property
    def reward_delta_indices(self) -> None:
        return None
