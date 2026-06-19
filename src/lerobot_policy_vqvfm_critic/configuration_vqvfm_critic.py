"""Configuration for VQVFM Critic (contrastive feasibility critic) policy."""

from dataclasses import dataclass, field

from lerobot.configs.policies import PreTrainedConfig
from lerobot.configs.types import NormalizationMode
from lerobot.optim.optimizers import AdamWConfig
from lerobot.optim.schedulers import DiffuserSchedulerConfig


@PreTrainedConfig.register_subclass("vqvfm_critic")
@dataclass
class VQVFMCriticConfig(PreTrainedConfig):
    """Configuration for contrastive feasibility critic training.

    Trains a CodebookSpaceCritic to score (observation, code_sequence) pairs
    using InfoNCE contrastive loss. The trained critic provides inference-time
    guidance for the VQVFM policy.

    Requires a pre-trained VQVAE (for action discretization) and a pre-trained
    VFM (for its frozen RgbEncoder visual backbone).
    """

    # Input / output structure
    n_obs_steps: int = 2
    horizon: int = 16
    n_action_steps: int = 8

    normalization_mapping: dict[str, NormalizationMode] = field(
        default_factory=lambda: {
            "VISUAL": NormalizationMode.MEAN_STD,
            "STATE": NormalizationMode.MIN_MAX,
            "ACTION": NormalizationMode.MIN_MAX,
        }
    )

    drop_n_last_frames: int = 7

    # VQVAE checkpoint path (HF repo or local path)
    vqvae_repo_path: str = ""

    # VFM checkpoint path — used to load frozen RgbEncoder(s)
    vfm_repo_path: str = ""

    # Vision backbone (must match VFM config for the same task; torchvision ResNet name)
    vision_backbone: str = "resnet18"
    crop_shape: tuple[int, int] | None = (84, 84)
    crop_is_random: bool = True
    pretrained_backbone_weights: str | None = None
    use_group_norm: bool = True
    spatial_softmax_num_keypoints: int = 32
    use_separate_rgb_encoder_per_camera: bool = False
    cross_attention_dim: int = 512

    # Critic architecture
    critic_d_model: int = 128
    critic_n_heads: int = 4
    critic_n_layers: int = 3
    critic_dropout: float = 0.1

    # CLIP language encoder (empty = no language conditioning)
    clip_model_name: str = ""
    clip_max_length: int = 77
    clip_output_dim: int | None = None  # None = raw CLIP dim (512 for base)
    default_language_instruction: str = ""  # Fallback for datasets without per-sample "task"

    # Contrastive training
    infonce_temperature: float = 0.1
    neg_replace_prob: float = 0.3
    critic_t_min: float = 0.5
    critic_t_max: float = 1.0

    # Failure-rollout negatives (Type 8): empty repo_id disables
    failure_dataset_repo_id: str = ""
    failure_dataset_root: str | None = None
    failure_loader_num_workers: int = 2

    # Temporal-perturbation negatives (Type 9): same-episode wrong-phase codes
    temporal_neg_enabled: bool = False
    temporal_neg_min_offset: int = 16
    temporal_neg_max_offset: int = 64

    # Training
    lr: float = 1e-4
    weight_decay: float = 1e-4
    grad_clip_norm: float = 1.0
    scheduler_name: str = "cosine"
    scheduler_warmup_steps: int = 500

    def __post_init__(self):
        super().__post_init__()

        if not self.vqvae_repo_path:
            raise ValueError("vqvae_repo_path must be set to a pretrained VQVAE checkpoint")
        if not self.vfm_repo_path:
            raise ValueError("vfm_repo_path must be set to a pretrained VFM checkpoint")
        if self.critic_d_model % self.critic_n_heads != 0:
            raise ValueError(
                f"critic_d_model ({self.critic_d_model}) must be divisible by "
                f"critic_n_heads ({self.critic_n_heads})"
            )
        if self.critic_n_layers <= 0:
            raise ValueError(f"critic_n_layers must be positive, got {self.critic_n_layers}")
        if self.infonce_temperature <= 0:
            raise ValueError(f"infonce_temperature must be positive, got {self.infonce_temperature}")
        if not (0 < self.neg_replace_prob < 1):
            raise ValueError(f"neg_replace_prob must be in (0, 1), got {self.neg_replace_prob}")
        if not (0 <= self.critic_t_min < self.critic_t_max <= 1.0):
            raise ValueError(
                f"Must have 0 <= critic_t_min < critic_t_max <= 1.0, "
                f"got critic_t_min={self.critic_t_min}, critic_t_max={self.critic_t_max}"
            )
        if self.temporal_neg_enabled:
            if self.temporal_neg_min_offset < 1:
                raise ValueError(
                    f"temporal_neg_min_offset ({self.temporal_neg_min_offset}) must be >= 1."
                )
            if self.temporal_neg_max_offset < self.temporal_neg_min_offset:
                raise ValueError(
                    f"temporal_neg_max_offset ({self.temporal_neg_max_offset}) must be >= "
                    f"temporal_neg_min_offset ({self.temporal_neg_min_offset})."
                )
            # Note: when min_offset < horizon, the perturbed action window overlaps the positive.
            # That's a valid choice (finer-grained phase mismatch) but produces a weaker negative
            # since some codes will be shared with x_pos.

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
        if len(self.image_features) == 0 and self.env_state_feature is None:
            raise ValueError("You must provide at least one image or the environment state among the inputs.")

        if self.crop_shape is not None:
            for key, image_ft in self.image_features.items():
                # Handle both CHW (c, h, w) and HWC (h, w, c) formats
                if image_ft.shape[0] <= 4:  # CHW: first dim is channels
                    img_h, img_w = image_ft.shape[1], image_ft.shape[2]
                else:  # HWC: last dim is channels
                    img_h, img_w = image_ft.shape[0], image_ft.shape[1]
                if self.crop_shape[0] > img_h or self.crop_shape[1] > img_w:
                    raise ValueError(
                        f"crop_shape {self.crop_shape} should fit within image shape "
                        f"{image_ft.shape} for {key}."
                    )

        if len(self.image_features) > 0:
            first_key, first_ft = next(iter(self.image_features.items()))
            for key, ft in self.image_features.items():
                if ft.shape != first_ft.shape:
                    raise ValueError(
                        f"Image {key} shape {ft.shape} does not match "
                        f"{first_key} shape {first_ft.shape}."
                    )

    @property
    def observation_delta_indices(self) -> list:
        return list(range(1 - self.n_obs_steps, 1))

    @property
    def action_delta_indices(self) -> list:
        return list(range(1 - self.n_obs_steps, self.horizon))

    @property
    def reward_delta_indices(self) -> None:
        return None
