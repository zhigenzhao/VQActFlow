"""Configuration for VQVFM (Variational Flow Matching) policy."""

from dataclasses import dataclass, field

from lerobot.configs.policies import PreTrainedConfig
from lerobot.configs.types import NormalizationMode
from lerobot.optim.optimizers import AdamWConfig
from lerobot.optim.schedulers import DiffuserSchedulerConfig


@PreTrainedConfig.register_subclass("vqvfm")
@dataclass
class VQVFMConfig(PreTrainedConfig):
    """Configuration for VQVFM policy.

    VQVFM uses a pretrained frozen VQVAE (loaded from checkpoint) combined with
    Variational Flow Matching (VFM/CatFlow) using a DiT backbone. The DiT predicts
    categorical distributions over the VQVAE codebook while using continuous ODE
    transport dynamics.

    The VQVAE architecture is inferred from the loaded checkpoint — only
    `vqvae_repo_path` is needed.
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

    drop_n_last_frames: int = -1  # Auto-computed: horizon - n_action_steps - n_obs_steps + 1

    # VQVAE checkpoint path (HF repo or local path)
    vqvae_repo_path: str = ""

    # DiT architecture
    hidden_size: int = 768
    num_layers: int = 12
    num_attention_heads: int = 12
    cross_attention_dim: int = 512
    attention_dropout: float = 0.1

    # VFM / CatFlow parameters
    num_integration_steps: int = 50
    ode_solver_method: str = "midpoint"

    # Inference-time critic guidance
    critic_repo_path: str = ""               # Empty = no guidance
    guidance_weight_max: float = 0.0         # 0 = guidance disabled
    guidance_num_steps: int = 15             # Euler steps for guided sampling

    # Text conditioning / Classifier-Free Guidance
    clip_model_name: str = ""                # Empty = no text conditioning
    clip_output_dim: int | None = None       # None = use cross_attention_dim
    default_language_instruction: str = ""   # Fallback if no "task" key in batch
    cfg_drop_rate: float = 0.1              # Probability of replacing text with null during training
    cfg_guidance_weight: float = 1.0        # 1.0 = no guidance (conditional only)
    posterior_temperature: float = 1.0      # Softmax temperature applied to posterior logits at inference. 1.0 = no change.
    use_full_text_sequence: bool = False    # False = pooled CLS, True = full 77-token sequence

    # Vision backbone (torchvision ResNet name, e.g. "resnet18")
    vision_backbone: str = "resnet18"
    crop_shape: tuple[int, int] | None = (84, 84)
    crop_is_random: bool = True
    pretrained_backbone_weights: str | None = None
    use_group_norm: bool = True
    spatial_softmax_num_keypoints: int = 32
    use_separate_rgb_encoder_per_camera: bool = False

    # Flow matching time embedding
    fm_time_embed_dim: int = 256
    fm_min_period: float = 4e-3
    fm_max_period: float = 4.0

    # State AdaLN injection
    inject_state_into_adaln: bool = False   # False = off (backward compat)
    state_adaln_dim: int = 256              # Projected state dim for AdaLN concat

    # Training
    lr: float = 1e-4
    weight_decay: float = 1e-6
    grad_clip_norm: float = 1.0
    scheduler_name: str = "cosine"
    scheduler_warmup_steps: int = 500

    def __post_init__(self):
        super().__post_init__()

        if self.drop_n_last_frames < 0:
            self.drop_n_last_frames = max(0, self.horizon - self.n_action_steps - self.n_obs_steps + 1)

        if self.hidden_size % self.num_attention_heads != 0:
            raise ValueError(
                f"hidden_size ({self.hidden_size}) must be divisible by "
                f"num_attention_heads ({self.num_attention_heads})"
            )
        if self.num_layers <= 0:
            raise ValueError(f"num_layers must be positive, got {self.num_layers}")
        if self.num_integration_steps <= 0:
            raise ValueError(f"num_integration_steps must be positive, got {self.num_integration_steps}")
        if self.ode_solver_method not in ["euler", "midpoint", "dopri5"]:
            raise ValueError(f"ode_solver_method must be euler/midpoint/dopri5, got {self.ode_solver_method}")
        if self.fm_min_period >= self.fm_max_period:
            raise ValueError(f"fm_min_period ({self.fm_min_period}) must be < fm_max_period ({self.fm_max_period})")
        if self.guidance_weight_max < 0:
            raise ValueError(f"guidance_weight_max must be >= 0, got {self.guidance_weight_max}")
        if self.guidance_num_steps <= 0:
            raise ValueError(f"guidance_num_steps must be positive, got {self.guidance_num_steps}")
        if self.clip_model_name:
            effective_clip_dim = self.clip_output_dim if self.clip_output_dim is not None else self.cross_attention_dim
            if effective_clip_dim != self.cross_attention_dim:
                raise ValueError(
                    f"clip_output_dim ({effective_clip_dim}) must equal "
                    f"cross_attention_dim ({self.cross_attention_dim}) for text-obs concatenation"
                )
        if not (0.0 <= self.cfg_drop_rate < 1.0):
            raise ValueError(f"cfg_drop_rate must be in [0, 1), got {self.cfg_drop_rate}")
        if self.cfg_guidance_weight < 0:
            raise ValueError(f"cfg_guidance_weight must be >= 0, got {self.cfg_guidance_weight}")
        if self.posterior_temperature <= 0:
            raise ValueError(f"posterior_temperature must be > 0, got {self.posterior_temperature}")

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
