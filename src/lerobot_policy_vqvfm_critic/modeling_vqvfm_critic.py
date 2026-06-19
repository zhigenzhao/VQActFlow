"""VQVFM Critic Policy: contrastive feasibility critic training with frozen VQVAE and VFM RgbEncoder."""

import itertools

import einops
import torch
import torch.nn.functional as F
from torch import Tensor
from torch.utils.data import DataLoader

from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.pretrained import PreTrainedPolicy
from lerobot.utils.constants import ACTION, OBS_ENV_STATE, OBS_IMAGES, OBS_STATE

from lerobot_policy_vqvae_action_tokenizer import VQVAEActionTokenizerPolicy
from lerobot_policy_vqvfm import VQVFMPolicy
from lerobot_policy_vqvfm_critic.configuration_vqvfm_critic import VQVFMCriticConfig
from vfm_shared import CLIPLanguageEncoder, CodebookSpaceCritic


class VQVFMCriticPolicy(PreTrainedPolicy):
    """Training-only policy for contrastive feasibility critic.

    Loads a frozen VQVAE (for action discretization) and frozen RgbEncoder(s)
    from a trained VFM (for image observation encoding). Trains a
    CodebookSpaceCritic using InfoNCE contrastive loss with multi-timestep
    noising.

    select_action() and predict_action_chunk() raise NotImplementedError
    since the critic doesn't generate actions.
    """

    config_class = VQVFMCriticConfig
    name = "vqvfm_critic"

    _VFM_INHERITED_FIELDS = (
        "vision_backbone", "crop_shape", "crop_is_random",
        "pretrained_backbone_weights", "use_group_norm",
        "spatial_softmax_num_keypoints", "use_separate_rgb_encoder_per_camera",
        "cross_attention_dim",
        "clip_model_name", "clip_output_dim", "default_language_instruction",
    )

    def __init__(self, config: VQVFMCriticConfig, **kwargs):
        super().__init__(config)
        self.config = config
        self._inherit_vfm_settings(config)
        config.validate_features()

        # Load and freeze VQVAE
        self._load_vqvae(config.vqvae_repo_path)

        # Load and freeze RgbEncoder(s) from trained VFM
        self._load_vfm_rgb_encoders(config)

        # Conditionally build CLIP language encoder
        self.language_encoder = None
        if config.clip_model_name:
            self.language_encoder = CLIPLanguageEncoder(
                model_name=config.clip_model_name,
                max_length=config.clip_max_length,
                output_dim=config.clip_output_dim,
            )

        # Compute obs_dim from config (must be after language encoder is built)
        obs_dim = self._compute_obs_dim(config)

        # Build critic
        self.critic = CodebookSpaceCritic(
            n_embed=self.n_embed,
            max_target_tokens=self.target_tokens,
            obs_dim=obs_dim,
            d_model=config.critic_d_model,
            n_heads=config.critic_n_heads,
            n_layers=config.critic_n_layers,
            dropout=config.critic_dropout,
        )

        # Failure-rollout dataset is built lazily on first forward() so we can
        # match the training batch size and avoid touching disk at __init__.
        self._failure_iter = None
        self._failure_loader_initialized = False

    def _load_vqvae(self, repo_path: str):
        """Load pretrained VQVAE and freeze it."""
        tokenizer_policy = VQVAEActionTokenizerPolicy.from_pretrained(repo_path)
        tokenizer_policy.vqvae.freeze()
        self.vqvae_policy = tokenizer_policy

        vqvae = tokenizer_policy.vqvae
        self.n_embed = vqvae.n_embed
        self.embedding_dim = vqvae.embedding_dim
        n_downsample = len(vqvae.downsample_stages)
        self.target_tokens = self.config.horizon // (2**n_downsample)

    def _inherit_vfm_settings(self, config):
        """Overwrite vision/CLIP config fields from VFM checkpoint config."""
        vfm_config = PreTrainedConfig.from_pretrained(config.vfm_repo_path)
        for field in self._VFM_INHERITED_FIELDS:
            if hasattr(vfm_config, field):
                setattr(config, field, getattr(vfm_config, field))

    def _load_vfm_rgb_encoders(self, config: VQVFMCriticConfig):
        """Load RgbEncoder(s) from trained VFM checkpoint and freeze them.

        The ResNet backbone is already task-adapted, so all parameters are frozen.
        """
        vfm_policy = VQVFMPolicy.from_pretrained(config.vfm_repo_path)

        if config.image_features:
            if config.use_separate_rgb_encoder_per_camera:
                self.rgb_encoders = vfm_policy.vqvfm.rgb_encoders
                for enc in self.rgb_encoders:
                    for p in enc.parameters():
                        p.requires_grad = False
            else:
                self.rgb_encoder = vfm_policy.vqvfm.rgb_encoder
                for p in self.rgb_encoder.parameters():
                    p.requires_grad = False

    def _compute_obs_dim(self, config: VQVFMCriticConfig) -> int:
        """Compute flat observation dimension."""
        state_dim = config.robot_state_feature.shape[0]
        obs_dim_per_step = state_dim

        if config.image_features:
            num_cameras = len(config.image_features)
            obs_dim_per_step += config.cross_attention_dim * num_cameras

        if config.env_state_feature:
            obs_dim_per_step += config.env_state_feature.shape[0]

        obs_dim = config.n_obs_steps * obs_dim_per_step

        # CLIP language features are per-sample (not per-timestep)
        if self.language_encoder is not None:
            obs_dim += self.language_encoder.output_dim

        return obs_dim

    @property
    def _vqvae(self):
        """Access the underlying VQVAE nn.Module."""
        return self.vqvae_policy.vqvae

    def _build_failure_loader(self, batch_size: int):
        """Lazily construct the failure-rollout DataLoader (Type 8 negatives).

        Loads only the action field's delta-timestamps; obs is unused since
        Type 8 pairs failure codes with the *training* obs.
        """
        from lerobot.datasets.factory import resolve_delta_timestamps
        from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata

        repo_id = self.config.failure_dataset_repo_id
        ds_meta = LeRobotDatasetMetadata(repo_id, root=self.config.failure_dataset_root)
        delta_timestamps = resolve_delta_timestamps(self.config, ds_meta)

        dataset = LeRobotDataset(
            repo_id,
            root=self.config.failure_dataset_root,
            delta_timestamps=delta_timestamps,
        )
        loader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=self.config.failure_loader_num_workers,
            drop_last=True,
            pin_memory=True,
        )
        self._failure_iter = itertools.cycle(loader)

    @staticmethod
    def _match_batch_size(t: Tensor, target_b: int) -> Tensor:
        """Truncate or repeat-pad along dim 0 so the first dim equals target_b."""
        cur = t.shape[0]
        if cur == target_b:
            return t
        if cur > target_b:
            return t[:target_b]
        # Repeat then truncate
        repeats = (target_b + cur - 1) // cur
        return t.repeat(repeats, *([1] * (t.ndim - 1)))[:target_b]

    def get_optim_params(self):
        """Critic + CLIP projection parameters."""
        params = list(self.critic.parameters())
        # CLIP projection params
        if self.language_encoder is not None and self.language_encoder.projection is not None:
            params.extend(list(self.language_encoder.projection.parameters()))
        return [
            {
                "params": params,
                "lr": self.config.lr,
                "weight_decay": self.config.weight_decay,
            }
        ]

    def reset(self):
        pass

    @torch.no_grad()
    def select_action(self, batch: dict[str, Tensor]) -> Tensor:
        raise NotImplementedError("VQVFMCritic is a training-only policy.")

    @torch.no_grad()
    def predict_action_chunk(self, batch: dict[str, Tensor]) -> Tensor:
        raise NotImplementedError("VQVFMCritic is a training-only policy.")

    def _get_language_texts(self, batch: dict) -> list[str]:
        """Extract language instruction strings from batch.

        Falls back to config.default_language_instruction if no "task" key.
        Raises ValueError if CLIP is configured but no text is available.
        """
        if "task" in batch:
            texts = batch["task"]
            if isinstance(texts, str):
                texts = [texts]
            return list(texts)

        if self.config.default_language_instruction:
            batch_size = batch[OBS_STATE].shape[0]
            return [self.config.default_language_instruction] * batch_size

        raise ValueError(
            "CLIP language encoder is configured but no 'task' key in batch "
            "and no default_language_instruction set in config."
        )

    def encode_obs(self, batch: dict[str, Tensor]) -> Tensor:
        """Encode all observation timesteps to a flat vector for the critic.

        Args:
            batch: Dictionary with OBS_STATE and optionally OBS_IMAGES, OBS_ENV_STATE.
                When CLIP is configured, also expects "task" (list[str]) or uses
                config.default_language_instruction.

        Returns:
            (B, obs_dim) flat observation vector with state + image + language features.
        """
        batch_size, n_obs_steps = batch[OBS_STATE].shape[:2]
        state_dim = batch[OBS_STATE].shape[-1]

        # Flatten state across timesteps: (B, n_obs_steps, state_dim) -> (B, n_obs_steps * state_dim)
        state_flat = batch[OBS_STATE].reshape(batch_size, n_obs_steps * state_dim)
        obs_parts = [state_flat]

        if self.config.image_features:
            obs_images = batch[OBS_IMAGES]
            # Ensure images have (B, S, N, C, H, W) shape. When n_obs_steps=1,
            # lerobot's dataset squeezes the time dim, leaving (B, N, C, H, W).
            if obs_images.ndim == 5:
                obs_images = obs_images.unsqueeze(1)

            if self.config.use_separate_rgb_encoder_per_camera:
                # (B, S, N, C, H, W) -> (N, B*S, C, H, W)
                images_per_camera = einops.rearrange(obs_images, "b s n ... -> n (b s) ...")
                img_features = []
                for encoder, cam_images in zip(self.rgb_encoders, images_per_camera):
                    feat = encoder(cam_images)
                    img_features.append(feat)
                # cat across cameras -> (B*S, num_cameras * cross_attention_dim)
                img_features = torch.cat(img_features, dim=-1)
                # -> (B, n_obs_steps * num_cameras * cross_attention_dim)
                img_features = img_features.reshape(batch_size, -1)
            else:
                # (B, S, N, C, H, W) -> (B*S*N, C, H, W)
                img_features = self.rgb_encoder(
                    einops.rearrange(obs_images, "b s n ... -> (b s n) ...")
                )
                # -> (B, n_obs_steps * num_cameras * cross_attention_dim)
                img_features = img_features.reshape(batch_size, -1)
            obs_parts.append(img_features)

        if self.config.env_state_feature:
            env_state = batch[OBS_ENV_STATE]  # (B, n_obs_steps, env_dim)
            obs_parts.append(env_state.reshape(batch_size, -1))

        # CLIP language features (appended last so we can slice them off in forward)
        if self.language_encoder is not None:
            texts = self._get_language_texts(batch)
            device = batch[OBS_STATE].device
            lang_features = self.language_encoder(texts, device)  # (B, clip_output_dim)
            obs_parts.append(lang_features)

        return torch.cat(obs_parts, dim=-1)

    def forward(self, batch: dict[str, Tensor]) -> tuple[Tensor, dict]:
        """Contrastive training step.

        Builds positive and negative (obs, code_sequence) pairs, noises them
        to random flow timesteps, and trains with InfoNCE loss.

        Returns:
            (loss, info_dict) where loss is the InfoNCE loss.
        """
        batch = dict(batch)
        if self.config.image_features:
            batch[OBS_IMAGES] = torch.stack(
                [batch[key] for key in self.config.image_features], dim=-4
            )

        # Encode observations
        obs = self.encode_obs(batch)  # (B, obs_dim)
        B = obs.shape[0]
        device = obs.device
        K = self.n_embed

        # Get ground-truth codebook indices from actions
        with torch.no_grad():
            target_actions = batch[ACTION]
            start = self.config.n_obs_steps - 1
            end = start + self.config.horizon
            action_sequence = target_actions[:, start:end]
            gt_codes = self._vqvae.encode_to_indices(action_sequence)  # (B, L)

        L = gt_codes.shape[1]

        # Build positive: one-hot codes
        x_pos = F.one_hot(gt_codes, K).float()  # (B, L, K)

        # Build synthetic negative types (Type 4 / soft-mixture removed: redundant with
        # multi-timestep noising — a soft-mix neg at flow time t equals the positive at
        # effective time t·(1-α), which the critic already learns to score correctly.)
        # Type 1 — Temporal shuffle
        perm_t = torch.randperm(L, device=device)
        x_neg1 = x_pos[:, perm_t]

        # Type 2 — Random replacement: replace neg_replace_prob fraction with random codes
        replace_mask = torch.rand(B, L, device=device) < self.config.neg_replace_prob
        random_codes = torch.randint(0, K, (B, L), device=device)
        random_onehot = F.one_hot(random_codes, K).float()
        x_neg2 = torch.where(replace_mask.unsqueeze(-1), random_onehot, x_pos)

        # Type 3 — Wrong observation: permute obs within batch
        obs_perm = torch.randperm(B, device=device)
        obs_neg3 = obs[obs_perm]  # used with x_pos

        # Type 5 — Cross-demo swap
        demo_perm = torch.randperm(B, device=device)
        x_neg5 = x_pos[demo_perm]

        # Type 8 — Failure-rollout codes paired with training obs
        x_neg8 = None
        if self.config.failure_dataset_repo_id:
            if not self._failure_loader_initialized:
                self._build_failure_loader(batch_size=B)
                self._failure_loader_initialized = True
            fail_batch = next(self._failure_iter)
            fail_actions = fail_batch[ACTION].to(device)
            fail_actions = self._match_batch_size(fail_actions, B)
            with torch.no_grad():
                fail_action_seq = fail_actions[:, start:end]
                gt_codes_fail = self._vqvae.encode_to_indices(fail_action_seq)  # (B, L)
            x_neg8 = F.one_hot(gt_codes_fail, K).float()

        # Type 9 — Same-episode wrong-phase codes paired with positive obs
        x_neg9 = None
        if self.config.temporal_neg_enabled and "action_temporal_neg" in batch:
            actions_t = batch["action_temporal_neg"].to(device)
            with torch.no_grad():
                action_t_seq = actions_t[:, start:end]
                gt_codes_t = self._vqvae.encode_to_indices(action_t_seq)  # (B, L)
            x_neg9 = F.one_hot(gt_codes_t, K).float()

        # Sample timesteps: t ~ U(t_min, t_max) per batch element
        t = (
            torch.rand(B, device=device) * (self.config.critic_t_max - self.config.critic_t_min)
            + self.config.critic_t_min
        )
        t_expanded = t.view(B, 1, 1)

        # Noise all samples: x_noised = (1-t)*uniform + t*x_clean
        uniform = 1.0 / K

        x_pos_noised = (1 - t_expanded) * uniform + t_expanded * x_pos
        x_neg1_noised = (1 - t_expanded) * uniform + t_expanded * x_neg1
        x_neg2_noised = (1 - t_expanded) * uniform + t_expanded * x_neg2
        x_pos_for_neg3 = (1 - t_expanded) * uniform + t_expanded * x_pos  # same codes, wrong obs
        x_neg5_noised = (1 - t_expanded) * uniform + t_expanded * x_neg5

        # Score all samples through critic
        score_pos = self.critic(obs, x_pos_noised, t)          # (B, 1)
        score_neg1 = self.critic(obs, x_neg1_noised, t)        # (B, 1)
        score_neg2 = self.critic(obs, x_neg2_noised, t)        # (B, 1)
        score_neg3 = self.critic(obs_neg3, x_pos_for_neg3, t)  # (B, 1) wrong obs
        score_neg5 = self.critic(obs, x_neg5_noised, t)        # (B, 1)

        all_scores = [score_pos, score_neg1, score_neg2, score_neg3, score_neg5]
        all_neg_scores = [score_neg1, score_neg2, score_neg3, score_neg5]
        per_type_neg_scores = {
            "neg1_temporal_shuffle": score_neg1,
            "neg2_random_replace": score_neg2,
            "neg3_wrong_obs": score_neg3,
            "neg5_cross_demo": score_neg5,
        }

        if x_neg8 is not None:
            x_neg8_noised = (1 - t_expanded) * uniform + t_expanded * x_neg8
            score_neg8 = self.critic(obs, x_neg8_noised, t)
            all_scores.append(score_neg8)
            all_neg_scores.append(score_neg8)
            per_type_neg_scores["neg8_failure_rollout"] = score_neg8

        if x_neg9 is not None:
            x_neg9_noised = (1 - t_expanded) * uniform + t_expanded * x_neg9
            score_neg9 = self.critic(obs, x_neg9_noised, t)
            all_scores.append(score_neg9)
            all_neg_scores.append(score_neg9)
            per_type_neg_scores["neg9_temporal_perturb"] = score_neg9

        # Language-decoupled negatives (types 6 & 7) — only when CLIP is active
        if self.language_encoder is not None:
            clip_dim = self.language_encoder.output_dim
            visual_obs = obs[:, :-clip_dim]   # state + image features
            lang_obs = obs[:, -clip_dim:]     # CLIP features

            # Type 6 — Wrong language, correct vision
            obs_neg6 = torch.cat([visual_obs, lang_obs[torch.randperm(B, device=device)]], dim=-1)
            score_neg6 = self.critic(obs_neg6, x_pos_noised, t)
            all_scores.append(score_neg6)
            all_neg_scores.append(score_neg6)
            per_type_neg_scores["neg6_wrong_language"] = score_neg6

            # Type 7 — Wrong vision, correct language
            obs_neg7 = torch.cat([visual_obs[torch.randperm(B, device=device)], lang_obs], dim=-1)
            score_neg7 = self.critic(obs_neg7, x_pos_noised, t)
            all_scores.append(score_neg7)
            all_neg_scores.append(score_neg7)
            per_type_neg_scores["neg7_wrong_vision"] = score_neg7

        # InfoNCE loss
        # logits shape: (B, 1 + N_neg). N_neg = 4 synthetic + (2 if CLIP) + (1 if failure) + (1 if temporal).
        logits = torch.cat(all_scores, dim=-1)
        logits = logits / self.config.infonce_temperature
        labels = torch.zeros(B, dtype=torch.long, device=device)  # positive is index 0
        loss = F.cross_entropy(logits, labels)

        # Metrics
        with torch.no_grad():
            neg_scores = torch.stack(all_neg_scores, dim=-1)  # (B, 1, N_neg)
            max_neg = neg_scores.squeeze(1).max(dim=-1).values  # (B,)
            accuracy = (score_pos.squeeze(-1) > max_neg).float().mean().item()
            score_pos_flat = score_pos.squeeze(-1)

        info = {
            "infonce_loss": loss.item(),
            "accuracy": accuracy,
            "score_pos_mean": score_pos.mean().item(),
            "score_neg_mean": torch.cat(all_neg_scores, dim=0).mean().item(),
        }

        # Per-type accuracy: how often does the positive outscore each individual negative.
        with torch.no_grad():
            for name, neg in per_type_neg_scores.items():
                acc_k = (score_pos_flat > neg.squeeze(-1)).float().mean().item()
                info[f"acc_{name}"] = acc_k
                info[f"score_{name}_mean"] = neg.mean().item()

            if self.config.temporal_neg_enabled and "temporal_pair_fallback" in batch:
                info["temporal_pair_fallback_frac"] = batch["temporal_pair_fallback"].float().mean().item()

        return loss, info
