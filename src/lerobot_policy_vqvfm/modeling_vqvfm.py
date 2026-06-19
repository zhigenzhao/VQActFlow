"""VQVFM Policy: Variational Flow Matching with frozen VQVAE and DiT backbone."""

import math
import os
from collections import deque
from pathlib import Path

import einops
import torch
import torch.autograd as autograd
import torch.nn as nn
import torch.nn.functional as F
from flow_matching.path import CondOTProbPath
from flow_matching.solver import ODESolver
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file, save_file
from torch import Tensor

from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.pretrained import PreTrainedPolicy
from lerobot.policies.utils import get_device_from_parameters, log_model_loading_keys, populate_queues
from lerobot.utils.constants import ACTION, OBS_ENV_STATE, OBS_IMAGES, OBS_STATE

from lerobot_policy_vqvae_action_tokenizer import VQVAEActionTokenizerPolicy
from lerobot_policy_vqvfm.configuration_vqvfm import VQVFMConfig
from lerobot_policy_vqvfm.vfm_dit_blocks import CFGVFMDiTWrapper, VFMDiT, VFMDiTWrapper
from vfm_shared import CLIPLanguageEncoder, RgbEncoder
from vfm_shared.simplex_utils import project_onto_simplex


class VQVFMPolicy(PreTrainedPolicy):
    """VQVFM Policy: frozen VQVAE + Variational Flow Matching DiT.

    Predicts categorical distribution over codebook indices while using
    continuous ODE transport dynamics. Cross-entropy loss provides discrete
    supervision; continuous ODE provides geometry-aware transport.
    """

    config_class = VQVFMConfig
    name = "vqvfm"

    def __init__(self, config: VQVFMConfig, **kwargs):
        super().__init__(config)
        config.validate_features()
        self.config = config

        self._queues = None
        self.vqvfm = VQVFMModel(config)
        self.reset()

    def _save_pretrained(self, save_directory):
        """Override to use save_file (dict-based) instead of save_model_as_safetensor.

        CLIP's internally shared/tied tensors cause safetensors to fail on
        shared memory. We deduplicate by data_ptr before saving.
        """
        self.config._save_pretrained(save_directory)
        model_to_save = self.module if hasattr(self, "module") else self
        state_dict = model_to_save.state_dict()

        # Deduplicate tensors that share memory (e.g. CLIP tied weights).
        # Keep the first key for each unique data_ptr.
        seen_ptrs: dict[int, str] = {}
        deduped = {}
        for key, tensor in state_dict.items():
            ptr = tensor.data_ptr()
            if ptr not in seen_ptrs:
                seen_ptrs[ptr] = key
                deduped[key] = tensor
            else:
                # Save a clone so safetensors sees distinct memory
                deduped[key] = tensor.clone()

        save_file(deduped, str(Path(save_directory) / "model.safetensors"))

    @classmethod
    def _load_as_safetensor(cls, model, model_file, map_location, strict):
        """Override to use load_file + load_state_dict instead of load_model_as_safetensor.

        Same workaround used in _load_critic — CLIP's shared tensors cause
        safetensors' model-level load to fail.
        """
        state_dict = load_file(model_file, device=str(map_location))
        missing, unexpected = model.load_state_dict(state_dict, strict=strict)
        log_model_loading_keys(missing, unexpected)
        return model

    def get_optim_params(self):
        """Return trainable parameters (DiT + vision encoder + text projection, NOT frozen VQVAE/CLIP)."""
        params = list(self.vqvfm.dit.parameters())
        params.extend(list(self.vqvfm.obs_projection.parameters()))

        if self.config.image_features:
            if self.config.use_separate_rgb_encoder_per_camera:
                params.extend(list(self.vqvfm.rgb_encoders.parameters()))
            else:
                params.extend(list(self.vqvfm.rgb_encoder.parameters()))

        if self.vqvfm.text_encoder is not None:
            if self.vqvfm.text_encoder.projection is not None:
                params.extend(list(self.vqvfm.text_encoder.projection.parameters()))

        param_groups = [
            {
                "params": params,
                "lr": self.config.lr,
                "weight_decay": self.config.weight_decay,
            }
        ]

        # Null embedding in separate group with no weight decay
        if self.vqvfm.text_encoder is not None:
            param_groups.append({
                "params": [self.vqvfm.text_encoder.null_text_embedding],
                "lr": self.config.lr,
                "weight_decay": 0.0,
            })

        return param_groups

    def reset(self):
        self._queues = {
            "observation.state": deque(maxlen=self.config.n_obs_steps),
            "action": deque(maxlen=self.config.n_action_steps),
        }
        if self.config.image_features:
            self._queues["observation.images"] = deque(maxlen=self.config.n_obs_steps)
        if self.config.env_state_feature:
            self._queues["observation.environment_state"] = deque(maxlen=self.config.n_obs_steps)

    @torch.no_grad()
    def predict_action_chunk(self, batch: dict[str, Tensor]) -> Tensor:
        self.vqvfm.load_critic_if_needed()
        if ACTION in batch:
            batch.pop(ACTION)

        if self.config.image_features:
            batch = dict(batch)
            batch[OBS_IMAGES] = torch.stack([batch[key] for key in self.config.image_features], dim=-4)

        self._queues = populate_queues(self._queues, batch)
        prepared_batch = {k: torch.stack(list(self._queues[k]), dim=1) for k in batch if k in self._queues}
        # Pass language task strings through (not a tensor, so not in queues)
        if "task" in batch:
            prepared_batch["task"] = batch["task"]
        return self.vqvfm.generate_actions(prepared_batch)

    @torch.no_grad()
    def select_action(self, batch: dict[str, Tensor]) -> Tensor:
        self.vqvfm.load_critic_if_needed()
        if ACTION in batch:
            batch.pop(ACTION)

        if self.config.image_features:
            batch = dict(batch)
            batch[OBS_IMAGES] = torch.stack([batch[key] for key in self.config.image_features], dim=-4)

        self._queues = populate_queues(self._queues, batch)

        if len(self._queues[ACTION]) == 0:
            prepared_batch = {
                k: torch.stack(list(self._queues[k]), dim=1) for k in batch if k in self._queues
            }
            # Pass language task strings through (not a tensor, so not in queues)
            if "task" in batch:
                prepared_batch["task"] = batch["task"]
            actions = self.vqvfm.generate_actions(prepared_batch)
            self._queues[ACTION].extend(actions.transpose(0, 1))

        return self._queues[ACTION].popleft()

    def forward(self, batch: dict[str, Tensor]) -> tuple[Tensor, dict]:
        batch = dict(batch)
        if self.config.image_features:
            batch[OBS_IMAGES] = torch.stack([batch[key] for key in self.config.image_features], dim=-4)

        loss = self.vqvfm.compute_vfm_loss(batch)
        return loss, {}


class VQVFMModel(nn.Module):
    """Core VQVFM model: frozen VQVAE + VFM DiT + vision encoder."""

    def __init__(self, config: VQVFMConfig):
        super().__init__()
        self.config = config

        # Load and freeze VQVAE from checkpoint
        self.vqvae = self._load_vqvae(config.vqvae_repo_path)
        vqvae_config = self.vqvae.vqvae  # the actual VQVAE nn.Module

        # Read VQVAE architecture from loaded model
        self.n_embed = vqvae_config.n_embed
        self.embedding_dim = vqvae_config.embedding_dim
        n_downsample = len(vqvae_config.downsample_stages)
        self.target_tokens = config.horizon // (2**n_downsample)

        # Build observation encoder
        self._build_observation_encoder(config)

        # Build VFM DiT
        self.dit = VFMDiT(
            embedding_dim=self.embedding_dim,
            hidden_size=config.hidden_size,
            num_layers=config.num_layers,
            num_attention_heads=config.num_attention_heads,
            cross_attention_dim=config.cross_attention_dim,
            attention_dropout=config.attention_dropout,
            n_embed=self.n_embed,
            max_tokens=self.target_tokens,
            fm_time_embed_dim=config.fm_time_embed_dim,
            fm_min_period=config.fm_min_period,
            fm_max_period=config.fm_max_period,
            state_adaln_dim_input=self._state_adaln_input_dim,
            state_adaln_dim=config.state_adaln_dim if config.inject_state_into_adaln else 0,
        )

        self.flow_path = CondOTProbPath()

        # Text encoder for classifier-free guidance
        self.text_encoder = None
        if config.clip_model_name:
            clip_output_dim = config.clip_output_dim if config.clip_output_dim is not None else config.cross_attention_dim
            self.text_encoder = CLIPLanguageEncoder(
                model_name=config.clip_model_name,
                max_length=77,
                output_dim=clip_output_dim,
                use_full_sequence=config.use_full_text_sequence,
            )

        # Critic is loaded after VFM weights via load_critic_if_needed(),
        # to avoid safetensors shared-tensor errors with CLIP during
        # the outer from_pretrained() call.
        self.critic_policy = None
        self._pending_critic_repo_path = (
            config.critic_repo_path if config.critic_repo_path and config.guidance_weight_max > 0 else ""
        )

    def load_critic_if_needed(self):
        """Deferred critic loading — call after VFM weights are loaded."""
        if self._pending_critic_repo_path and self.critic_policy is None:
            # Exit inference_mode so critic parameters are normal tensors
            # (needed for autograd in guided generation)
            with torch.inference_mode(False):
                self.critic_policy = self._load_critic(self._pending_critic_repo_path)
            self._pending_critic_repo_path = ""

    def _load_critic(self, repo_path: str):
        """Load pretrained critic policy and freeze all parameters.

        Uses load_file + load_state_dict instead of load_model to avoid
        safetensors errors with CLIP's shared/tied weights.
        """
        from lerobot_policy_vqvfm_critic import VQVFMCriticPolicy

        # Load config and construct model
        critic_config = PreTrainedConfig.from_pretrained(repo_path)
        critic_policy = VQVFMCriticPolicy(critic_config)

        # Resolve safetensors file path
        model_id = str(repo_path)
        if os.path.isdir(model_id):
            model_file = os.path.join(model_id, "model.safetensors")
        else:
            model_file = hf_hub_download(repo_id=model_id, filename="model.safetensors")

        # Load via state_dict to avoid safetensors shared-tensor errors with CLIP
        state_dict = load_file(model_file, device="cpu")
        critic_policy.load_state_dict(state_dict, strict=False)

        # Move entire critic (including HF-initialized CLIP) to the right device
        device = get_device_from_parameters(self)
        critic_policy.to(device)

        for p in critic_policy.parameters():
            p.requires_grad = False
        critic_policy.eval()
        return critic_policy

    def _load_vqvae(self, repo_path: str) -> VQVAEActionTokenizerPolicy:
        """Load pretrained VQVAE and freeze it."""
        if not repo_path:
            raise ValueError("vqvae_repo_path must be set to a pretrained VQVAEActionTokenizer checkpoint")
        tokenizer_policy = VQVAEActionTokenizerPolicy.from_pretrained(repo_path)
        tokenizer_policy.vqvae.freeze()
        return tokenizer_policy

    @property
    def _vqvae(self):
        """Access the underlying VQVAE nn.Module."""
        return self.vqvae.vqvae

    def _build_observation_encoder(self, config: VQVFMConfig):
        """Build per-timestep observation encoder -> (B, n_context, cross_attention_dim)."""
        obs_dim_per_step = config.robot_state_feature.shape[0]

        if config.image_features:
            num_images = len(config.image_features)
            image_shape = next(iter(config.image_features.values())).shape

            if config.use_separate_rgb_encoder_per_camera:
                self.rgb_encoders = nn.ModuleList(
                    [
                        RgbEncoder(
                            image_shape=image_shape,
                            vision_backbone=config.vision_backbone,
                            output_dim=config.cross_attention_dim,
                            crop_shape=config.crop_shape,
                            crop_is_random=config.crop_is_random,
                            pretrained_backbone_weights=config.pretrained_backbone_weights,
                            use_group_norm=config.use_group_norm,
                            spatial_softmax_num_keypoints=config.spatial_softmax_num_keypoints,
                        )
                        for _ in range(num_images)
                    ]
                )
                obs_dim_per_step += config.cross_attention_dim * num_images
            else:
                self.rgb_encoder = RgbEncoder(
                    image_shape=image_shape,
                    vision_backbone=config.vision_backbone,
                    output_dim=config.cross_attention_dim,
                    crop_shape=config.crop_shape,
                    crop_is_random=config.crop_is_random,
                    pretrained_backbone_weights=config.pretrained_backbone_weights,
                    use_group_norm=config.use_group_norm,
                    spatial_softmax_num_keypoints=config.spatial_softmax_num_keypoints,
                )
                obs_dim_per_step += config.cross_attention_dim * num_images

        if config.env_state_feature:
            obs_dim_per_step += config.env_state_feature.shape[0]

        # MLP projecting per-timestep features to cross_attention_dim
        self.obs_projection = nn.Sequential(
            nn.Linear(obs_dim_per_step, config.cross_attention_dim),
            nn.ReLU(),
            nn.Linear(config.cross_attention_dim, config.cross_attention_dim),
        )

        # State AdaLN: flat state dim for the projection inside VFMDiT
        self._state_adaln_input_dim = 0
        if config.inject_state_into_adaln:
            self._state_adaln_input_dim = config.n_obs_steps * config.robot_state_feature.shape[0]

    def _encode_state_for_adaln(self, batch: dict[str, Tensor]) -> Tensor | None:
        """Flatten proprioceptive state for AdaLN injection.

        Returns:
            (B, n_obs_steps * state_dim) or None if state AdaLN is disabled.
        """
        if self._state_adaln_input_dim == 0:
            return None
        state = batch[OBS_STATE]  # (B, n_obs_steps, state_dim)
        return state.reshape(state.shape[0], -1)

    def _encode_visual_obs(self, batch: dict[str, Tensor]) -> Tensor:
        """Encode visual/state observations to cross-attention context.

        ``(B, n_obs_steps, cross_attention_dim)`` — state+images projected per-timestep.
        """
        batch_size, n_obs_steps = batch[OBS_STATE].shape[:2]

        if self.config.image_features:
            images = batch[OBS_IMAGES]
            # Ensure images have (B, S, N, C, H, W) shape. When n_obs_steps=1,
            # lerobot's dataset squeezes the time dim, leaving (B, N, C, H, W).
            if images.ndim == 5:
                images = images.unsqueeze(1)  # (B, N, C, H, W) -> (B, 1, N, C, H, W)

        obs_features = [batch[OBS_STATE]]

        if self.config.image_features:
            if self.config.use_separate_rgb_encoder_per_camera:
                images_per_camera = einops.rearrange(images, "b s n ... -> n (b s) ...")
                img_features = []
                for encoder, cam_imgs in zip(self.rgb_encoders, images_per_camera):
                    img_features.append(encoder(cam_imgs))
                img_features = torch.cat(img_features, dim=-1)
                img_features = einops.rearrange(
                    img_features, "(b s) d -> b s d", b=batch_size, s=n_obs_steps
                )
            else:
                img_features = self.rgb_encoder(
                    einops.rearrange(images, "b s n ... -> (b s n) ...")
                )
                img_features = einops.rearrange(
                    img_features,
                    "(b s n) d -> b s (n d)",
                    b=batch_size,
                    s=n_obs_steps,
                    n=len(self.config.image_features),
                )
            obs_features.append(img_features)

        if self.config.env_state_feature:
            obs_features.append(batch[OBS_ENV_STATE])

        obs_encoding = torch.cat(obs_features, dim=-1)  # (B, n_obs_steps, obs_dim_per_step)
        obs_encoding = self.obs_projection(obs_encoding)  # (B, n_obs_steps, cross_attention_dim)
        return obs_encoding

    def _encode_observations(self, batch: dict[str, Tensor], text_features: Tensor | None = None) -> Tensor:
        """Encode observations, optionally concatenating text features along seq dim.

        Args:
            batch: Observation batch.
            text_features: (B, n_text, cross_attention_dim) text features to concatenate, or None.
                Pooled mode: n_text=1. Full sequence mode: n_text=77.

        Returns:
            (B, n_obs_steps + n_text, cross_attention_dim) observation encoding.
        """
        obs_encoding = self._encode_visual_obs(batch)
        if text_features is not None:
            obs_encoding = torch.cat([obs_encoding, text_features], dim=1)
        return obs_encoding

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

    def compute_vfm_loss(self, batch: dict[str, Tensor]) -> Tensor:
        """Compute VFM cross-entropy loss with optional CFG dropout."""
        with torch.no_grad():
            target_actions = batch[ACTION]
            start = self.config.n_obs_steps - 1
            end = start + self.config.horizon
            action_sequence = target_actions[:, start:end]

            z = self._vqvae.encode(action_sequence)
            z_q, indices, _ = self._vqvae.quantize(z)
            x_1 = z_q  # target embeddings

        batch_size = x_1.shape[0]
        x_0 = torch.randn_like(x_1)
        t = torch.rand(batch_size, device=x_1.device)

        path_sample = self.flow_path.sample(x_0=x_0, x_1=x_1, t=t)
        x_t = path_sample.x_t

        # Text conditioning with CFG dropout
        text_features = None
        if self.text_encoder is not None:
            texts = self._get_language_texts(batch)
            device = get_device_from_parameters(self)
            text_feat = self.text_encoder(texts, device)  # (B, dim) or (B, 77, dim)
            if text_feat.ndim == 2:
                text_feat = text_feat.unsqueeze(1)  # (B, 1, dim)

            if self.training and self.config.cfg_drop_rate > 0:
                drop_mask = torch.rand(batch_size, 1, 1, device=device) < self.config.cfg_drop_rate
                null_embed = self.text_encoder.null_text_embedding  # (1, dim) or (1, 77, dim)
                if null_embed.ndim == 2:
                    null_embed = null_embed.unsqueeze(0)  # (1, 1, dim)
                text_feat = torch.where(drop_mask, null_embed, text_feat)

            text_features = text_feat

        obs_encoding = self._encode_observations(batch, text_features)
        state_flat = self._encode_state_for_adaln(batch)
        logits = self.dit(x_t, t, obs_encoding, state_flat=state_flat)

        loss = F.cross_entropy(logits.reshape(-1, self.n_embed), indices.reshape(-1))
        return loss

    @torch.no_grad()
    def generate_actions(self, batch: dict[str, Tensor]) -> Tensor:
        """Generate actions via ODE solving, optionally with CFG and/or critic guidance."""
        batch_size = batch[OBS_STATE].shape[0]
        device = get_device_from_parameters(self)

        # Encode visual observations once (shared across cond/uncond passes)
        visual_obs = self._encode_visual_obs(batch)
        state_flat = self._encode_state_for_adaln(batch)

        # Build conditional and unconditional observation encodings
        text_features_cond = None
        text_features_uncond = None
        if self.text_encoder is not None:
            texts = self._get_language_texts(batch)
            text_feat = self.text_encoder(texts, device)  # (B, dim) or (B, 77, dim)
            if text_feat.ndim == 2:
                text_feat = text_feat.unsqueeze(1)  # (B, 1, dim)
            text_features_cond = text_feat

            null_embed = self.text_encoder.null_text_embedding  # (1, dim) or (1, 77, dim)
            if null_embed.ndim == 2:
                null_embed = null_embed.unsqueeze(0)  # (1, 1, dim)
            text_features_uncond = null_embed.expand(batch_size, -1, -1)

        cfg_active = self.text_encoder is not None and self.config.cfg_guidance_weight != 1.0

        obs_cond = torch.cat([visual_obs, text_features_cond], dim=1) if text_features_cond is not None else visual_obs
        obs_uncond = torch.cat([visual_obs, text_features_uncond], dim=1) if cfg_active else None

        if self.critic_policy is not None and self.config.guidance_weight_max > 0:
            x_1 = self._generate_actions_guided(batch, obs_cond, obs_uncond, batch_size, device, state_flat=state_flat)
        else:
            codebook = self._vqvae.vq_layer.codebook
            x_0 = torch.randn(batch_size, self.target_tokens, self.embedding_dim, device=device)

            if cfg_active:
                wrapper = CFGVFMDiTWrapper(
                    self.dit, codebook, obs_cond, obs_uncond,
                    self.config.cfg_guidance_weight,
                    state_flat=state_flat,
                    temperature=self.config.posterior_temperature,
                )
            else:
                wrapper = VFMDiTWrapper(self.dit, codebook, temperature=self.config.posterior_temperature)

            solver = ODESolver(velocity_model=wrapper)

            extras = {}
            if not cfg_active:
                extras["encoder_hidden_states"] = obs_cond
            if state_flat is not None and not cfg_active:
                extras["state_flat"] = state_flat

            x_1 = solver.sample(
                x_init=x_0,
                step_size=1.0 / self.config.num_integration_steps,
                method=self.config.ode_solver_method,
                time_grid=torch.tensor([0.0, 1.0], device=device),
                **extras,
            )

        z_q, _, _ = self._vqvae.quantize(x_1)
        actions = self._vqvae.decode(z_q)

        start = self.config.n_obs_steps - 1
        end = start + self.config.n_action_steps
        return actions[:, start:end]

    def _generate_actions_guided(
        self,
        batch: dict[str, Tensor],
        obs_cond: Tensor,
        obs_uncond: Tensor | None,
        batch_size: int,
        device: torch.device,
        state_flat: Tensor | None = None,
    ) -> Tensor:
        """Manual Euler loop with critic guidance and optional CFG.

        Replaces ODESolver.sample() when guidance is active. CFG operates on
        logits (before softmax), critic operates on probs (after softmax).
        """
        config = self.config
        codebook = self._vqvae.vq_layer.codebook  # (K, embed_dim)
        K = self.n_embed
        N = config.guidance_num_steps
        dt = 1.0 / N

        cfg_active = obs_uncond is not None and config.cfg_guidance_weight != 1.0

        x_t = torch.randn(batch_size, self.target_tokens, self.embedding_dim, device=device)

        # Encode observations for critic (flat vector)
        obs_flat = self.critic_policy.encode_obs(batch)  # (B, obs_dim)

        # Read guidance start threshold from critic checkpoint
        critic_t_min = self.critic_policy.config.critic_t_min
        start_step = int(N * critic_t_min)

        # Clone once to get a normal (non-inference) tensor for autograd
        obs_flat = obs_flat.clone()

        for i in range(N):
            t_scalar = i / N
            t_tensor = torch.full((batch_size,), t_scalar, device=device)

            logits_cond = self.dit(x_t, t_tensor, obs_cond, state_flat=state_flat)  # (B, L, K)

            # CFG: combine conditional and unconditional logits
            if cfg_active:
                logits_uncond = self.dit(x_t, t_tensor, obs_uncond, state_flat=state_flat)
                logits = logits_uncond + config.cfg_guidance_weight * (logits_cond - logits_uncond)
            else:
                logits = logits_cond

            probs = F.softmax(logits / config.posterior_temperature, dim=-1)  # (B, L, K)

            if i >= start_step:
                # Exit inference_mode (which blocks autograd) then enable grad
                with torch.inference_mode(False), torch.enable_grad():
                    probs_g = probs.clone().requires_grad_(True)
                    score = self.critic_policy.critic(obs_flat, probs_g, t_tensor.clone())
                    g = autograd.grad(score.sum(), probs_g)[0]  # (B, L, K)

                # Tangent space projection (keep on simplex tangent plane)
                g = g - g.mean(dim=-1, keepdim=True)

                # Entropy-adaptive weight
                entropy = -(probs * probs.clamp(min=1e-8).log()).sum(-1).mean()
                w = config.guidance_weight_max * (1.0 - entropy / math.log(K))

                probs = project_onto_simplex(probs + w * g)

            # Compute velocity: v_t = (mu_1 - x_t) / (1 - t)
            mu_1 = torch.einsum("btk,kd->btd", probs, codebook)
            t_expanded = t_tensor.view(-1, 1, 1)
            velocity = (mu_1 - x_t) / (1 - t_expanded + 1e-6)

            x_t = x_t + dt * velocity

        return x_t
