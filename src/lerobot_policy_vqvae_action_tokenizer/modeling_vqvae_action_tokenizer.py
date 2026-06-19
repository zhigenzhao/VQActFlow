"""VQVAEActionTokenizer policy: standalone VQVAE training for action discretization."""

import torch
import torch.nn.functional as F
from torch import Tensor

from lerobot.policies.pretrained import PreTrainedPolicy
from lerobot.utils.constants import ACTION

from lerobot_policy_vqvae_action_tokenizer.configuration_vqvae_action_tokenizer import (
    VQVAEActionTokenizerConfig,
)
from vfm_shared import VQVAE


class VQVAEActionTokenizerPolicy(PreTrainedPolicy):
    """Standalone VQVAE training policy for action tokenization.

    This policy trains a VQVAE to discretize continuous action sequences.
    It is a training-only policy: select_action() and predict_action_chunk()
    raise NotImplementedError since the tokenizer doesn't generate actions.

    After training, save the checkpoint and load it in VQVFM/VQDFM via
    their `vqvae_repo_path` config field.
    """

    config_class = VQVAEActionTokenizerConfig
    name = "vqvae_action_tokenizer"

    def __init__(self, config: VQVAEActionTokenizerConfig, **kwargs):
        super().__init__(config)
        self.config = config

        action_dim = config.action_feature.shape[0]

        self.vqvae = VQVAE(
            action_dim=action_dim,
            embedding_dim=config.vqvae_embedding_dim,
            n_embed=config.vqvae_n_embed,
            encoder_channels=config.vqvae_encoder_channels,
            downsample_stages=config.vqvae_downsample_stages,
            num_res_blocks=config.vqvae_num_res_blocks,
            num_attention_heads=config.vqvae_num_attention_heads,
            dropout=config.vqvae_dropout,
            num_groups=config.vqvae_num_groups,
            use_cosine_sim=config.vqvae_use_cosine_sim,
            threshold_ema_dead_code=config.vqvae_threshold_ema_dead_code,
            kmeans_init=config.vqvae_kmeans_init,
            commitment_weight=config.vqvae_commitment_beta,
        )

    def get_optim_params(self):
        return [
            {
                "params": list(self.vqvae.parameters()),
                "lr": self.config.lr,
                "weight_decay": self.config.weight_decay,
            }
        ]

    def reset(self):
        pass

    @torch.no_grad()
    def select_action(self, batch: dict[str, Tensor]) -> Tensor:
        raise NotImplementedError("VQVAEActionTokenizer is a training-only policy.")

    @torch.no_grad()
    def predict_action_chunk(self, batch: dict[str, Tensor]) -> Tensor:
        raise NotImplementedError("VQVAEActionTokenizer is a training-only policy.")

    def forward(self, batch: dict[str, Tensor]) -> tuple[Tensor, dict]:
        """Train VQVAE on action sequences.

        Returns:
            (loss, info_dict) where loss = recon_loss + vq_loss
        """
        target_actions = batch[ACTION]  # (B, total_steps, action_dim)

        start = self.config.n_obs_steps - 1
        end = start + self.config.horizon
        action_sequence = target_actions[:, start:end]  # (B, horizon, action_dim)

        _, indices, vq_loss, recon_loss = self.vqvae(action_sequence)

        loss = recon_loss + vq_loss

        # Monitoring metrics
        flat_indices = indices.flatten()
        unique_codes = torch.unique(flat_indices)
        codebook_utilization = len(unique_codes) / self.config.vqvae_n_embed

        one_hot = F.one_hot(flat_indices, num_classes=self.config.vqvae_n_embed).float()
        avg_probs = one_hot.mean(dim=0)
        perplexity = torch.exp(-torch.sum(avg_probs * torch.log(avg_probs + 1e-10)))

        info = {
            "recon_loss": recon_loss.item(),
            "vq_loss": vq_loss.item(),
            "codebook_utilization": codebook_utilization,
            "perplexity": perplexity.item(),
        }

        return loss, info
