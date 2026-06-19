"""Wrapper for lerobot-train that wires temporal-pair sampling into the dataset.

Mirrors scripts/eval.py: pre-imports VFM policy plugins, then monkey-patches
``lerobot.datasets.factory.make_dataset`` so that when the loaded policy config
has ``temporal_neg_enabled=True``, the constructed ``LeRobotDataset`` is wrapped
with ``TemporalPairDatasetWrapper``. The wrapper adds an ``action_temporal_neg``
field per sample, drawn from a different time window of the same episode.

It also patches ``lerobot.processor.converters._extract_complementary_data`` so
the temporal-pair fields survive ``batch_to_transition`` → ``transition_to_batch``
and reach the policy forward pass. Without this, lerobot's preprocessor silently
drops any batch key it doesn't recognize, and the Type-9 negatives are skipped
without warning.

For policies without ``temporal_neg_enabled`` (or set to False), this is a no-op.

Usage:
    python scripts/train_critic.py --config_path=config/<task>/vqvfm/train_critic.json
"""
from vfm_shared import patch_libero_paths

patch_libero_paths()

import lerobot_policy_vqvfm  # noqa: F401
import lerobot_policy_vqvfm_critic  # noqa: F401
import lerobot_policy_vqvae_action_tokenizer  # noqa: F401

from lerobot_policy_vqvfm_critic.temporal_pair_dataset import TemporalPairDatasetWrapper


def _patch_make_dataset_for_temporal_pair():
    """Wrap make_dataset so the returned dataset includes temporal-pair fields when requested."""
    import lerobot.datasets.factory as factory_mod

    _original_make_dataset = factory_mod.make_dataset

    def _patched(cfg):
        dataset = _original_make_dataset(cfg)
        policy_cfg = getattr(cfg, "policy", None)
        if policy_cfg is None:
            return dataset
        if not getattr(policy_cfg, "temporal_neg_enabled", False):
            return dataset

        wrapped = TemporalPairDatasetWrapper(
            dataset=dataset,
            min_offset=policy_cfg.temporal_neg_min_offset,
            max_offset=policy_cfg.temporal_neg_max_offset,
            horizon=policy_cfg.horizon,
        )
        # Forward attributes lerobot's training loop reads off the dataset object
        # (meta, num_frames, num_episodes, fps, etc.) without re-implementing them on the wrapper.
        for attr in (
            "meta", "num_frames", "num_episodes", "fps", "stats", "features",
            "repo_id", "episodes", "hf_dataset", "delta_indices", "delta_timestamps",
        ):
            if hasattr(dataset, attr):
                try:
                    setattr(wrapped, attr, getattr(dataset, attr))
                except AttributeError:
                    pass
        return wrapped

    factory_mod.make_dataset = _patched


_TEMPORAL_PAIR_KEYS = ("action_temporal_neg", "frame_index_temporal_neg", "temporal_pair_fallback")


def _patch_complementary_data_for_temporal_pair():
    """Allow temporal-pair fields through lerobot's batch_to_transition filter.

    ``_extract_complementary_data`` only keeps ``*_is_pad``, ``task``, ``index``,
    ``task_index``, ``episode_index`` — anything else is dropped on the way into
    the processor pipeline and never reaches the policy forward. Extend it so the
    temporal-pair keys ride along in COMPLEMENTARY_DATA and get reassembled by
    ``transition_to_batch``.
    """
    import lerobot.processor.converters as converters_mod

    _original_extract = converters_mod._extract_complementary_data

    def _patched_extract(batch):
        comp = _original_extract(batch)
        for key in _TEMPORAL_PAIR_KEYS:
            if key in batch:
                comp[key] = batch[key]
        return comp

    converters_mod._extract_complementary_data = _patched_extract


if __name__ == "__main__":
    _patch_make_dataset_for_temporal_pair()
    _patch_complementary_data_for_temporal_pair()

    from lerobot.scripts.lerobot_train import main

    main()
