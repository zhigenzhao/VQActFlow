"""Dataset wrapper that injects a same-episode wrong-phase action window per sample.

Used by the VQVFM critic for Type-9 (temporal-perturbation) negatives. For each
sample at global index g (episode ep, frame f), draws a sign-flipped offset
delta from [min_offset, max_offset] and fetches a second sample at g' inside
the same episode, attaching its action sequence as ``action_temporal_neg``.
"""

from __future__ import annotations

import random

import torch
from torch.utils.data import Dataset


class TemporalPairDatasetWrapper(Dataset):
    """Wrap a LeRobotDataset to expose paired same-episode action windows.

    Each item gains:
        - ``action_temporal_neg``: action sequence from another window of the same episode
        - ``frame_index_temporal_neg``: frame_index of that second window
        - ``temporal_pair_fallback``: 1.0 if no valid offset existed (episode too short)

    The pairing is computed at __getitem__ time so each epoch sees fresh offsets.
    """

    ACTION_KEY = "action"
    FRAME_INDEX_KEY = "frame_index"
    EPISODE_INDEX_KEY = "episode_index"
    INDEX_KEY = "index"

    def __init__(
        self,
        dataset: Dataset,
        min_offset: int,
        max_offset: int,
        horizon: int,
    ):
        if min_offset <= 0 or max_offset < min_offset:
            raise ValueError(
                f"Require 0 < min_offset <= max_offset, got "
                f"min={min_offset}, max={max_offset}"
            )
        self.dataset = dataset
        self.min_offset = int(min_offset)
        self.max_offset = int(max_offset)
        self.horizon = int(horizon)
        self._episode_ranges = self._build_episode_ranges(dataset)

    @staticmethod
    def _build_episode_ranges(dataset: Dataset) -> dict[int, tuple[int, int]]:
        """Return {episode_index: (lo_global, hi_global)} where hi is exclusive.

        Uses the underlying hf_dataset to find global index bounds without
        decoding videos.
        """
        # LeRobotDataset stores `episode_index` and `index` in its hf_dataset.
        hf = getattr(dataset, "hf_dataset", None)
        if hf is None:
            # Lazy-load if needed
            ensure = getattr(dataset, "_ensure_hf_dataset_loaded", None)
            if ensure is not None:
                ensure()
            hf = getattr(dataset, "hf_dataset", None)
        if hf is None:
            raise RuntimeError(
                "TemporalPairDatasetWrapper requires a LeRobotDataset with hf_dataset loaded."
            )

        ep_idxs = hf["episode_index"]
        glob_idxs = hf["index"]
        ranges: dict[int, list[int]] = {}
        for e, g in zip(ep_idxs, glob_idxs):
            e_i = int(e.item()) if isinstance(e, torch.Tensor) else int(e)
            g_i = int(g.item()) if isinstance(g, torch.Tensor) else int(g)
            if e_i not in ranges:
                ranges[e_i] = [g_i, g_i + 1]
            else:
                if g_i < ranges[e_i][0]:
                    ranges[e_i][0] = g_i
                if g_i + 1 > ranges[e_i][1]:
                    ranges[e_i][1] = g_i + 1
        return {e: (lo, hi) for e, (lo, hi) in ranges.items()}

    def _sample_partner_index(self, ep: int, g: int) -> tuple[int, bool]:
        """Sample g' in the same episode at offset within [min_offset, max_offset].

        Returns (partner_global_index, fallback_used).
        """
        lo, hi = self._episode_ranges[ep]
        # Reserve horizon frames at the right boundary so the action window fits.
        valid_hi = max(lo + 1, hi - self.horizon)
        # If the episode is too short to admit any in-range offset, fall back to
        # any other in-episode index (or self if singleton).
        ep_len = valid_hi - lo
        if ep_len <= 1 or ep_len <= self.min_offset:
            if ep_len <= 1:
                return g, True
            g2 = random.randint(lo, valid_hi - 1)
            return g2, True

        delta = random.randint(self.min_offset, min(self.max_offset, ep_len - 1))
        sign = random.choice((-1, 1))
        g2 = g + sign * delta
        if g2 < lo or g2 >= valid_hi:
            # Flip if out of range; if still out, clamp.
            g2 = g - sign * delta
            if g2 < lo or g2 >= valid_hi:
                g2 = max(lo, min(valid_hi - 1, g2))
        return int(g2), False

    def __len__(self) -> int:
        return len(self.dataset)

    def _fetch_partner_action(self, ep: int, g2: int) -> tuple[torch.Tensor, int]:
        """Fetch the action window at global index g2 without decoding videos.

        Falls back to the full dataset[g2] if internal helpers are unavailable.
        """
        try:
            query_indices, _ = self.dataset._get_query_indices(g2, ep)
            action_indices = {self.ACTION_KEY: query_indices[self.ACTION_KEY]}
            result = self.dataset._query_hf_dataset(action_indices)
            action = result[self.ACTION_KEY]
        except (AttributeError, KeyError):
            partner = self.dataset[g2]
            action = partner[self.ACTION_KEY]
        return action, g2

    def __getitem__(self, idx) -> dict:
        item = self.dataset[idx]
        ep = int(item[self.EPISODE_INDEX_KEY].item())
        g = int(item[self.INDEX_KEY].item())

        g2, fallback = self._sample_partner_index(ep, g)
        action_partner, g2_used = self._fetch_partner_action(ep, g2)

        item["action_temporal_neg"] = action_partner
        item["frame_index_temporal_neg"] = torch.tensor(g2_used, dtype=torch.long)
        item["temporal_pair_fallback"] = torch.tensor(1.0 if fallback else 0.0)
        return item
