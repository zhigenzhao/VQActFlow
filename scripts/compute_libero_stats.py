"""Compute full per-feature stats for lerobot/libero and patch stats.json.

The upstream `lerobot/libero` dataset ships a `meta/stats.json` that is missing
entries for the camera keys (`observation.images.image{,2}`), which breaks
`lerobot.datasets.factory.make_dataset` when `use_imagenet_stats=True`.

This script:
1. Instantiates one `LeRobotDataset` per worker process (pool initializer).
2. Calls lerobot's own `process_single_episode` per episode in parallel via
   `ProcessPoolExecutor` (video decoding is thread-unsafe but process-safe).
3. Aggregates per-episode stats via lerobot's own `aggregate_stats`.
4. Merges the result with the existing stats.json and writes it back in place.

Usage:
    .venv/bin/python scripts/compute_libero_stats.py [--workers 16]
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import logging
import os
import shutil
import time
from pathlib import Path

import numpy as np
from tqdm import tqdm

from lerobot.datasets.compute_stats import aggregate_stats
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.datasets.utils import write_stats
from lerobot.datasets.v30.augment_dataset_quantile_stats import process_single_episode

REPO_ID = "lerobot/libero"

# Per-process dataset handle, initialized once per worker.
_WORKER_DATASET: LeRobotDataset | None = None


def _init_worker(repo_id: str) -> None:
    """Pool initializer: instantiate a LeRobotDataset in each worker process."""
    global _WORKER_DATASET
    # Silence lerobot's per-episode INFO spam from the worker.
    logging.getLogger().setLevel(logging.WARNING)
    _WORKER_DATASET = LeRobotDataset(repo_id=repo_id)


def _process_episode(episode_idx: int) -> tuple[int, dict]:
    assert _WORKER_DATASET is not None, "worker not initialized"
    stats = process_single_episode(_WORKER_DATASET, episode_idx)
    return episode_idx, stats


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--workers",
        type=int,
        default=min(16, (os.cpu_count() or 4)),
        help="Number of worker processes",
    )
    parser.add_argument(
        "--limit-episodes",
        type=int,
        default=None,
        help="Debug: only process first N episodes",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )

    logging.info("Loading dataset %s in main process (for metadata only)", REPO_ID)
    dataset = LeRobotDataset(repo_id=REPO_ID)
    root = dataset.meta.root
    stats_path = root / "meta" / "stats.json"

    num_episodes = dataset.num_episodes
    if args.limit_episodes is not None:
        num_episodes = min(num_episodes, args.limit_episodes)

    logging.info("root=%s", root)
    logging.info(
        "num_episodes=%d (processing %d) num_frames=%d camera_keys=%s",
        dataset.num_episodes,
        num_episodes,
        dataset.num_frames,
        dataset.meta.camera_keys,
    )
    logging.info("Using %d worker processes", args.workers)

    backup_path = stats_path.with_suffix(".json.bak")
    if stats_path.exists() and not backup_path.exists():
        shutil.copy2(stats_path, backup_path)
        logging.info("Backed up existing stats.json to %s", backup_path)

    with stats_path.open() as f:
        existing = json.load(f)
    logging.info("existing stats keys: %s", sorted(existing.keys()))

    # Parallel per-episode compute.
    t0 = time.time()
    episode_results: dict[int, dict] = {}
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=_init_worker,
        initargs=(REPO_ID,),
    ) as executor:
        futures = {
            executor.submit(_process_episode, ep_idx): ep_idx
            for ep_idx in range(num_episodes)
        }
        with tqdm(total=num_episodes, desc="episodes") as pbar:
            for future in concurrent.futures.as_completed(futures):
                ep_idx, ep_stats = future.result()
                episode_results[ep_idx] = ep_stats
                pbar.update(1)

    # Preserve deterministic episode order for aggregation.
    episode_stats_list = [episode_results[i] for i in range(num_episodes)]
    elapsed = time.time() - t0
    logging.info(
        "Per-episode compute done in %.1fs (%.1f min)", elapsed, elapsed / 60
    )

    logging.info("Aggregating stats from %d episodes", len(episode_stats_list))
    new_stats = aggregate_stats(episode_stats_list)
    logging.info("new stats keys: %s", sorted(new_stats.keys()))

    # Merge: newly computed values win, preserve any legacy keys in old file.
    merged: dict[str, dict] = {}
    for key, feat_stats in new_stats.items():
        merged[key] = feat_stats
    for key, feat_stats in existing.items():
        if key not in merged:
            merged[key] = {k: np.asarray(v) for k, v in feat_stats.items()}

    logging.info("merged stats keys: %s", sorted(merged.keys()))

    write_stats(merged, root)
    logging.info("Wrote patched stats.json to %s", stats_path)

    # Sanity check.
    with stats_path.open() as f:
        verify = json.load(f)
    for cam in dataset.meta.camera_keys:
        assert cam in verify, f"{cam} missing after write"
        ks = set(verify[cam].keys())
        required = {"mean", "std", "min", "max", "count"}
        missing = required - ks
        if missing:
            logging.warning("%s missing keys after write: %s", cam, missing)
        else:
            logging.info("%s OK, keys=%s", cam, sorted(ks))


if __name__ == "__main__":
    main()
