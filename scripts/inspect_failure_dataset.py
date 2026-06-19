"""Sanity-check a failure-rollout dataset produced by save_failure_rollouts.py.

Loads the dataset metadata and prints:
- total episodes / frames
- per-task_index episode counts
- episode-length histogram
- a one-frame action comparison vs. a reference (training) repo

Usage:
    python scripts/inspect_failure_dataset.py \\
        --failure_repo_id=kelvinzhaozg/libero_90_failures_v1 \\
        --reference_repo_id=kelvinzhaozg/libero_90
"""
from __future__ import annotations

import argparse
from collections import Counter

import numpy as np

from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--failure_repo_id", required=True)
    p.add_argument("--failure_root", default=None)
    p.add_argument("--reference_repo_id", default=None)
    p.add_argument("--reference_root", default=None)
    args = p.parse_args()

    fail_meta = LeRobotDatasetMetadata(args.failure_repo_id, root=args.failure_root)
    print(f"Failure repo: {args.failure_repo_id}")
    print(f"  total_episodes: {fail_meta.total_episodes}")
    print(f"  total_frames:   {fail_meta.total_frames}")
    print(f"  fps:            {fail_meta.fps}")
    print(f"  features:       {sorted(fail_meta.features.keys())}")

    fail_ds = LeRobotDataset(args.failure_repo_id, root=args.failure_root)
    fail_ds._ensure_hf_dataset_loaded()
    hf = fail_ds.hf_dataset

    ep_idx = [int(e) for e in hf["episode_index"]]
    task_idx = [int(t) for t in hf["task_index"]]
    ep_lengths = Counter(ep_idx)
    task_to_episodes: dict[int, set] = {}
    for e, t in zip(ep_idx, task_idx):
        task_to_episodes.setdefault(t, set()).add(e)

    print("\nPer-task_index episode counts:")
    for t in sorted(task_to_episodes):
        print(f"  task_index={t}: {len(task_to_episodes[t])} episodes")

    lens = np.array(list(ep_lengths.values()))
    print("\nEpisode length stats (frames):")
    print(f"  min={lens.min()}  max={lens.max()}  mean={lens.mean():.1f}  median={np.median(lens):.1f}")

    if args.reference_repo_id:
        ref_meta = LeRobotDatasetMetadata(args.reference_repo_id, root=args.reference_root)
        print(f"\nReference repo: {args.reference_repo_id}")
        print(f"  total_episodes: {ref_meta.total_episodes}")
        print(f"  total_frames:   {ref_meta.total_frames}")
        print(f"  fps:            {ref_meta.fps}")
        common = set(fail_meta.features) & set(ref_meta.features)
        only_fail = set(fail_meta.features) - common
        only_ref = set(ref_meta.features) - common
        if only_fail or only_ref:
            print(f"  schema diff: only_in_failure={sorted(only_fail)} only_in_reference={sorted(only_ref)}")
        else:
            print("  schema matches reference exactly.")

        ref_ds = LeRobotDataset(args.reference_repo_id, root=args.reference_root)
        sample_fail = fail_ds[0]
        sample_ref = ref_ds[0]
        if "action" in sample_fail and "action" in sample_ref:
            print("\nAction sample (first frame):")
            print(f"  failure[0].action = {sample_fail['action']}")
            print(f"  reference[0].action = {sample_ref['action']}")


if __name__ == "__main__":
    main()
