"""Remap the gripper dim of a LeRobot v3.0 dataset's `action` field from [0,1] to [-1,1].

Produces a corrected copy of an existing LeRobot dataset by applying the affine
transform `x -> 2x - 1` to one dim of the `action` column. Stats are updated in
closed form (no need to recompute from scratch since the transform is affine).

Designed for fixing HuggingFaceVLA-style libero datasets (e.g.
`kelvinzhaozg/libero_90_no_noops_lerobot`) whose gripper action is stored in
[0,1] while the LIBERO simulator expects [-1,1]. After running, the policy can
be retrained against the corrected dataset and no eval-time `--gripper_remap`
patch is needed.

Usage:
    python scripts/remap_dataset_gripper_action.py \\
        --input-root  ~/.cache/huggingface/lerobot/kelvinzhaozg/libero_90_no_noops_lerobot \\
        --output-root /home/kelvin/data/libero_90_no_noops_lerobot_grm

    # Optional: also push to HF Hub as a private dataset
    python scripts/remap_dataset_gripper_action.py \\
        --input-root  ~/.cache/huggingface/lerobot/kelvinzhaozg/libero_90_no_noops_lerobot \\
        --output-root /home/kelvin/data/libero_90_no_noops_lerobot_grm \\
        --hf-repo-id  kelvinzhaozg/libero_90_no_noops_lerobot_grm
"""

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


# Per-episode stats columns we need to update (affine + identity).
_AFFINE_STAT_COLS = ("stats/action/min", "stats/action/max", "stats/action/mean")
_SCALE_STAT_COL = "stats/action/std"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input-root", type=Path, required=True, help="Path to existing LeRobot dataset root")
    p.add_argument("--output-root", type=Path, required=True, help="Destination directory for the remapped dataset")
    p.add_argument("--gripper-dim", type=int, default=6, help="Index of the gripper dim in the action vector (default: 6)")
    p.add_argument("--force", action="store_true", help="Overwrite --output-root if it already exists")
    p.add_argument(
        "--hf-repo-id",
        type=str,
        default=None,
        help="If set, after the local write succeeds upload --output-root to HF Hub as a *private* dataset under this repo_id",
    )
    return p.parse_args()


def _validate_input(input_root: Path) -> None:
    for sub in ("data", "meta"):
        if not (input_root / sub).exists():
            sys.exit(f"error: --input-root missing required subdirectory: {input_root / sub}")
    for f in ("meta/info.json", "meta/stats.json", "meta/tasks.parquet"):
        if not (input_root / f).exists():
            sys.exit(f"error: --input-root missing required file: {input_root / f}")
    # videos/ is optional (e.g., *_no_image variants)


def _check_idempotence(input_root: Path, gripper_dim: int) -> dict:
    """Read meta/stats.json and refuse to run if action[gripper_dim] already looks remapped."""
    stats = json.loads((input_root / "meta" / "stats.json").read_text())
    action_min = stats["action"]["min"][gripper_dim]
    if action_min < -0.01:
        print(
            f"action.min[{gripper_dim}] = {action_min:.4f} is already negative; "
            f"the dataset appears to already be in [-1, 1] range. Nothing to do."
        )
        sys.exit(0)
    return stats


def _remap_data_parquets(input_root: Path, output_root: Path, gripper_dim: int) -> int:
    """Rewrite every data parquet, remapping action[:, gripper_dim] = 2x - 1.

    Returns the number of rows processed across all files.
    """
    paths = sorted((input_root / "data").glob("chunk-*/file-*.parquet"))
    if not paths:
        sys.exit(f"error: no data parquet files found under {input_root / 'data'}")

    total_rows = 0
    for in_path in paths:
        rel = in_path.relative_to(input_root)
        out_path = output_root / rel
        out_path.parent.mkdir(parents=True, exist_ok=True)

        table = pq.read_table(in_path)
        action_field = table.schema.field("action")

        action = np.asarray(table["action"].to_pylist(), dtype=np.float32)
        if action.ndim != 2:
            sys.exit(f"error: expected 2D action column, got shape {action.shape} in {in_path}")
        if not (0 <= gripper_dim < action.shape[1]):
            sys.exit(f"error: --gripper-dim {gripper_dim} out of range for action shape {action.shape}")

        action[:, gripper_dim] = 2.0 * action[:, gripper_dim] - 1.0

        # Build replacement column with the EXACT original type (handles both
        # variable-length list<float> and fixed_size_list<float>[7])
        new_col = pa.array(action.tolist(), type=action_field.type)
        new_table = table.set_column(table.schema.get_field_index("action"), action_field, new_col)

        pq.write_table(new_table, out_path)
        total_rows += table.num_rows
        print(f"  rewrote {rel} ({table.num_rows} rows)")

    return total_rows


def _remap_episode_stats_parquets(input_root: Path, output_root: Path, gripper_dim: int) -> None:
    """Rewrite every meta/episodes parquet, applying the closed-form stat transform."""
    paths = sorted((input_root / "meta" / "episodes").glob("chunk-*/file-*.parquet"))
    if not paths:
        print("  warning: no meta/episodes parquet files found; skipping per-episode stats")
        return

    for in_path in paths:
        rel = in_path.relative_to(input_root)
        out_path = output_root / rel
        out_path.parent.mkdir(parents=True, exist_ok=True)

        table = pq.read_table(in_path)
        present_cols = set(table.column_names)
        for col_name in (*_AFFINE_STAT_COLS, _SCALE_STAT_COL):
            if col_name not in present_cols:
                continue
            field = table.schema.field(col_name)
            arr = np.asarray(table[col_name].to_pylist(), dtype=np.float64)
            if arr.ndim != 2 or not (0 <= gripper_dim < arr.shape[1]):
                sys.exit(f"error: unexpected shape {arr.shape} for {col_name} in {in_path}")
            if col_name in _AFFINE_STAT_COLS:
                arr[:, gripper_dim] = 2.0 * arr[:, gripper_dim] - 1.0
            else:  # std: y = 2x - 1 ⇒ std(y) = 2 * std(x)
                arr[:, gripper_dim] = 2.0 * arr[:, gripper_dim]
            # Use original field type to preserve list_ vs fixed_size_list
            new_col = pa.array(arr.tolist(), type=field.type)
            table = table.set_column(table.schema.get_field_index(col_name), field, new_col)

        pq.write_table(table, out_path)
        print(f"  rewrote {rel} ({table.num_rows} episodes)")


def _remap_global_stats(input_root: Path, output_root: Path, gripper_dim: int) -> dict:
    """Apply the closed-form transform to meta/stats.json and write to the output."""
    src = input_root / "meta" / "stats.json"
    dst = output_root / "meta" / "stats.json"
    stats = json.loads(src.read_text())

    for key in ("min", "max", "mean"):
        stats["action"][key][gripper_dim] = 2.0 * stats["action"][key][gripper_dim] - 1.0
    stats["action"]["std"][gripper_dim] = 2.0 * stats["action"]["std"][gripper_dim]
    # count is unchanged

    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(stats, indent=2))
    return stats


def _copy_meta_smallfiles(input_root: Path, output_root: Path) -> None:
    """Copy meta/info.json, meta/tasks.parquet, and README.md (unchanged) to output."""
    for rel in ("meta/info.json", "meta/tasks.parquet"):
        src = input_root / rel
        dst = output_root / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
    readme = input_root / "README.md"
    if readme.exists():
        shutil.copy2(readme, output_root / "README.md")


def _copy_videos(input_root: Path, output_root: Path) -> None:
    """Full copy of the videos/ tree if present (slow but makes the output self-contained)."""
    src = input_root / "videos"
    if not src.exists():
        print("no videos/ directory in input — skipping video copy")
        return
    dst = output_root / "videos"
    print(f"copying videos/ ({sum(1 for _ in src.rglob('*.mp4'))} mp4 files) — this may take a while...")
    t0 = time.time()
    shutil.copytree(src, dst)
    print(f"  done in {time.time() - t0:.1f}s")


def _push_to_hub(output_root: Path, repo_id: str) -> None:
    """Upload the corrected dataset to HF Hub as a private dataset."""
    try:
        from huggingface_hub import HfApi
    except ImportError:
        sys.exit("error: --hf-repo-id requires `huggingface_hub` (it should already be installed via lerobot)")

    api = HfApi()
    print(f"creating private dataset repo: {repo_id}")
    api.create_repo(repo_id=repo_id, repo_type="dataset", private=True, exist_ok=True)
    print(f"uploading {output_root} to {repo_id} ...")
    t0 = time.time()
    api.upload_folder(
        folder_path=str(output_root),
        repo_id=repo_id,
        repo_type="dataset",
        commit_message="Initial upload: gripper action remapped from [0,1] to [-1,1]",
    )
    print(f"  upload completed in {time.time() - t0:.1f}s")
    print(f"  view at: https://huggingface.co/datasets/{repo_id}")


def main() -> None:
    args = parse_args()
    input_root: Path = args.input_root.expanduser().resolve()
    output_root: Path = args.output_root.expanduser().resolve()

    if input_root == output_root:
        sys.exit("error: --input-root and --output-root must differ (this script does not edit in place)")

    _validate_input(input_root)
    orig_stats = _check_idempotence(input_root, args.gripper_dim)

    if output_root.exists():
        if not args.force:
            sys.exit(f"error: --output-root already exists: {output_root} (pass --force to overwrite)")
        print(f"--force: removing existing {output_root}")
        shutil.rmtree(output_root)

    print(f"input:  {input_root}")
    print(f"output: {output_root}")
    print(f"gripper dim: {args.gripper_dim}")
    print()

    print("=== before (gripper dim) ===")
    for k in ("min", "max", "mean", "std"):
        print(f"  action.{k}[{args.gripper_dim}] = {orig_stats['action'][k][args.gripper_dim]:.6f}")
    print()

    output_root.mkdir(parents=True)
    _copy_meta_smallfiles(input_root, output_root)
    _copy_videos(input_root, output_root)

    print("rewriting data parquets ...")
    n_rows = _remap_data_parquets(input_root, output_root, args.gripper_dim)
    print(f"  total rows: {n_rows}")

    print("rewriting per-episode stats parquets ...")
    _remap_episode_stats_parquets(input_root, output_root, args.gripper_dim)

    print("rewriting meta/stats.json ...")
    new_stats = _remap_global_stats(input_root, output_root, args.gripper_dim)

    print()
    print("=== after (gripper dim) ===")
    for k in ("min", "max", "mean", "std"):
        print(f"  action.{k}[{args.gripper_dim}] = {new_stats['action'][k][args.gripper_dim]:.6f}")

    # Sanity-check the closed-form transform
    expected_min = 2.0 * orig_stats["action"]["min"][args.gripper_dim] - 1.0
    expected_max = 2.0 * orig_stats["action"]["max"][args.gripper_dim] - 1.0
    expected_mean = 2.0 * orig_stats["action"]["mean"][args.gripper_dim] - 1.0
    expected_std = 2.0 * orig_stats["action"]["std"][args.gripper_dim]
    assert abs(new_stats["action"]["min"][args.gripper_dim] - expected_min) < 1e-9
    assert abs(new_stats["action"]["max"][args.gripper_dim] - expected_max) < 1e-9
    assert abs(new_stats["action"]["mean"][args.gripper_dim] - expected_mean) < 1e-9
    assert abs(new_stats["action"]["std"][args.gripper_dim] - expected_std) < 1e-9
    print()
    print(f"local dataset written to: {output_root}")

    if args.hf_repo_id:
        print()
        _push_to_hub(output_root, args.hf_repo_id)

    print()
    print("next steps:")
    print(f"  1. Update training configs to point at the new dataset:")
    if args.hf_repo_id:
        print(f"       \"repo_id\": \"{args.hf_repo_id}\"")
    else:
        print(f"       \"repo_id\": \"{output_root}\"")
    print(f"     Files: config/libero_90/vqvfm_cfg/train_{{vqvae,vfm,critic}}.json")
    print(f"  2. Retrain VQVAE -> VFM -> critic against the corrected dataset.")
    print(f"  3. At eval time, do NOT pass --gripper_remap (the dataset is now in sim convention).")


if __name__ == "__main__":
    main()
