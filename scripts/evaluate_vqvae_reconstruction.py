"""VQ-VAE per-task reconstruction evaluation.

Loads a trained VQ-VAE checkpoint and dataset, runs encode → quantize → decode
on all action chunks, reports per-task reconstruction metrics and codebook usage.

Usage:
    python scripts/evaluate_vqvae_reconstruction.py \
        --vqvae_checkpoint_path checkpoints/vqvae/pretrained_model \
        --dataset_repo_id kelvinzhaozg/libero_90 \
        --batch_size 256
"""

import argparse
import json
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

import lerobot_policy_vqvae_action_tokenizer  # noqa: F401 — register plugin
from lerobot.datasets.factory import resolve_delta_timestamps
from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata
from lerobot_policy_vqvae_action_tokenizer.modeling_vqvae_action_tokenizer import (
    VQVAEActionTokenizerPolicy,
)


def parse_args():
    parser = argparse.ArgumentParser(description="VQ-VAE per-task reconstruction evaluation")
    parser.add_argument(
        "--vqvae_checkpoint_path",
        type=str,
        required=True,
        help="Path to pretrained_model dir (config.json + model.safetensors)",
    )
    parser.add_argument(
        "--dataset_repo_id",
        type=str,
        required=True,
        help='LeRobot dataset repo ID (e.g. "kelvinzhaozg/libero_90")',
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="Where to save results (default: outputs/vqvae_eval/<timestamp>)",
    )
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument(
        "--failing_tasks",
        type=str,
        default=None,
        help="Comma-separated task indices to highlight red in plots (e.g. '5,7')",
    )
    return parser.parse_args()


def build_task_mapping(dataset):
    """Build task_index -> task_name mapping from dataset metadata."""
    tasks_df = dataset.meta.tasks
    return {int(row.task_index): name for name, row in tasks_df.iterrows()}


def make_normalize_fns(dataset, device):
    """Build normalize/unnormalize functions matching lerobot MIN_MAX."""
    action_min = torch.tensor(dataset.meta.stats["action"]["min"], dtype=torch.float32, device=device)
    action_max = torch.tensor(dataset.meta.stats["action"]["max"], dtype=torch.float32, device=device)

    denom = action_max - action_min
    denom = torch.where(denom == 0, torch.tensor(1e-8, device=device), denom)

    def normalize(actions):
        return 2.0 * (actions - action_min) / denom - 1.0

    def unnormalize(actions_norm):
        return (actions_norm + 1.0) / 2.0 * denom + action_min

    return normalize, unnormalize


@torch.no_grad()
def evaluate_reconstruction(vqvae, dataloader, normalize_fn, unnormalize_fn, config, device):
    """Run encode → quantize → decode on all action chunks, accumulate per-task metrics."""
    n_obs_steps = config.n_obs_steps
    horizon = config.horizon
    start = n_obs_steps - 1
    end = start + horizon
    K = config.vqvae_n_embed

    # Per-task accumulators
    task_sum_se_norm = defaultdict(float)
    task_sum_ae_norm = defaultdict(float)
    task_max_err_norm = defaultdict(float)
    task_sum_se_raw = defaultdict(float)
    task_sum_ae_raw = defaultdict(float)
    task_max_err_raw = defaultdict(float)
    task_count = defaultdict(int)
    task_episodes = defaultdict(set)
    task_codes = defaultdict(set)
    task_per_position_codes = defaultdict(lambda: defaultdict(Counter))

    # Per-dim accumulators: sum of squared error per action dimension
    task_sum_se_per_dim_norm = defaultdict(lambda: None)
    task_sum_se_per_dim_raw = defaultdict(lambda: None)
    # Per-timestep accumulators: sum of squared error per timestep
    task_sum_se_per_step_norm = defaultdict(lambda: None)

    # Global code frequency
    global_code_counts = Counter()

    n_batches = len(dataloader)
    for batch_idx, batch in enumerate(dataloader):
        if (batch_idx + 1) % 50 == 0 or batch_idx == n_batches - 1:
            print(f"  Batch {batch_idx + 1}/{n_batches}", end="\r")
        actions = batch["action"].to(device)  # (B, total_steps, d_a)
        task_indices = batch["task_index"].to(device)  # (B,) or (B, total_steps)
        episode_indices = batch["episode_index"]  # (B,)

        # Filter padded samples
        if "action_is_pad" in batch:
            action_is_pad = batch["action_is_pad"].to(device)  # (B, total_steps)
            # Check if any action in the chunk range is padded
            chunk_pad = action_is_pad[:, start:end]
            valid = ~chunk_pad.any(dim=1)
        else:
            valid = torch.ones(actions.shape[0], dtype=torch.bool, device=device)

        if valid.sum() == 0:
            continue

        actions = actions[valid]
        task_idx_batch = task_indices[valid]
        ep_idx_batch = episode_indices[valid.cpu()]

        # Handle task_index shape — could be scalar per sample or per-timestep
        if task_idx_batch.dim() > 1:
            task_idx_batch = task_idx_batch[:, 0]

        action_seq = actions[:, start:end]  # (B, horizon, d_a)
        action_seq_norm = normalize_fn(action_seq)

        # Encode → quantize → decode
        z = vqvae.encode(action_seq_norm)
        z_q, indices, _ = vqvae.quantize(z)
        recon_norm = vqvae.decode(z_q)

        recon_raw = unnormalize_fn(recon_norm)

        # Per-sample errors
        se_norm = (action_seq_norm - recon_norm).pow(2)  # (B, H, d_a)
        ae_norm = (action_seq_norm - recon_norm).abs()
        se_raw = (action_seq - recon_raw).pow(2)
        ae_raw = (action_seq - recon_raw).abs()

        # Accumulate per task
        unique_tasks = task_idx_batch.unique()
        for tid in unique_tasks:
            tid_val = tid.item()
            mask = task_idx_batch == tid
            n = mask.sum().item()

            task_count[tid_val] += n
            task_sum_se_norm[tid_val] += se_norm[mask].sum().item()
            task_sum_ae_norm[tid_val] += ae_norm[mask].sum().item()
            task_max_err_norm[tid_val] = max(
                task_max_err_norm[tid_val], ae_norm[mask].max().item()
            )
            task_sum_se_raw[tid_val] += se_raw[mask].sum().item()
            task_sum_ae_raw[tid_val] += ae_raw[mask].sum().item()
            task_max_err_raw[tid_val] = max(
                task_max_err_raw[tid_val], ae_raw[mask].max().item()
            )

            # Per-dim MSE
            dim_se_norm = se_norm[mask].sum(dim=(0, 1))  # (d_a,)
            dim_se_raw = se_raw[mask].sum(dim=(0, 1))
            if task_sum_se_per_dim_norm[tid_val] is None:
                task_sum_se_per_dim_norm[tid_val] = dim_se_norm.cpu()
                task_sum_se_per_dim_raw[tid_val] = dim_se_raw.cpu()
            else:
                task_sum_se_per_dim_norm[tid_val] += dim_se_norm.cpu()
                task_sum_se_per_dim_raw[tid_val] += dim_se_raw.cpu()

            # Per-timestep MSE
            step_se_norm = se_norm[mask].mean(dim=2).sum(dim=0)  # (H,)
            if task_sum_se_per_step_norm[tid_val] is None:
                task_sum_se_per_step_norm[tid_val] = step_se_norm.cpu()
            else:
                task_sum_se_per_step_norm[tid_val] += step_se_norm.cpu()

            # Episodes
            ep_indices_task = ep_idx_batch[mask.cpu()].tolist()
            task_episodes[tid_val].update(ep_indices_task)

            # Codebook indices
            task_code_indices = indices[mask]  # (n, L)
            flat_codes = task_code_indices.flatten().cpu().tolist()
            task_codes[tid_val].update(flat_codes)
            global_code_counts.update(flat_codes)

            # Per-position codes
            for pos in range(task_code_indices.shape[1]):
                pos_codes = task_code_indices[:, pos].cpu().tolist()
                task_per_position_codes[tid_val][pos].update(pos_codes)

    print()  # newline after progress indicator

    # Aggregate metrics
    d_a = action_seq.shape[2]
    H = horizon
    total_elements = H * d_a

    results = {}
    for tid in sorted(task_count.keys()):
        n = task_count[tid]
        per_dim_mse_norm = (task_sum_se_per_dim_norm[tid] / (n * H)).tolist()
        per_dim_mse_raw = (task_sum_se_per_dim_raw[tid] / (n * H)).tolist()
        per_step_mse_norm = (task_sum_se_per_step_norm[tid] / n).tolist()

        results[tid] = {
            "count": n,
            "episodes": len(task_episodes[tid]),
            "mse_norm": task_sum_se_norm[tid] / (n * total_elements),
            "mae_norm": task_sum_ae_norm[tid] / (n * total_elements),
            "max_err_norm": task_max_err_norm[tid],
            "mse_raw": task_sum_se_raw[tid] / (n * total_elements),
            "mae_raw": task_sum_ae_raw[tid] / (n * total_elements),
            "max_err_raw": task_max_err_raw[tid],
            "per_dim_mse_norm": per_dim_mse_norm,
            "per_dim_mse_raw": per_dim_mse_raw,
            "per_step_mse_norm": per_step_mse_norm,
            "codes_used": len(task_codes[tid]),
            "code_set": task_codes[tid],
        }

    # Global stats
    all_codes = set()
    total_count = 0
    total_se_norm = 0.0
    total_ae_norm = 0.0
    total_se_raw = 0.0
    total_ae_raw = 0.0
    global_max_err_norm = 0.0
    global_max_err_raw = 0.0
    for tid in results:
        r = results[tid]
        n = r["count"]
        total_count += n
        total_se_norm += task_sum_se_norm[tid]
        total_ae_norm += task_sum_ae_norm[tid]
        total_se_raw += task_sum_se_raw[tid]
        total_ae_raw += task_sum_ae_raw[tid]
        global_max_err_norm = max(global_max_err_norm, r["max_err_norm"])
        global_max_err_raw = max(global_max_err_raw, r["max_err_raw"])
        all_codes.update(r["code_set"])

    aggregate = {
        "count": total_count,
        "episodes": sum(results[tid]["episodes"] for tid in results),
        "mse_norm": total_se_norm / (total_count * total_elements) if total_count else 0,
        "mae_norm": total_ae_norm / (total_count * total_elements) if total_count else 0,
        "max_err_norm": global_max_err_norm,
        "mse_raw": total_se_raw / (total_count * total_elements) if total_count else 0,
        "mae_raw": total_ae_raw / (total_count * total_elements) if total_count else 0,
        "max_err_raw": global_max_err_raw,
    }

    # Codebook stats
    total_code_uses = sum(global_code_counts.values())
    code_freqs = np.array([global_code_counts.get(i, 0) for i in range(K)], dtype=np.float64)
    code_probs = code_freqs / total_code_uses if total_code_uses > 0 else code_freqs
    log_probs = np.where(code_probs > 0, np.log(code_probs), 0.0)
    perplexity = float(np.exp(-np.sum(code_probs * log_probs)))

    codebook_stats = {
        "utilization": len(all_codes) / K,
        "codes_used": len(all_codes),
        "total_codes": K,
        "perplexity": perplexity,
    }

    # Cross-task sharing matrix
    task_ids = sorted(results.keys())
    n_tasks = len(task_ids)
    sharing_matrix = np.zeros((n_tasks, n_tasks))
    for i, ti in enumerate(task_ids):
        codes_i = results[ti]["code_set"]
        for j, tj in enumerate(task_ids):
            codes_j = results[tj]["code_set"]
            if len(codes_i) > 0:
                sharing_matrix[i, j] = len(codes_i & codes_j) / len(codes_i)

    # Per-task unique codes
    for tid in task_ids:
        others = set()
        for other_tid in task_ids:
            if other_tid != tid:
                others.update(results[other_tid]["code_set"])
        results[tid]["unique_codes"] = len(results[tid]["code_set"] - others)

    return results, aggregate, codebook_stats, sharing_matrix, task_ids


def print_results(results, aggregate, codebook_stats, task_id_to_name, config, args):
    """Print formatted console table."""
    K = config.vqvae_n_embed
    L = config.vqvae_target_tokens
    d_a = config.action_feature.shape[0]
    H = config.horizon

    print("=" * 110)
    print("VQ-VAE Per-Task Reconstruction Quality")
    print(f"Checkpoint: {args.vqvae_checkpoint_path}")
    print(f"Dataset: {args.dataset_repo_id}")
    print(f"Codebook size K={K}, Sequence length L={L}, Action dim={d_a}, Horizon={H}")
    print("=" * 110)
    print()
    header = (
        f"  {'Task':<5}| {'Name':<32}| {'Episodes':>8} | {'Samples':>7} "
        f"| {'MSE(norm)':>9} | {'MAE(norm)':>9} | {'MSE(raw)':>9} | {'Codes':>5}"
    )
    print(header)
    print("-" * len(header))

    for tid in sorted(results.keys()):
        r = results[tid]
        name = task_id_to_name.get(tid, f"task_{tid}")
        if len(name) > 30:
            name = name[:27] + "..."
        print(
            f"  T{tid:<4}| {name:<32}| {r['episodes']:>8} | {r['count']:>7} "
            f"| {r['mse_norm']:>9.4f} | {r['mae_norm']:>9.4f} | {r['mse_raw']:>9.4f} | {r['codes_used']:>5}"
        )

    print("-" * len(header))
    a = aggregate
    print(
        f"  {'ALL':<5}| {'(aggregate)':<32}| {a['episodes']:>8} | {a['count']:>7} "
        f"| {a['mse_norm']:>9.4f} | {a['mae_norm']:>9.4f} | {a['mse_raw']:>9.4f} | {codebook_stats['codes_used']:>5}"
    )
    print()
    print(
        f"Codebook utilization: {codebook_stats['codes_used']}/{codebook_stats['total_codes']} "
        f"({codebook_stats['utilization']:.1%})"
    )
    print(f"Perplexity: {codebook_stats['perplexity']:.1f}")
    print()


def save_results(
    results, aggregate, codebook_stats, sharing_matrix, task_ids,
    task_id_to_name, config, args, output_dir,
):
    """Save JSON metrics and plots."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    K = config.vqvae_n_embed
    L = config.vqvae_target_tokens
    d_a = config.action_feature.shape[0]
    H = config.horizon
    failing_tasks = set()
    if args.failing_tasks:
        failing_tasks = {int(x) for x in args.failing_tasks.split(",")}

    # --- JSON ---
    per_task_json = []
    for tid in sorted(results.keys()):
        r = results[tid]
        per_task_json.append({
            "task_index": tid,
            "task_name": task_id_to_name.get(tid, f"task_{tid}"),
            "episodes": r["episodes"],
            "samples": r["count"],
            "normalized": {
                "mse": r["mse_norm"],
                "mae": r["mae_norm"],
                "max_error": r["max_err_norm"],
                "per_dim_mse": r["per_dim_mse_norm"],
                "per_step_mse": r["per_step_mse_norm"],
            },
            "raw": {
                "mse": r["mse_raw"],
                "mae": r["mae_raw"],
                "max_error": r["max_err_raw"],
                "per_dim_mse": r["per_dim_mse_raw"],
            },
            "codebook": {
                "codes_used": r["codes_used"],
                "unique_codes": r["unique_codes"],
            },
        })

    json_output = {
        "config": {
            "checkpoint_path": args.vqvae_checkpoint_path,
            "dataset_repo_id": args.dataset_repo_id,
            "K": K,
            "L": L,
            "H": H,
            "d_a": d_a,
        },
        "per_task": per_task_json,
        "aggregate": aggregate,
        "codebook_stats": {
            "utilization": codebook_stats["utilization"],
            "codes_used": codebook_stats["codes_used"],
            "total_codes": codebook_stats["total_codes"],
            "perplexity": codebook_stats["perplexity"],
            "sharing_matrix": sharing_matrix.tolist(),
            "sharing_matrix_task_order": [task_id_to_name.get(t, f"task_{t}") for t in task_ids],
        },
    }

    with open(output_dir / "reconstruction_metrics.json", "w") as f:
        json.dump(json_output, f, indent=2)

    # --- Plot 1: Per-task reconstruction bar chart ---
    sorted_tasks = sorted(results.keys(), key=lambda t: results[t]["mse_norm"], reverse=True)
    task_names = [task_id_to_name.get(t, f"T{t}")[:25] for t in sorted_tasks]
    mse_vals = [results[t]["mse_norm"] for t in sorted_tasks]
    colors = ["red" if t in failing_tasks else "steelblue" for t in sorted_tasks]

    fig, ax = plt.subplots(figsize=(max(8, len(sorted_tasks) * 0.6), 5))
    ax.bar(range(len(sorted_tasks)), mse_vals, color=colors)
    ax.set_xticks(range(len(sorted_tasks)))
    ax.set_xticklabels(task_names, rotation=45, ha="right", fontsize=7)
    ax.set_ylabel("MSE (normalized)")
    ax.set_title("Per-Task VQ-VAE Reconstruction Error")
    fig.tight_layout()
    fig.savefig(output_dir / "per_task_reconstruction.png", dpi=150)
    plt.close(fig)

    # --- Plot 2: Codebook overlap heatmap ---
    fig, ax = plt.subplots(figsize=(max(6, len(task_ids) * 0.5), max(5, len(task_ids) * 0.45)))
    im = ax.imshow(sharing_matrix, cmap="YlOrRd", vmin=0, vmax=1)
    short_names = [task_id_to_name.get(t, f"T{t}")[:20] for t in task_ids]
    ax.set_xticks(range(len(task_ids)))
    ax.set_yticks(range(len(task_ids)))
    ax.set_xticklabels(short_names, rotation=45, ha="right", fontsize=7)
    ax.set_yticklabels(short_names, fontsize=7)
    # Annotate cells (skip if too many tasks)
    if len(task_ids) <= 20:
        for i in range(len(task_ids)):
            for j in range(len(task_ids)):
                ax.text(j, i, f"{sharing_matrix[i, j]:.2f}", ha="center", va="center", fontsize=5)
    fig.colorbar(im, ax=ax, label="Fraction of row's codes shared")
    ax.set_title("Cross-Task Codebook Sharing")
    fig.tight_layout()
    fig.savefig(output_dir / "codebook_overlap_heatmap.png", dpi=150)
    plt.close(fig)

    # --- Plot 3: Per-dim error ---
    fig, ax = plt.subplots(figsize=(max(8, d_a * 1.5), 5))
    n_tasks = len(task_ids)
    bar_width = 0.8 / n_tasks
    for idx, tid in enumerate(task_ids):
        r = results[tid]
        x = np.arange(d_a) + idx * bar_width
        label = task_id_to_name.get(tid, f"T{tid}")[:25]
        ax.bar(x, r["per_dim_mse_norm"], width=bar_width, label=label)
    ax.set_xticks(np.arange(d_a) + 0.4)
    ax.set_xticklabels([f"dim {i}" for i in range(d_a)])
    ax.set_ylabel("Per-Dim MSE (normalized)")
    ax.set_title("Per-Dimension Reconstruction Error by Task")
    ax.legend(fontsize=6, ncol=2, loc="upper right")
    fig.tight_layout()
    fig.savefig(output_dir / "per_dim_error.png", dpi=150)
    plt.close(fig)

    # --- Plot 4: Per-timestep error ---
    fig, ax = plt.subplots(figsize=(8, 5))
    for tid in task_ids:
        r = results[tid]
        label = task_id_to_name.get(tid, f"T{tid}")[:25]
        ax.plot(range(H), r["per_step_mse_norm"], label=label, linewidth=1)
    ax.set_xlabel("Timestep in horizon")
    ax.set_ylabel("Per-Step MSE (normalized)")
    ax.set_title("Reconstruction Error Across Action Horizon")
    ax.legend(fontsize=6, ncol=2, loc="upper right")
    fig.tight_layout()
    fig.savefig(output_dir / "per_timestep_error.png", dpi=150)
    plt.close(fig)

    print(f"Results saved to {output_dir}")


def main():
    args = parse_args()

    device = torch.device(args.device if torch.cuda.is_available() or args.device != "cuda" else "cpu")

    # Output directory
    if args.output_dir is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = Path("outputs/vqvae_eval") / timestamp
    else:
        output_dir = Path(args.output_dir)

    # Load VQVAE
    print(f"Loading VQVAE from {args.vqvae_checkpoint_path}...")
    tokenizer_policy = VQVAEActionTokenizerPolicy.from_pretrained(args.vqvae_checkpoint_path)
    tokenizer_policy.eval()
    vqvae = tokenizer_policy.vqvae.to(device)
    vqvae.freeze()
    config = tokenizer_policy.config

    # Load dataset
    print(f"Loading dataset {args.dataset_repo_id}...")
    ds_meta = LeRobotDatasetMetadata(args.dataset_repo_id)
    delta_timestamps = resolve_delta_timestamps(config, ds_meta)
    # Only keep action delta timestamps — we don't need observations/images
    delta_timestamps = {k: v for k, v in delta_timestamps.items() if k == "action"}
    dataset = LeRobotDataset(args.dataset_repo_id, delta_timestamps=delta_timestamps)
    # Remove video features to skip video decoding in __getitem__
    dataset.meta.info["features"] = {
        k: v for k, v in dataset.meta.info["features"].items() if v.get("dtype") != "video"
    }

    task_id_to_name = build_task_mapping(dataset)
    normalize_fn, unnormalize_fn = make_normalize_fns(dataset, device)

    print(f"Dataset: {len(dataset)} samples, {len(task_id_to_name)} tasks")
    print(f"Config: K={config.vqvae_n_embed}, L={config.vqvae_target_tokens}, "
          f"H={config.horizon}, d_a={config.action_feature.shape[0]}")

    # Also remove image features to avoid loading large image tensors
    dataset.meta.info["features"] = {
        k: v for k, v in dataset.meta.info["features"].items() if v.get("dtype") != "image"
    }

    # Custom collate to skip non-tensor fields (e.g. "task" string)
    def collate_fn(batch):
        result = {}
        for key in batch[0]:
            vals = [b[key] for b in batch]
            if isinstance(vals[0], torch.Tensor):
                result[key] = torch.stack(vals)
            # Skip string/non-tensor fields
        return result

    # DataLoader
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True,
        drop_last=False,
        collate_fn=collate_fn,
    )

    # Evaluate
    print("Running reconstruction evaluation...")
    results, aggregate, codebook_stats, sharing_matrix, task_ids = evaluate_reconstruction(
        vqvae, dataloader, normalize_fn, unnormalize_fn, config, device
    )

    # Print and save
    print_results(results, aggregate, codebook_stats, task_id_to_name, config, args)
    save_results(
        results, aggregate, codebook_stats, sharing_matrix, task_ids,
        task_id_to_name, config, args, output_dir,
    )


if __name__ == "__main__":
    main()
