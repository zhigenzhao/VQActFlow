"""Sweep posterior_temperature for VQVFM inference.

Runs eval.py for each posterior temperature tau, collects results, and produces
a summary table, JSON, and matplotlib plot.

CFG weight and critic guidance are held fixed across the sweep (pass them via
--cfg_weight / --critic_path / --critic_weight to study interactions).

Usage:
    python scripts/sweep_posterior_temperature.py \
        --policy_path=<VFM_CHECKPOINT> \
        --temperatures 0.5 0.7 0.9 1.0 1.2 1.5 \
        --env_task=libero_90 --n_episodes=10 \
        --env.observation_height=128 --env.observation_width=128

    # Combined with fixed CFG:
    python scripts/sweep_posterior_temperature.py \
        --policy_path=<VFM_CHECKPOINT> \
        --temperatures 0.5 0.9 1.0 1.2 \
        --cfg_weight=2.0 \
        --env_task=libero_90 --n_episodes=10

Print results from an existing summary:
    python scripts/sweep_posterior_temperature.py --summary path/to/summary.json
"""

import argparse
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

LIBERO_RENAME_MAP = {}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Sweep posterior_temperature for VQVFM inference.",
    )
    parser.add_argument(
        "--summary", type=str, default=None,
        help="Path to an existing summary.json — print results and exit without running evals",
    )
    parser.add_argument("--policy_path", type=str, default=None, help="VFM checkpoint path")
    parser.add_argument(
        "--temperatures",
        type=float,
        nargs="+",
        default=[0.5, 0.7, 0.9, 1.0, 1.2, 1.5],
        help="Posterior temperatures to sweep (1.0 = standard softmax baseline)",
    )
    parser.add_argument("--env_task", type=str, default="libero_90", help="LIBERO task name")
    parser.add_argument("--n_episodes", type=int, default=10, help="Episodes per eval")
    parser.add_argument("--batch_size", type=int, default=1, help="Eval batch size")
    parser.add_argument("--output_dir", type=str, default=None, help="Base output directory")
    # Fixed orthogonal knobs
    parser.add_argument("--cfg_weight", type=float, default=1.0, help="Fixed CFG guidance weight (1.0 = no CFG)")
    parser.add_argument("--critic_path", type=str, default=None, help="Critic checkpoint path (optional)")
    parser.add_argument("--critic_weight", type=float, default=1.0, help="Fixed critic guidance weight (used with --critic_path)")
    parser.add_argument("--gripper_remap", action="store_true", help="Remap gripper from [0,1] to [-1,1] (for no_noops datasets)")
    args, extra = parser.parse_known_args()
    return args, extra


def build_output_dir(args):
    if args.output_dir:
        return Path(args.output_dir)
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    return Path("outputs") / "sweep_posterior_temperature" / f"{timestamp}_{args.env_task}"


def temp_dir(output_dir: Path, tau: float) -> Path:
    return output_dir / f"temp_{tau:.2f}"


def run_eval(args, tau: float, output_dir: Path, extra_args: list[str]) -> dict | None:
    """Run eval for a single posterior temperature. Returns parsed eval_info or None on failure."""
    wdir = temp_dir(output_dir, tau)
    info_path = wdir / "eval_info.json"

    if info_path.exists():
        print(f"  [skip] tau={tau:.2f} — results already exist at {info_path}")
        with open(info_path) as f:
            return json.load(f)

    cmd = [
        sys.executable,
        "scripts/eval.py",
        f"--policy.path={args.policy_path}",
        f"--policy.posterior_temperature={tau}",
        f"--policy.cfg_guidance_weight={args.cfg_weight}",
        f"--env.type=libero",
        f"--env.task={args.env_task}",
        f"--eval.n_episodes={args.n_episodes}",
        f"--eval.batch_size={args.batch_size}",
        f"--output_dir={wdir}",
    ]

    if args.critic_path:
        cmd.append(f"--policy.critic_repo_path={args.critic_path}")
        cmd.append(f"--policy.guidance_weight_max={args.critic_weight}")

    cmd.append(f"--rename_map={json.dumps(LIBERO_RENAME_MAP)}")

    if args.gripper_remap:
        cmd.append("--gripper_remap")

    cmd.extend(extra_args)

    print(f"  [run]  tau={tau:.2f}")
    print(f"         {' '.join(cmd)}")

    result = subprocess.run(cmd, capture_output=False)
    if result.returncode != 0:
        print(f"  [FAIL] tau={tau:.2f} — eval returned code {result.returncode}")
        return None

    if not info_path.exists():
        print(f"  [FAIL] tau={tau:.2f} — eval_info.json not found at {info_path}")
        return None

    with open(info_path) as f:
        return json.load(f)


def get_task_prompts(env_task: str) -> list[str]:
    """Get natural language task descriptions from the LIBERO benchmark registry."""
    try:
        from libero.libero import benchmark

        suite = benchmark.get_benchmark_dict()[env_task]()
        return [suite.get_task(i).language for i in range(suite.get_num_tasks())]
    except Exception:
        return []


def extract_per_task_successes(info: dict) -> list[float]:
    """Extract per-task success rates (%) from eval_info, sorted by task_id."""
    tasks = sorted(info["per_task"], key=lambda t: t["task_id"])
    rates = []
    for task in tasks:
        successes = task["metrics"]["successes"]
        rate = 100.0 * sum(successes) / len(successes) if successes else 0.0
        rates.append(rate)
    return rates


def print_summary_from_json(summary_path: str):
    path = Path(summary_path)
    if not path.exists():
        print(f"Error: {path} not found")
        sys.exit(1)

    with open(path) as f:
        summary = json.load(f)

    metadata_keys = ("task_prompts", "policy_path", "cfg_weight", "critic_path", "critic_weight")
    temp_entries = {
        k: v for k, v in summary.items()
        if k not in metadata_keys
    }

    if not temp_entries:
        print("No temperature entries found in summary.json")
        sys.exit(1)

    first_entry = next(iter(temp_entries.values()))
    n_tasks = len(first_entry["per_task_success_pct"])
    task_prompts = summary.get("task_prompts", [])

    print("\n" + "=" * 80)
    print("Posterior Temperature Sweep Results")
    if summary.get("policy_path"):
        print(f"Policy:     {summary['policy_path']}")
    if summary.get("cfg_weight") is not None:
        print(f"CFG weight: {summary['cfg_weight']}")
    if summary.get("critic_path"):
        print(f"Critic:     {summary['critic_path']} (weight={summary.get('critic_weight', '?')})")
    print("=" * 80)

    task_headers = " ".join(f"T{i:<3d}" for i in range(n_tasks))
    print(f"{'tau':>6s} | {'success %':>10s} | {task_headers}")
    print("-" * 80)

    for key in sorted(temp_entries.keys(), key=float):
        entry = temp_entries[key]
        tau = entry.get("posterior_temperature", float(key))
        overall_pct = entry["overall_success_pct"]
        per_task = entry["per_task_success_pct"]
        task_str = " ".join(f"{r:4.0f}" for r in per_task)
        print(f"{tau:6.2f} | {overall_pct:9.1f}% | {task_str}")

    print("=" * 80)

    if task_prompts:
        print("\nTask prompts:")
        for i, prompt in enumerate(task_prompts):
            print(f"  T{i}: {prompt}")


def print_summary_table(results: dict[float, dict]):
    print("\n" + "=" * 80)
    print("Posterior Temperature Sweep Results")
    print("=" * 80)

    first_info = next(iter(results.values()))
    n_tasks = len(first_info["per_task"])

    task_headers = " ".join(f"T{i:<3d}" for i in range(n_tasks))
    print(f"{'tau':>6s} | {'success %':>10s} | {task_headers}")
    print("-" * 80)

    for tau in sorted(results.keys()):
        info = results[tau]
        overall_pct = info["overall"]["pc_success"]
        per_task = extract_per_task_successes(info)
        task_str = " ".join(f"{r:4.0f}" for r in per_task)
        print(f"{tau:6.2f} | {overall_pct:9.1f}% | {task_str}")

    print("=" * 80)


def save_summary_json(results: dict[float, dict], output_dir: Path, env_task: str, args):
    task_prompts = get_task_prompts(env_task)

    summary = {}
    summary["policy_path"] = args.policy_path
    summary["cfg_weight"] = args.cfg_weight
    if args.critic_path:
        summary["critic_path"] = args.critic_path
        summary["critic_weight"] = args.critic_weight
    if task_prompts:
        summary["task_prompts"] = task_prompts

    for tau in sorted(results.keys()):
        info = results[tau]
        entry = {
            "posterior_temperature": tau,
            "overall_success_pct": info["overall"]["pc_success"],
            "avg_sum_reward": info["overall"]["avg_sum_reward"],
            "avg_max_reward": info["overall"]["avg_max_reward"],
            "n_episodes": info["overall"]["n_episodes"],
            "per_task_success_pct": extract_per_task_successes(info),
        }
        if task_prompts:
            entry["per_task_prompts"] = task_prompts
        summary[f"{tau:.2f}"] = entry

    path = output_dir / "summary.json"
    with open(path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved summary to {path}")


def save_plot(results: dict[float, dict], output_dir: Path):
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed — skipping plot generation")
        return

    temps = sorted(results.keys())
    successes = [results[t]["overall"]["pc_success"] for t in temps]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(temps, successes, "o-", linewidth=2, markersize=8)
    ax.set_xlabel("Posterior Temperature (posterior_temperature)", fontsize=12)
    ax.set_ylabel("Success Rate (%)", fontsize=12)
    ax.set_title("VQVFM Posterior Temperature Sweep", fontsize=14)
    ax.grid(True, alpha=0.3)

    for t, s in zip(temps, successes):
        ax.annotate(f"{s:.1f}%", (t, s), textcoords="offset points", xytext=(0, 10), ha="center")

    fig.tight_layout()
    path = output_dir / "posterior_temperature_sweep.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved plot to {path}")


def main():
    args, extra_args = parse_args()

    if args.summary:
        print_summary_from_json(args.summary)
        return

    if not args.policy_path:
        print("Error: --policy_path is required for sweep mode")
        sys.exit(1)

    output_dir = build_output_dir(args)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Sweep output directory: {output_dir}")
    print(f"Temperatures: {args.temperatures}")
    print(f"Policy:     {args.policy_path}")
    print(f"CFG weight: {args.cfg_weight}")
    if args.critic_path:
        print(f"Critic:     {args.critic_path} (fixed weight={args.critic_weight})")
    print(f"Task:       {args.env_task}")
    print(f"Episodes per eval: {args.n_episodes}")
    if extra_args:
        print(f"Extra args: {extra_args}")
    print()

    results: dict[float, dict] = {}

    for tau in args.temperatures:
        print(f"--- tau = {tau:.2f} ---")
        info = run_eval(args, tau, output_dir, extra_args)
        if info is not None:
            results[tau] = info
        else:
            print(f"  Skipping tau={tau:.2f} due to eval failure")
        print()

    if not results:
        print("No successful evaluations. Exiting.")
        sys.exit(1)

    print_summary_table(results)
    save_summary_json(results, output_dir, args.env_task, args)
    save_plot(results, output_dir)


if __name__ == "__main__":
    main()
