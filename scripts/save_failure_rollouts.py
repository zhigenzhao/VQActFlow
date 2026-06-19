"""Harvest failed evaluation rollouts and save them as a LeRobotDataset.

Runs `eval_policy(return_episode_data=True)` per task in the suite, filters
episodes whose `success == False`, and writes each failure episode into a new
LeRobotDataset. Per-task cap on saved failures via ``--max_failures_per_task``.
The total eval budget is ``num_tasks × eval.n_episodes``; control it via
``--eval.n_episodes``.

The output schema is borrowed from a reference (training) dataset so the failure
repo can be loaded with the same processors and tokenized via the frozen VQVAE
without any schema drift.

Usage:
    python scripts/save_failure_rollouts.py \\
        --policy.path=<vfm_ckpt> \\
        --env.type=libero --env.task=libero_90 \\
        --eval.batch_size=10 --eval.n_episodes=20 \\
        --reference_repo_id=kelvinzhaozg/libero_90 \\
        --output_repo_id=kelvinzhaozg/libero_90_failures_v1 \\
        --max_failures_per_task=10
"""
# Note: do NOT use `from __future__ import annotations` here — lerobot's
# parser.wrap() reads the function's type annotation at runtime to find the
# config class, and stringified annotations break dataclasses.fields() on it.

# Plugin imports (must run before draccus/parser sees policy types).
from vfm_shared import patch_libero_paths

patch_libero_paths()

import lerobot_policy_vqvfm  # noqa: F401
import lerobot_policy_vqvae_action_tokenizer  # noqa: F401
import lerobot_policy_vqvfm_critic  # noqa: F401

import json
import logging
import sys
from contextlib import nullcontext
from dataclasses import dataclass, field
from pathlib import Path

import torch

from lerobot.configs import parser
from lerobot.configs.eval import EvalPipelineConfig
from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata
from lerobot.envs.factory import make_env, make_env_pre_post_processors
from lerobot.policies.factory import make_policy, make_pre_post_processors
from lerobot.scripts.lerobot_eval import eval_policy
from lerobot.utils.constants import ACTION
from lerobot.utils.random_utils import set_seed
from lerobot.utils.utils import get_safe_torch_device


def _patch_lazy_vec_env_isinstance():
    """Mirror scripts/eval.py: make _LazyVecEnv visible to isinstance() in eval_policy."""
    from lerobot.envs import libero as libero_mod

    _OrigLazy = libero_mod._LazyVecEnv

    class _LazyVecEnvIsinstanceFix(_OrigLazy):
        @property
        def __class__(self):
            if self._env is None:
                return self._env_cls
            return type(self._env)

    libero_mod._LazyVecEnv = _LazyVecEnvIsinstanceFix


def _patch_rollout_capture_after_env_preprocessor():
    """Replace lerobot.scripts.lerobot_eval.rollout to capture observations after env_preprocessor.

    Stock lerobot rollout() captures `observation` immediately after `preprocess_observation()`,
    which leaves libero's nested `observation.robot_state` dict-of-dicts intact. The downstream
    `torch.stack([obs[key] ...])` then crashes with "got dict". The libero LiberoProcessorStep
    (part of env_preprocessor) is what flattens that nested dict into a flat `observation.state`
    tensor — so the fix is to capture *after* env_preprocessor runs but before the policy
    preprocessor (which would normalize and move to device).

    The function body is otherwise byte-identical to lerobot's rollout().
    """
    from copy import deepcopy

    import einops
    import numpy as np
    import torch
    import torch.nn as nn
    from tqdm import trange

    from lerobot.envs.utils import add_envs_task, preprocess_observation, check_env_attributes_and_types
    from lerobot.scripts import lerobot_eval as eval_mod
    from lerobot.utils.constants import ACTION, OBS_STR
    from lerobot.utils.utils import inside_slurm

    def patched_rollout(
        env,
        policy,
        env_preprocessor,
        env_postprocessor,
        preprocessor,
        postprocessor,
        seeds=None,
        return_observations=False,
        render_callback=None,
    ):
        assert isinstance(policy, nn.Module), "Policy must be a PyTorch nn module."
        policy.reset()
        observation, info = env.reset(seed=seeds)
        if render_callback is not None:
            render_callback(env)

        all_observations = []
        all_actions = []
        all_rewards = []
        all_successes = []
        all_dones = []

        step = 0
        done = np.array([False] * env.num_envs)
        max_steps = env.call("_max_episode_steps")[0]
        progbar = trange(
            max_steps,
            desc=f"Running rollout with at most {max_steps} steps",
            disable=inside_slurm(),
            leave=False,
        )
        check_env_attributes_and_types(env)
        while not np.all(done) and step < max_steps:
            observation = preprocess_observation(observation)
            observation = add_envs_task(env, observation)
            observation = env_preprocessor(observation)

            # Capture AFTER env_preprocessor so libero robot_state has been flattened into observation.state.
            if return_observations:
                all_observations.append(deepcopy(observation))

            observation = preprocessor(observation)
            with torch.inference_mode():
                action = policy.select_action(observation)
            action = postprocessor(action)

            action_transition = {ACTION: action}
            action_transition = env_postprocessor(action_transition)
            action = action_transition[ACTION]

            action_numpy = action.to("cpu").numpy()
            assert action_numpy.ndim == 2, "Action dimensions should be (batch, action_dim)"

            observation, reward, terminated, truncated, info = env.step(action_numpy)
            if render_callback is not None:
                render_callback(env)

            if "final_info" in info:
                final_info = info["final_info"]
                if not isinstance(final_info, dict):
                    raise RuntimeError(
                        "Unsupported `final_info` format: expected dict (Gymnasium >= 1.0)."
                    )
                successes = final_info["is_success"].tolist()
            else:
                successes = [False] * env.num_envs

            done = terminated | truncated | done
            if step + 1 == max_steps:
                done = np.ones_like(done, dtype=bool)

            all_actions.append(torch.from_numpy(action_numpy))
            all_rewards.append(torch.from_numpy(reward))
            all_dones.append(torch.from_numpy(done))
            all_successes.append(torch.tensor(successes))

            step += 1
            running_success_rate = (
                einops.reduce(torch.stack(all_successes, dim=1), "b n -> b", "any").numpy().mean()
            )
            progbar.set_postfix({"running_success_rate": f"{running_success_rate.item() * 100:.1f}%"})
            progbar.update()

        # Track the final observation (post env_preprocessor).
        if return_observations:
            observation = preprocess_observation(observation)
            observation = add_envs_task(env, observation)
            observation = env_preprocessor(observation)
            all_observations.append(deepcopy(observation))

        ret = {
            ACTION: torch.stack(all_actions, dim=1),
            "reward": torch.stack(all_rewards, dim=1),
            "success": torch.stack(all_successes, dim=1),
            "done": torch.stack(all_dones, dim=1),
        }
        if return_observations:
            stacked_observations = {}
            for key in all_observations[0]:
                vals = [obs[key] for obs in all_observations]
                # Skip non-tensor entries (e.g. "task" list[str]) — they aren't part of the dataset schema.
                if not isinstance(vals[0], torch.Tensor):
                    continue
                stacked_observations[key] = torch.stack(vals, dim=1)
            ret[OBS_STR] = stacked_observations

        if hasattr(policy, "use_original_modules"):
            policy.use_original_modules()

        return ret

    eval_mod.rollout = patched_rollout


@dataclass
class FailureHarvestConfig(EvalPipelineConfig):
    """EvalPipelineConfig + harvest-specific options.

    The reference dataset provides the feature schema for the output repo.
    """

    reference_repo_id: str = ""
    reference_root: str | None = None
    output_repo_id: str = ""
    output_root: str | None = None
    max_failures_per_task: int = 10
    push_to_hub: bool = False
    private: bool = True
    rename_map: dict = field(default_factory=dict)

    def __post_init__(self):
        super().__post_init__()
        if not self.output_repo_id:
            raise ValueError("--output_repo_id is required")
        if not self.reference_repo_id:
            raise ValueError("--reference_repo_id is required (provides the schema)")


def _slice_episodes(episode_data: dict) -> list[dict]:
    """Split the flat eval_policy episode_data dict into per-episode dicts."""
    ep_idx_tensor = episode_data["episode_index"]
    if isinstance(ep_idx_tensor, torch.Tensor):
        ep_indices = ep_idx_tensor.tolist()
    else:
        ep_indices = list(ep_idx_tensor)

    episodes: list[dict] = []
    cur_ep = ep_indices[0]
    cur_lo = 0
    for i in range(1, len(ep_indices)):
        if ep_indices[i] != cur_ep:
            episodes.append({"_ep": cur_ep, "_lo": cur_lo, "_hi": i})
            cur_ep = ep_indices[i]
            cur_lo = i
    episodes.append({"_ep": cur_ep, "_lo": cur_lo, "_hi": len(ep_indices)})

    out = []
    for ep in episodes:
        lo, hi = ep["_lo"], ep["_hi"]
        slice_dict = {}
        for k, v in episode_data.items():
            if isinstance(v, torch.Tensor):
                slice_dict[k] = v[lo:hi]
            else:
                slice_dict[k] = list(v)[lo:hi]
        out.append(slice_dict)
    return out


def _to_dataset_image(t: torch.Tensor) -> torch.Tensor:
    """Convert a captured image tensor back to the dataset's on-disk format.

    Captured images come out of preprocess_observation as float32 CHW in [0, 1]
    (rearrange + /=255). The lerobot dataset's image/video PNG encoder expects
    uint8 HWC. Reverse both transforms.
    """
    if t.dtype in (torch.float32, torch.float64, torch.bfloat16, torch.float16):
        t = (t.clamp(0.0, 1.0) * 255.0).to(torch.uint8)
    if t.ndim == 3 and t.shape[0] in (1, 3, 4) and t.shape[-1] not in (1, 3, 4):
        # CHW -> HWC
        t = t.permute(1, 2, 0).contiguous()
    return t


def _write_failure_episode(
    out_ds: LeRobotDataset,
    ep_data: dict,
    task_str: str,
    feature_keys: list[str],
    features_spec: dict,
):
    """Append one failure episode to the output dataset and save it."""
    ep_len = ep_data[ACTION].shape[0]
    image_dtypes = {"image", "video"}
    for f in range(ep_len):
        frame = {"task": task_str}
        for key in feature_keys:
            if key in ("index", "episode_index", "task_index", "frame_index", "timestamp"):
                continue
            if key not in ep_data:
                continue
            v = ep_data[key]
            val = v[f] if not isinstance(v, list) else v[f]
            if (
                features_spec.get(key, {}).get("dtype") in image_dtypes
                and isinstance(val, torch.Tensor)
            ):
                val = _to_dataset_image(val)
            frame[key] = val
        out_ds.add_frame(frame)
    out_ds.save_episode()


@parser.wrap()
def harvest_main(cfg: FailureHarvestConfig):
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger("save_failure_rollouts")

    device = get_safe_torch_device(cfg.policy.device, log=True)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    set_seed(cfg.seed)

    logger.info("Loading reference metadata for schema: %s", cfg.reference_repo_id)
    ref_meta = LeRobotDatasetMetadata(cfg.reference_repo_id, root=cfg.reference_root)

    logger.info("Creating output dataset: %s", cfg.output_repo_id)
    out_ds = LeRobotDataset.create(
        repo_id=cfg.output_repo_id,
        fps=ref_meta.fps,
        features=ref_meta.features,
        root=cfg.output_root,
        robot_type=ref_meta.robot_type,
        use_videos=any(ft["dtype"] == "video" for ft in ref_meta.features.values()),
    )

    logger.info("Building env(s).")
    envs = make_env(
        cfg.env,
        n_envs=cfg.eval.batch_size,
        use_async_envs=cfg.eval.use_async_envs,
        trust_remote_code=cfg.trust_remote_code,
    )

    logger.info("Building policy.")
    policy = make_policy(cfg=cfg.policy, env_cfg=cfg.env, rename_map=cfg.rename_map)
    policy.eval()

    preprocessor_overrides = {
        "device_processor": {"device": str(policy.config.device)},
        "rename_observations_processor": {"rename_map": cfg.rename_map},
    }
    preprocessor, postprocessor = make_pre_post_processors(
        policy_cfg=cfg.policy,
        pretrained_path=cfg.policy.pretrained_path,
        preprocessor_overrides=preprocessor_overrides,
    )
    env_preprocessor, env_postprocessor = make_env_pre_post_processors(
        env_cfg=cfg.env, policy_cfg=cfg.policy
    )

    feature_keys = list(ref_meta.features.keys())
    features_spec = ref_meta.features
    total_evals = 0
    total_failures = 0
    per_task_summary: list[dict] = []

    autocast_ctx = (
        torch.autocast(device_type=device.type) if cfg.policy.use_amp else nullcontext()
    )

    with torch.no_grad(), autocast_ctx:
        for suite_name, task_envs in envs.items():
            for task_id, env in task_envs.items():
                logger.info("Evaluating %s/task_%d", suite_name, task_id)
                info = eval_policy(
                    env=env,
                    policy=policy,
                    env_preprocessor=env_preprocessor,
                    env_postprocessor=env_postprocessor,
                    preprocessor=preprocessor,
                    postprocessor=postprocessor,
                    n_episodes=cfg.eval.n_episodes,
                    return_episode_data=True,
                    start_seed=cfg.seed,
                )

                per_episode = info["per_episode"]
                episode_data = info["episodes"]
                episodes_split = _slice_episodes(episode_data)

                # Try to read a per-task language string from the env (libero exposes "task").
                task_str = ""
                try:
                    task_str = env.call("task")[0]
                except Exception:
                    task_str = f"{suite_name}_{task_id}"

                task_failures = 0
                for ep_meta, ep_slice in zip(per_episode, episodes_split, strict=False):
                    if task_failures >= cfg.max_failures_per_task:
                        break  # cap saved failures per-task; remaining episodes stay attempted-but-not-saved
                    if not ep_meta["success"]:
                        _write_failure_episode(out_ds, ep_slice, task_str, feature_keys, features_spec)
                        task_failures += 1
                        total_failures += 1

                # Aggregate per-task eval metrics in the same shape as lerobot's eval_info.json.
                successes = [bool(ep["success"]) for ep in per_episode]
                sum_rewards = [float(ep["sum_reward"]) for ep in per_episode]
                max_rewards = [float(ep["max_reward"]) for ep in per_episode]
                n_eps_task = len(per_episode)
                pc_success_task = (
                    100.0 * sum(successes) / n_eps_task if n_eps_task > 0 else 0.0
                )
                avg_sum_reward = (
                    sum(sum_rewards) / n_eps_task if n_eps_task > 0 else 0.0
                )
                avg_max_reward = (
                    sum(max_rewards) / n_eps_task if n_eps_task > 0 else 0.0
                )
                total_evals += n_eps_task

                per_task_summary.append(
                    {
                        "suite": suite_name,
                        "task_id": task_id,
                        "task_str": task_str,
                        "n_episodes": n_eps_task,
                        "n_failures": task_failures,
                        "n_failures_total_in_eval": n_eps_task - sum(successes),
                        "hit_max_failures_cap": task_failures >= cfg.max_failures_per_task,
                        "aggregated": {
                            "pc_success": pc_success_task,
                            "avg_sum_reward": avg_sum_reward,
                            "avg_max_reward": avg_max_reward,
                        },
                        "per_episode": per_episode,
                    }
                )
                logger.info(
                    "  %s/task_%d → %d/%d failures saved (success rate %.1f%%, running total failures=%d)",
                    suite_name, task_id, task_failures, n_eps_task, pc_success_task, total_failures,
                )

    out_ds.finalize()

    # Overall aggregates (mirrors eval_info.json's "aggregated" block + harvest specifics).
    n_tasks = len(per_task_summary)
    n_failures_in_eval_total = sum(t["n_failures_total_in_eval"] for t in per_task_summary)
    overall_pc_success = (
        100.0 * (1.0 - n_failures_in_eval_total / total_evals) if total_evals > 0 else 0.0
    )
    overall_avg_sum_reward = (
        sum(t["aggregated"]["avg_sum_reward"] * t["n_episodes"] for t in per_task_summary)
        / total_evals
        if total_evals > 0 else 0.0
    )
    overall_avg_max_reward = (
        sum(t["aggregated"]["avg_max_reward"] * t["n_episodes"] for t in per_task_summary)
        / total_evals
        if total_evals > 0 else 0.0
    )

    summary = {
        "output_repo_id": cfg.output_repo_id,
        "policy_path": str(cfg.policy.pretrained_path) if cfg.policy.pretrained_path else None,
        "env_type": cfg.env.type,
        "max_failures_per_task": cfg.max_failures_per_task,
        "n_tasks": n_tasks,
        "total_evals": total_evals,
        "total_failures_saved": total_failures,
        "total_failures_in_eval": n_failures_in_eval_total,
        "aggregated": {
            "pc_success": overall_pc_success,
            "avg_sum_reward": overall_avg_sum_reward,
            "avg_max_reward": overall_avg_max_reward,
        },
        "per_task": per_task_summary,
    }
    summary_path = Path(out_ds.root) / "eval_summary.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    logger.info("Wrote eval summary to %s", summary_path)
    logger.info(
        "Done. tasks=%d evals=%d failures_in_eval=%d failures_saved=%d (overall pc_success=%.1f%%)",
        n_tasks, total_evals, n_failures_in_eval_total, total_failures, overall_pc_success,
    )

    if cfg.push_to_hub:
        if total_failures == 0:
            logger.warning("No failures saved — skipping push_to_hub.")
        else:
            logger.info(
                "Pushing %s to Hugging Face Hub (private=%s)...",
                cfg.output_repo_id, cfg.private,
            )
            out_ds.push_to_hub(
                private=cfg.private,
                tags=["lerobot", "failure-rollouts", "vqvfm-critic"],
            )
            logger.info("Pushed to https://huggingface.co/datasets/%s", cfg.output_repo_id)


if __name__ == "__main__":
    if not any(arg.startswith("--rename_map") for arg in sys.argv):
        sys.argv.append("--rename_map={}")
    _patch_lazy_vec_env_isinstance()
    _patch_rollout_capture_after_env_preprocessor()
    harvest_main()
