"""Wrapper for lerobot-eval that pre-imports VFM policy plugins.

Usage:
    python eval.py --policy.path=<checkpoint> --env.type=libero --env.task=libero_90 ...

All arguments are forwarded to lerobot-eval. No --policy.discover_packages_path needed.
"""
from vfm_shared import patch_libero_paths
patch_libero_paths()

import lerobot_policy_vqvfm  # noqa: F401
import lerobot_policy_vqvfm_critic  # noqa: F401
import lerobot_policy_vqvae_action_tokenizer  # noqa: F401

import json
import sys

from lerobot.scripts.lerobot_eval import main

# Default camera key remapping: libero env outputs "image2" but our dataset uses "wrist_image"
# LIBERO_RENAME_MAP = {"observation.images.image2": "observation.images.wrist_image"}
LIBERO_RENAME_MAP = {}

def _patch_gripper_remap():
    """Monkey-patch make_env_pre_post_processors to remap gripper from [0,1] to [-1,1]."""
    import lerobot.envs.factory as factory_mod
    from vfm_shared.gripper_remap import GripperRemapProcessorStep

    _original_make = factory_mod.make_env_pre_post_processors

    def _patched_make(env_cfg, policy_cfg):
        preprocessor, postprocessor = _original_make(env_cfg, policy_cfg)
        postprocessor.steps = list(postprocessor.steps) + [GripperRemapProcessorStep()]
        return preprocessor, postprocessor

    factory_mod.make_env_pre_post_processors = _patched_make


def _patch_lazy_vec_env_isinstance():
    """Make lerobot's _LazyVecEnv visible to isinstance() checks in eval_policy.

    lerobot's create_libero_envs wraps each per-task vec env in _LazyVecEnv
    (to defer construction and avoid OOM on libero_90). The wrapper delegates
    via __getattr__ but does not subclass SyncVectorEnv/AsyncVectorEnv. The
    render_frame closure inside eval_policy gates frame capture on
    `isinstance(env, gym.vector.SyncVectorEnv)`; with the lazy wrapper neither
    branch matches, ep_frames stays empty, and no videos get written. We swap
    in a subclass with __class__ as a property returning the underlying vec
    env's type so isinstance() sees through the wrapper.
    """
    from lerobot.envs import libero as libero_mod

    _OrigLazy = libero_mod._LazyVecEnv

    class _LazyVecEnvIsinstanceFix(_OrigLazy):
        @property
        def __class__(self):
            if self._env is None:
                return self._env_cls
            return type(self._env)

    libero_mod._LazyVecEnv = _LazyVecEnvIsinstanceFix


if __name__ == "__main__":
    if not any(arg.startswith("--rename_map") for arg in sys.argv):
        sys.argv.append(f"--rename_map={json.dumps(LIBERO_RENAME_MAP)}")

    if "--gripper_remap" in sys.argv:
        sys.argv.remove("--gripper_remap")
        _patch_gripper_remap()
        print("[eval] Gripper remap activated: [0,1] -> [-1,1]")

    _patch_lazy_vec_env_isinstance()

    main()
