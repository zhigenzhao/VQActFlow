# Evaluate VQVFM policy on libero_90.
# Replace --policy_path with your trained VQVFM checkpoint path.
# python scripts/eval.py --policy.path=<VFM_CHECKPOINT> --env.type=libero --env.task=libero_90 --eval.n_episodes=20 --eval.batch_size=20 --rename_map='{}' --env.observation_height=128 --env.observation_width=128 --output_dir=outputs/eval/vqvfm_libero_90

# Sweep classifier-free guidance weight for a trained VQVFM policy (no critic guidance).
# python scripts/sweep_cfg_guidance.py --policy_path=<VFM_CHECKPOINT> --env_task=libero_90 --weights 1.0 2.0 3.0 4.0 --n_episodes=20 --batch_size=20 --rename_map='{}' --env.observation_height=128 --env.observation_width=128 --output_dir=outputs/sweep_cfg_guidance/libero_90_vqvfm

# Sweep critic guidance weight for a VQVFM policy with a trained critic.
# python scripts/sweep_guidance.py --policy_path=<VFM_CHECKPOINT> --policy.cfg_guidance_weight=1.0 --critic_path=<CRITIC_CHECKPOINT> --env_task=libero_90 --n_episodes=20 --batch_size 20 --weights 0.5 1.0 --rename_map='{}' --env.observation_height=128 --env.observation_width=128
