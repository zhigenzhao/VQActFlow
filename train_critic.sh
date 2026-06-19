# (Optional) Collect failure rollouts from a trained VQVFM policy to use as negatives for critic training.
# Replace the --policy.path value with your trained VQVFM checkpoint path.
# python scripts/save_failure_rollouts.py --policy.path=<VFM_CHECKPOINT> --env.type=libero --env.task=libero_90 --reference_repo_id=kelvinzhaozg/libero_90 --env.observation_height=128 --env.observation_width=128 --rename_map='{}' --output_repo_id=kelvinzhaozg/libero_90_failures_v1 --max_failures_per_task=20 --eval.n_episodes=40 --eval.batch_size=20

# Stage 3: Train the feasibility critic (set vqvae_repo_path and vfm_repo_path in the config)
python scripts/train_critic.py --config_path=config/libero_90/vqvfm_cfg/train_critic.json
