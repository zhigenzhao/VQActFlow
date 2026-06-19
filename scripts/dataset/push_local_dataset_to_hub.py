"""
Push a local LeRobot dataset to Hugging Face Hub.

Usage:
    python script/dataset_conversion/push_local_dataset_to_hub.py \
        --local-path /path/to/local/dataset \
        --repo-id username/dataset_name
"""

import dataclasses
from pathlib import Path

import tyro
from lerobot.datasets.lerobot_dataset import LeRobotDataset


@dataclasses.dataclass
class PushConfig:
    """Configuration for pushing a local dataset to Hugging Face Hub."""

    local_path: Path
    """Path to the local LeRobot dataset directory."""

    repo_id: str
    """Repository ID on Hugging Face Hub (e.g., 'username/dataset_name')."""

    private: bool = False
    """Whether to make the repository private."""


def push_local_dataset_to_hub(config: PushConfig):
    """
    Load a local LeRobot dataset and push it to Hugging Face Hub.

    Args:
        config: Configuration containing local path and repo ID.
    """
    local_path = config.local_path
    repo_id = config.repo_id

    if not local_path.exists():
        print(f"Error: Local dataset not found at {local_path}")
        return

    print(f"Loading local dataset from {local_path}")

    # Load the existing local dataset
    dataset = LeRobotDataset(
        repo_id=repo_id,
        root=local_path,
    )

    print(f"Dataset loaded successfully")
    print(f"  - Number of episodes: {dataset.num_episodes}")
    print(f"  - Number of frames: {dataset.num_frames}")
    print(f"  - Features: {list(dataset.features.keys())}")

    # Push to hub
    print(f"Pushing dataset to Hugging Face Hub: {repo_id}")
    dataset.push_to_hub(private=config.private)

    print(f"Successfully pushed dataset to: https://huggingface.co/datasets/{repo_id}")


if __name__ == "__main__":
    config = tyro.cli(PushConfig)
    push_local_dataset_to_hub(config)
