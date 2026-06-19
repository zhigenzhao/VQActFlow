"""
Push a local policy checkpoint to Hugging Face Hub.

Usage:
    python scripts/push_checkpoint_to_hub.py \
        --local-path outputs/train/.../checkpoints/last \
        --repo-id username/model_name

    python scripts/push_checkpoint_to_hub.py \
        --local-path outputs/train/.../checkpoints/200000 \
        --repo-id username/model_name \
        --no-private
"""

import dataclasses
import json
import sys
from pathlib import Path

import tyro
from huggingface_hub import HfApi


@dataclasses.dataclass
class PushConfig:
    """Configuration for pushing a policy checkpoint to Hugging Face Hub."""

    local_path: Path
    """Path to checkpoint: pretrained_model/ dir, step dir, 'last' symlink, or checkpoints/ dir."""

    repo_id: str
    """Repository ID on Hugging Face Hub (e.g., 'username/model_name')."""

    private: bool = True
    """Whether to make the repository private."""

    revision: str | None = None
    """Optional branch to push to."""


def resolve_pretrained_model_dir(path: Path) -> Path:
    """Resolve various checkpoint path formats to the pretrained_model/ directory."""
    path = path.resolve()

    if not path.exists():
        print(f"Error: Path does not exist: {path}")
        sys.exit(1)

    # Already points to pretrained_model/
    if path.name == "pretrained_model" and path.is_dir():
        return path

    # Step dir or symlink (e.g., checkpoints/060000/ or checkpoints/last)
    pretrained = path / "pretrained_model"
    if pretrained.is_dir():
        return pretrained

    # checkpoints/ dir containing 'last' symlink
    last = path / "last"
    if last.exists():
        pretrained = last / "pretrained_model"
        if pretrained.is_dir():
            return pretrained

    print(f"Error: Could not find pretrained_model/ directory from: {path}")
    print("Expected one of:")
    print("  - Path to pretrained_model/ directory directly")
    print("  - Step directory containing pretrained_model/")
    print("  - 'last' symlink containing pretrained_model/")
    print("  - checkpoints/ directory containing 'last' symlink")
    sys.exit(1)


def format_size(size_bytes: int) -> str:
    """Format byte size to human-readable string."""
    for unit in ["B", "KB", "MB", "GB"]:
        if size_bytes < 1024:
            return f"{size_bytes:.1f} {unit}"
        size_bytes /= 1024
    return f"{size_bytes:.1f} TB"


def push_checkpoint_to_hub(config: PushConfig):
    pretrained_dir = resolve_pretrained_model_dir(config.local_path)
    print(f"Resolved checkpoint directory: {pretrained_dir}")

    # Validate required files
    required = ["config.json", "model.safetensors"]
    for fname in required:
        if not (pretrained_dir / fname).exists():
            print(f"Error: Required file missing: {fname}")
            sys.exit(1)

    optional = ["train_config.json", "policy_preprocessor.json", "policy_postprocessor.json"]
    for fname in optional:
        if not (pretrained_dir / fname).exists():
            print(f"Warning: Optional file missing: {fname}")

    # Print info
    config_data = json.loads((pretrained_dir / "config.json").read_text())
    policy_type = config_data.get("type", "unknown")
    print(f"Policy type: {policy_type}")

    print("Files:")
    for f in sorted(pretrained_dir.iterdir()):
        if f.is_file():
            print(f"  {f.name:50s} {format_size(f.stat().st_size)}")

    # Upload
    api = HfApi()
    repo_id = api.create_repo(
        repo_id=config.repo_id,
        private=config.private,
        exist_ok=True,
    ).repo_id

    print(f"\nUploading to {repo_id}...")
    commit_info = api.upload_folder(
        repo_id=repo_id,
        repo_type="model",
        revision=config.revision,
        folder_path=str(pretrained_dir),
        commit_message="Upload policy checkpoint",
        allow_patterns=["*.safetensors", "*.json", "*.yaml", "*.md"],
        ignore_patterns=["*.tmp", "*.log"],
    )

    print(f"Successfully pushed to: {commit_info.repo_url}")


if __name__ == "__main__":
    config = tyro.cli(PushConfig)
    push_checkpoint_to_hub(config)
