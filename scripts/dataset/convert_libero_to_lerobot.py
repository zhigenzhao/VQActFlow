import dataclasses
import json
from pathlib import Path

import cv2
import h5py
import numpy as np
import tqdm
import tyro
from lerobot.datasets.lerobot_dataset import LeRobotDataset


@dataclasses.dataclass(frozen=True)
class DatasetConfig:
    use_videos: bool = True
    image_writer_processes: int = 10
    image_writer_threads: int = 5
    video_backend: str | None = None


DEFAULT_DATASET_CONFIG = DatasetConfig()


def get_task_description(hdf5_file: h5py.File) -> str:
    """Extract the task description from a LIBERO HDF5 file."""
    data_grp = hdf5_file["data"]
    if "problem_info" in data_grp.attrs:
        info = json.loads(data_grp.attrs["problem_info"])
        return info.get("language_instruction", "")
    return data_grp.attrs.get("env_name", "unknown_task")


def create_empty_dataset(
    repo_id: str,
    root: str = None,
    dataset_config: DatasetConfig = DEFAULT_DATASET_CONFIG,
    use_videos: bool = True,
    image_size: tuple[int, int] = (128, 128),
) -> LeRobotDataset:
    """Create an empty LeRobot dataset with the proper schema for LIBERO data."""
    vision_dtype = "video" if use_videos else "image"
    h, w = image_size

    return LeRobotDataset.create(
        repo_id=repo_id,
        root=root,
        robot_type="panda",
        fps=20,
        features={
            "observation.images.image": {
                "dtype": vision_dtype,
                "shape": (h, w, 3),
                "names": ["height", "width", "channel"],
            },
            "observation.images.image2": {
                "dtype": vision_dtype,
                "shape": (h, w, 3),
                "names": ["height", "width", "channel"],
            },
            "observation.state": {
                "dtype": "float32",
                "shape": (8,),
                "names": ["state"],
            },
            "action": {
                "dtype": "float32",
                "shape": (7,),
                "names": ["action"],
            },
        },
        image_writer_threads=dataset_config.image_writer_threads,
        image_writer_processes=dataset_config.image_writer_processes,
        use_videos=use_videos,
        video_backend=dataset_config.video_backend,
    )


def _resize_images(images: np.ndarray, target_hw: tuple[int, int]) -> np.ndarray:
    """Resize a batch of images (T, H, W, C) to target (H, W) if needed."""
    if images.shape[1:3] == target_hw:
        return images
    th, tw = target_hw
    out = np.empty((len(images), th, tw, images.shape[3]), dtype=images.dtype)
    for i in range(len(images)):
        out[i] = cv2.resize(images[i], (tw, th), interpolation=cv2.INTER_AREA)
    return out


def populate_dataset(
    dataset: LeRobotDataset,
    hdf5_files: list[Path],
    num_episodes: int = None,
    image_size: tuple[int, int] = (128, 128),
) -> LeRobotDataset:
    """Populate the LeRobot dataset with data from LIBERO HDF5 files."""
    total_episodes_processed = 0

    for hdf5_path in hdf5_files:
        print(f"\nProcessing {hdf5_path.name}")

        with h5py.File(hdf5_path, "r") as f:
            task = get_task_description(f)
            print(f"  Task: {task}")

            # Sort demo keys numerically
            demo_keys = sorted(
                [k for k in f["data"].keys() if k.startswith("demo_")],
                key=lambda k: int(k.split("_")[1]),
            )

            for demo_key in tqdm.tqdm(demo_keys, desc=f"  {hdf5_path.stem}"):
                if num_episodes is not None and total_episodes_processed >= num_episodes:
                    return dataset

                demo = f["data"][demo_key]

                # Load arrays in bulk and flip 180° to match HuggingFaceVLA/libero convention.
                # LIBERO HDF5 stores raw OpenGL images; the lerobot LiberoProcessorStep
                # applies the same flip to live env observations at inference time.
                agentview = demo["obs"]["agentview_rgb"][:][:, ::-1, ::-1]
                eye_in_hand = demo["obs"]["eye_in_hand_rgb"][:][:, ::-1, ::-1]

                # Resize to target resolution if HDF5 images differ from desired size.
                agentview = _resize_images(agentview, image_size)
                eye_in_hand = _resize_images(eye_in_hand, image_size)

                ee_pos = demo["obs"]["ee_pos"][:]
                ee_ori = demo["obs"]["ee_ori"][:]
                gripper = demo["obs"]["gripper_states"][:]
                actions = demo["actions"][:]

                num_timesteps = len(actions)

                # Compose state: ee_pos(3) + ee_ori(3) + gripper_states(2) = 8
                states = np.concatenate([ee_pos, ee_ori, gripper], axis=1).astype(np.float32)

                for t in range(num_timesteps):
                    frame_data = {
                        "observation.images.image": agentview[t],
                        "observation.images.image2": eye_in_hand[t],
                        "observation.state": states[t],
                        "action": actions[t].astype(np.float32),
                        "task": task,
                    }
                    dataset.add_frame(frame_data)

                dataset.save_episode()
                total_episodes_processed += 1

        print(f"  Completed {hdf5_path.name} ({total_episodes_processed} episodes so far)")

    return dataset


def port_libero(
    data_path: Path,
    repo_id: str,
    root_dir: str | None = None,
    *,
    use_videos: bool = True,
    push_to_hub: bool = True,
    private: bool = True,
    dataset_config: DatasetConfig = DEFAULT_DATASET_CONFIG,
    num_episodes: int | None = None,
    image_size: tuple[int, int] = (128, 128),
):
    """Convert LIBERO HDF5 dataset(s) to LeRobot dataset format.

    Args:
        data_path: Path to a single HDF5 file or a directory containing HDF5 files.
        repo_id: Repository ID for the dataset.
        root_dir: Root directory to save the dataset.
        use_videos: Whether to use video format for images.
        push_to_hub: Whether to push the dataset to Hugging Face Hub.
        private: Whether the hub dataset should be private.
        dataset_config: Configuration for dataset creation.
        num_episodes: Maximum number of episodes to process (None = all).
        image_size: Target (H, W) for stored images. Default 128x128 matches the
            native LIBERO HDF5 resolution. Set the LIBERO env's observation_height
            and observation_width to the same value at eval time.
    """
    # Discover HDF5 files
    if data_path.is_dir():
        hdf5_files = sorted(data_path.glob("*.hdf5"))
        if not hdf5_files:
            print(f"Error: No HDF5 files found in {data_path}")
            return
        print(f"Found {len(hdf5_files)} HDF5 files in {data_path}")
    elif data_path.is_file():
        hdf5_files = [data_path]
    else:
        print(f"Error: {data_path} does not exist")
        return

    # Create empty dataset
    dataset = create_empty_dataset(
        repo_id,
        root_dir,
        dataset_config=dataset_config,
        use_videos=use_videos,
        image_size=image_size,
    )

    # Populate dataset
    dataset = populate_dataset(dataset, hdf5_files, num_episodes, image_size=image_size)

    # Finalize
    print("Finalizing dataset...")
    dataset.finalize()

    # Push to hub if requested
    if push_to_hub:
        print("Pushing dataset to Hugging Face Hub...")
        dataset.push_to_hub(private=private)

    print(f"Successfully created dataset: {repo_id}")


if __name__ == "__main__":
    tyro.cli(port_libero)
