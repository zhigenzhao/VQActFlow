"""Upload the locally patched lerobot/libero to a new private repo.

Run AFTER `compute_libero_stats.py` has populated full per-feature stats in
`~/.cache/huggingface/lerobot/lerobot/libero/meta/stats.json`.

Steps:
1. Load the dataset from the local cache (no re-download).
2. Validate that stats.json has real stats for the camera keys.
3. Temporarily move the `stats.json.bak` file out of the dataset root so it
   doesn't get uploaded (lerobot's push_to_hub ignores only `images/` + `videos/`
   by default and doesn't accept a custom ignore list).
4. Override `repo_id` on the dataset + metadata and call `push_to_hub` with
   `private=True, upload_large_folder=True`.
5. Restore the .bak file.

Usage:
    .venv/bin/python scripts/upload_libero_patched.py
"""

from __future__ import annotations

import json
import logging
import shutil
from pathlib import Path

from lerobot.datasets.lerobot_dataset import LeRobotDataset

SRC_REPO_ID = "lerobot/libero"
DST_REPO_ID = "kelvinzhaozg/libero"


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )

    logging.info("Loading %s from local cache", SRC_REPO_ID)
    dataset = LeRobotDataset(repo_id=SRC_REPO_ID)
    root = dataset.meta.root
    stats_path = root / "meta" / "stats.json"

    with stats_path.open() as f:
        stats = json.load(f)

    cam_keys = dataset.meta.camera_keys
    logging.info("camera_keys=%s", cam_keys)
    for cam in cam_keys:
        if cam not in stats:
            raise RuntimeError(f"{cam} missing from stats.json; run compute_libero_stats.py first")
        missing = {"mean", "std", "min", "max", "count"} - set(stats[cam].keys())
        if missing:
            raise RuntimeError(f"{cam} missing stats keys {missing}; rerun compute_libero_stats.py")
        logging.info("%s stats keys OK: %s", cam, sorted(stats[cam].keys()))

    # Temporarily move stats.json.bak (and any other .bak) out of the root so
    # it doesn't get uploaded. push_to_hub only ignores images/ and videos/.
    stash_dir = root.parent / f"{root.name}.upload_stash"
    stash_dir.mkdir(parents=True, exist_ok=True)
    stashed: list[tuple[Path, Path]] = []
    for bak in root.rglob("*.bak"):
        rel = bak.relative_to(root)
        dest = stash_dir / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(bak), str(dest))
        stashed.append((bak, dest))
        logging.info("Stashed %s -> %s", bak, dest)

    try:
        logging.info("Retargeting push to %s", DST_REPO_ID)
        dataset.repo_id = DST_REPO_ID
        dataset.meta.repo_id = DST_REPO_ID

        logging.info("Starting push_to_hub(private=True, upload_large_folder=True)")
        dataset.push_to_hub(
            private=True,
            upload_large_folder=True,
            tags=["libero", "lerobot", "patched-stats"],
            tag_version=True,
        )
        logging.info("Upload complete: https://huggingface.co/datasets/%s", DST_REPO_ID)
    finally:
        # Restore stashed files.
        for original, stashed_path in stashed:
            original.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(stashed_path), str(original))
            logging.info("Restored %s", original)
        # Clean up empty stash directory.
        if stash_dir.exists():
            try:
                # Remove empty subdirs
                for sub in sorted(stash_dir.rglob("*"), reverse=True):
                    if sub.is_dir() and not any(sub.iterdir()):
                        sub.rmdir()
                if not any(stash_dir.iterdir()):
                    stash_dir.rmdir()
            except OSError as e:
                logging.warning("Could not clean stash dir %s: %s", stash_dir, e)


if __name__ == "__main__":
    main()
