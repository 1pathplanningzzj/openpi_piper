#!/usr/bin/env python3
"""Generate depth sidecars for the real-robot LeRobot dataset."""

from __future__ import annotations

import argparse
import io
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from PIL import Image
from tqdm import tqdm

OPENPI_ROOT = Path("/home/zijianzhang/openpi")
if str(OPENPI_ROOT) not in sys.path:
    sys.path.insert(0, str(OPENPI_ROOT))

from scripts.generate_depth_for_libero import load_depth_anything_v2, predict_depth

SCHEMA_VERSION = 1
MAIN_IMAGE_KEY = "observation.images.cam_high"
WRIST_IMAGE_KEY = "observation.images.cam_left_wrist"


def decode_image(cell) -> Image.Image:
    image_bytes = cell["bytes"] if isinstance(cell, dict) else cell
    return Image.open(io.BytesIO(image_bytes)).convert("RGB")


def resolve_episode_paths(dataset_root: Path, chunk: str | None, limit: int | None) -> list[Path]:
    data_root = dataset_root / "data"
    if chunk is not None:
        paths = sorted((data_root / chunk).glob("episode_*.parquet"))
    else:
        paths = sorted(data_root.glob("chunk-*/episode_*.parquet"))
    if limit is not None:
        paths = paths[:limit]
    return paths


def process_episode(parquet_path: Path, output_path: Path, model, device: str) -> None:
    table = pq.read_table(parquet_path)
    episode = table.to_pydict()
    num_frames = len(episode["frame_index"])
    if num_frames == 0:
        raise ValueError(f"Episode has no frames: {parquet_path}")

    depth_maps: list[np.ndarray] = []
    wrist_depth_maps: list[np.ndarray] = []

    for frame_idx in range(num_frames):
        image = decode_image(episode[MAIN_IMAGE_KEY][frame_idx])
        wrist_image = decode_image(episode[WRIST_IMAGE_KEY][frame_idx])

        main_size = (image.height, image.width)
        wrist_size = (wrist_image.height, wrist_image.width)
        depth_maps.append(predict_depth(model, image, device=device, original_size=main_size).astype(np.float32))
        wrist_depth_maps.append(
            predict_depth(model, wrist_image, device=device, original_size=wrist_size).astype(np.float32)
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    episode_index = int(episode["episode_index"][0]) if episode.get("episode_index") else -1
    task_index = int(episode["task_index"][0]) if episode.get("task_index") else -1
    np.savez_compressed(
        output_path,
        depth=np.stack(depth_maps, axis=0).astype(np.float32),
        wrist_depth=np.stack(wrist_depth_maps, axis=0).astype(np.float32),
        episode_index=np.array(episode_index, dtype=np.int32),
        task_index=np.array(task_index, dtype=np.int32),
        source_parquet=np.array(str(parquet_path)),
        schema_version=np.array(SCHEMA_VERSION, dtype=np.int32),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate depth sidecars for the real-robot LeRobot dataset")
    parser.add_argument(
        "--dataset-root",
        type=str,
        default="/data/zijianzhang/lerobot_dataset_0416/local/real_robot_data_0416",
    )
    parser.add_argument(
        "--output-root",
        type=str,
        default="/data/zijianzhang/real_robot_data_0416_sidecars/depth_sidecars_da2",
    )
    parser.add_argument("--model-size", type=str, choices=["small", "base", "large"], default="small")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--chunk", type=str, default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--skip-existing", action="store_true")
    args = parser.parse_args()

    dataset_root = Path(args.dataset_root)
    output_root = Path(args.output_root)
    episode_paths = resolve_episode_paths(dataset_root, args.chunk, args.limit)
    print(f"Found {len(episode_paths)} episode(s) under {dataset_root}")

    model = load_depth_anything_v2(args.model_size, args.device)

    for parquet_path in tqdm(episode_paths, desc="episodes"):
        output_path = output_root / parquet_path.relative_to(dataset_root).with_suffix(".npz")
        if args.skip_existing and output_path.exists():
            continue
        process_episode(parquet_path, output_path, model, args.device)
        print(f"Wrote {output_path}")


if __name__ == "__main__":
    main()
