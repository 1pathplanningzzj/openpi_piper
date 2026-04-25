#!/usr/bin/env python3
"""Embed per-frame real-robot depth sidecars into a LeRobot dataset.

This converts the real-robot dataset to the same training pattern used by openpi
LIBERO gaussian training:
- depth is stored inline in each parquet row
- flow stays as an external sidecar

The output dataset keeps the original RGB/image columns unchanged and appends:
- `observation.depth`
- `observation.wrist_depth`

The stored depth format matches the openpi LIBERO depth dataset:
- each depth frame is resized to 256x256 by default
- each parquet cell stores raw float32 bytes for one depth frame
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source-root",
        type=Path,
        default=Path("/data/zijianzhang/lerobot_dataset_0416_trimmed/local/real_robot_data_0416"),
        help="Existing LeRobot dataset root.",
    )
    parser.add_argument(
        "--depth-root",
        type=Path,
        default=Path("/data/zijianzhang/real_robot_data_0416_trimmed_sidecars/depth_sidecars_da2"),
        help="Depth sidecar root containing data/chunk-*/episode_*.npz files.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("/data/zijianzhang/lerobot_dataset_0416_trimmed/local/real_robot_data_0416_inline_depth"),
        help="Destination LeRobot dataset root with inline depth columns.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Delete the output directory first if it already exists.",
    )
    parser.add_argument(
        "--compression",
        default="zstd",
        help="Parquet compression codec for rewritten episode files.",
    )
    parser.add_argument(
        "--depth-height",
        type=int,
        default=256,
        help="Output inline depth height. Matches openpi LIBERO by default.",
    )
    parser.add_argument(
        "--depth-width",
        type=int,
        default=256,
        help="Output inline depth width. Matches openpi LIBERO by default.",
    )
    return parser.parse_args()


def _episode_index_from_path(parquet_path: Path) -> int:
    stem = parquet_path.stem
    prefix = "episode_"
    if not stem.startswith(prefix):
        raise ValueError(f"Unexpected parquet filename: {parquet_path.name}")
    return int(stem[len(prefix) :])


def _sidecar_path(depth_root: Path, episode_index: int) -> Path:
    chunk_name = f"chunk-{episode_index // 1000:03d}"
    return depth_root / "data" / chunk_name / f"episode_{episode_index:06d}.npz"


def _resize_depth_sequence(
    depth_sequence: np.ndarray,
    target_hw: tuple[int, int],
) -> np.ndarray:
    depth_sequence = np.asarray(depth_sequence, dtype=np.float32)
    if depth_sequence.ndim != 3:
        raise ValueError(f"Expected depth sequence with shape [T,H,W], got {depth_sequence.shape}")

    target_h, target_w = target_hw
    if depth_sequence.shape[1:] == (target_h, target_w):
        return depth_sequence

    depth_tensor = torch.from_numpy(depth_sequence).unsqueeze(1)
    resized = F.interpolate(
        depth_tensor,
        size=(target_h, target_w),
        mode="bilinear",
        align_corners=False,
    )
    return resized.squeeze(1).numpy()


def _make_depth_column(depth_sequence: np.ndarray) -> pa.Array:
    depth_sequence = np.asarray(depth_sequence, dtype=np.float32)
    if depth_sequence.ndim != 3:
        raise ValueError(f"Expected depth sequence with shape [T,H,W], got {depth_sequence.shape}")
    return pa.array([frame.astype(np.float32, copy=False).tobytes() for frame in depth_sequence], type=pa.binary())


def _copy_metadata(source_root: Path, output_root: Path) -> None:
    shutil.copytree(source_root / "meta", output_root / "meta")

    readme_path = source_root / "README.md"
    if readme_path.exists():
        shutil.copy2(readme_path, output_root / "README.md")

    videos_dir = source_root / "videos"
    if videos_dir.exists():
        shutil.copytree(videos_dir, output_root / "videos")


def _update_info_json(output_root: Path, depth_shape: tuple[int, int]) -> None:
    info_path = output_root / "meta" / "info.json"
    info = json.loads(info_path.read_text())
    features = info["features"]
    features["observation.depth"] = {
        "dtype": "binary",
        "shape": [1],
        "names": None,
    }
    features["observation.wrist_depth"] = {
        "dtype": "binary",
        "shape": [1],
        "names": None,
    }
    info_path.write_text(json.dumps(info, indent=4, ensure_ascii=False) + "\n")


def _iter_episode_parquets(source_root: Path) -> list[Path]:
    return sorted((source_root / "data").glob("chunk-*/*.parquet"))


def main() -> None:
    args = _parse_args()

    if not args.source_root.exists():
        raise FileNotFoundError(f"Source dataset root does not exist: {args.source_root}")
    if not args.depth_root.exists():
        raise FileNotFoundError(f"Depth sidecar root does not exist: {args.depth_root}")

    if args.output_root.exists():
        if not args.overwrite:
            raise FileExistsError(
                f"Output root already exists: {args.output_root}. Pass --overwrite to replace it."
            )
        shutil.rmtree(args.output_root)

    args.output_root.mkdir(parents=True, exist_ok=False)
    _copy_metadata(args.source_root, args.output_root)
    depth_shape = (args.depth_height, args.depth_width)
    _update_info_json(args.output_root, depth_shape)

    parquet_paths = _iter_episode_parquets(args.source_root)
    if not parquet_paths:
        raise FileNotFoundError(f"No parquet episodes found under: {args.source_root / 'data'}")

    total_frames = 0
    for episode_num, parquet_path in enumerate(parquet_paths, start=1):
        episode_index = _episode_index_from_path(parquet_path)
        sidecar_path = _sidecar_path(args.depth_root, episode_index)
        if not sidecar_path.exists():
            raise FileNotFoundError(f"Missing depth sidecar for episode {episode_index}: {sidecar_path}")

        table = pq.read_table(parquet_path)
        with np.load(sidecar_path, allow_pickle=False) as sidecar:
            if "depth" not in sidecar or "wrist_depth" not in sidecar:
                raise KeyError(f"Depth sidecar missing required arrays: {sidecar_path}")
            main_depth = _resize_depth_sequence(np.asarray(sidecar["depth"], dtype=np.float32), depth_shape)
            wrist_depth = _resize_depth_sequence(np.asarray(sidecar["wrist_depth"], dtype=np.float32), depth_shape)

        if main_depth.shape[0] != table.num_rows:
            raise ValueError(
                f"Main depth length mismatch for episode {episode_index}: "
                f"parquet has {table.num_rows} rows, sidecar has {main_depth.shape[0]} frames"
            )
        if wrist_depth.shape[0] != table.num_rows:
            raise ValueError(
                f"Wrist depth length mismatch for episode {episode_index}: "
                f"parquet has {table.num_rows} rows, sidecar has {wrist_depth.shape[0]} frames"
            )

        if "observation.depth" in table.column_names or "observation.wrist_depth" in table.column_names:
            raise ValueError(f"Depth columns already exist in parquet: {parquet_path}")

        table = table.append_column("observation.depth", _make_depth_column(main_depth))
        table = table.append_column("observation.wrist_depth", _make_depth_column(wrist_depth))

        output_parquet = args.output_root / parquet_path.relative_to(args.source_root)
        output_parquet.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(table, output_parquet, compression=args.compression)

        total_frames += table.num_rows
        if episode_num % 20 == 0 or episode_num == len(parquet_paths):
            print(
                f"[{episode_num:4d}/{len(parquet_paths):4d}] wrote {output_parquet} "
                f"({table.num_rows} frames, cumulative {total_frames})"
            )

    print(f"Done. Inline-depth dataset written to: {args.output_root}")
    print("Flow sidecars are unchanged; keep pointing training at the existing flow_root.")


if __name__ == "__main__":
    main()
