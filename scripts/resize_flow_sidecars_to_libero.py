#!/usr/bin/env python3
"""Resize real-robot flow sidecars to the 256x256 LIBERO-aligned format.

This keeps the same `.npz` keys used by openpi training while resizing the spatial
resolution to match LIBERO flow sidecars.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import cv2
import numpy as np


FLOW2D_KEY = "flow_2d"
FLOW3D_KEY = "flow_3d"
MASK_KEY = "valid_mask"
INTRINSICS_KEY = "intrinsics"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source-root",
        type=Path,
        default=Path("/data/zijianzhang/real_robot_data_0416_trimmed_sidecars/flow_sidecars_raft"),
        help="Existing real-robot flow sidecar root.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("/data/zijianzhang/real_robot_data_0416_trimmed_sidecars/flow_sidecars_raft_libero256"),
        help="Destination root for resized LIBERO-aligned flow sidecars.",
    )
    parser.add_argument("--target-height", type=int, default=256)
    parser.add_argument("--target-width", type=int, default=256)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def resize_intrinsics(intrinsics: np.ndarray, src_hw: tuple[int, int], dst_hw: tuple[int, int]) -> np.ndarray:
    src_h, src_w = src_hw
    dst_h, dst_w = dst_hw
    if (src_h, src_w) == (dst_h, dst_w):
        return intrinsics.astype(np.float32, copy=True)
    scale_x = dst_w / src_w
    scale_y = dst_h / src_h
    out = intrinsics.astype(np.float32, copy=True)
    out[0, 0] *= scale_x
    out[1, 1] *= scale_y
    out[0, 2] *= scale_x
    out[1, 2] *= scale_y
    return out


def resize_flow_fields(flow_2d: np.ndarray, flow_3d: np.ndarray, valid_mask: np.ndarray, dst_hw: tuple[int, int]):
    num_frames, src_h, src_w = valid_mask.shape
    dst_h, dst_w = dst_hw
    if (src_h, src_w) == (dst_h, dst_w):
        return flow_2d.astype(np.float32, copy=False), flow_3d.astype(np.float32, copy=False), valid_mask.astype(np.bool_, copy=False)

    scale_x = dst_w / src_w
    scale_y = dst_h / src_h
    resized_flow_2d = np.empty((num_frames, dst_h, dst_w, 2), dtype=np.float32)
    resized_flow_3d = np.empty((num_frames, dst_h, dst_w, 3), dtype=np.float32)
    resized_mask = np.empty((num_frames, dst_h, dst_w), dtype=np.bool_)

    for idx in range(num_frames):
        fx = cv2.resize(flow_2d[idx, ..., 0], (dst_w, dst_h), interpolation=cv2.INTER_LINEAR) * scale_x
        fy = cv2.resize(flow_2d[idx, ..., 1], (dst_w, dst_h), interpolation=cv2.INTER_LINEAR) * scale_y
        resized_flow_2d[idx] = np.stack([fx, fy], axis=-1).astype(np.float32, copy=False)

        for channel in range(3):
            resized_flow_3d[idx, ..., channel] = cv2.resize(
                flow_3d[idx, ..., channel],
                (dst_w, dst_h),
                interpolation=cv2.INTER_LINEAR,
            ).astype(np.float32, copy=False)

        resized_mask[idx] = cv2.resize(
            valid_mask[idx].astype(np.uint8),
            (dst_w, dst_h),
            interpolation=cv2.INTER_NEAREST,
        ).astype(bool)

        resized_flow_2d[idx][~resized_mask[idx]] = 0.0
        resized_flow_3d[idx][~resized_mask[idx]] = 0.0

    return resized_flow_2d, resized_flow_3d, resized_mask


def main() -> None:
    args = parse_args()
    if not args.source_root.exists():
        raise FileNotFoundError(f"Missing source root: {args.source_root}")
    if args.output_root.exists():
        if not args.overwrite:
            raise FileExistsError(f"Output root exists: {args.output_root}. Pass --overwrite to replace it.")
        shutil.rmtree(args.output_root)

    target_hw = (args.target_height, args.target_width)
    sidecar_paths = sorted((args.source_root / "data").glob("chunk-*/*.npz"))
    if not sidecar_paths:
        raise FileNotFoundError(f"No flow sidecars found under {args.source_root / 'data'}")

    for index, source_path in enumerate(sidecar_paths, start=1):
        with np.load(source_path, allow_pickle=False) as data:
            flow_2d = data[FLOW2D_KEY].astype(np.float32, copy=False)
            flow_3d = data[FLOW3D_KEY].astype(np.float32, copy=False)
            valid_mask = data[MASK_KEY].astype(np.bool_, copy=False)
            src_hw = tuple(int(v) for v in valid_mask.shape[1:3])
            resized_flow_2d, resized_flow_3d, resized_mask = resize_flow_fields(flow_2d, flow_3d, valid_mask, target_hw)

            payload = {
                FLOW2D_KEY: resized_flow_2d,
                FLOW3D_KEY: resized_flow_3d,
                MASK_KEY: resized_mask,
            }
            for key in data.files:
                if key in payload:
                    continue
                value = data[key]
                if key == INTRINSICS_KEY:
                    payload[key] = resize_intrinsics(value, src_hw, target_hw)
                else:
                    payload[key] = value

        output_path = args.output_root / source_path.relative_to(args.source_root)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(output_path, **payload)

        if index % 20 == 0 or index == len(sidecar_paths):
            print(f"[{index:4d}/{len(sidecar_paths):4d}] wrote {output_path}")

    print(f"Done. Resized LIBERO-aligned flow sidecars written to: {args.output_root}")


if __name__ == "__main__":
    main()
