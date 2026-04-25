"""Transforms for loading depth and flow supervision from sidecars or parquet fields."""

from pathlib import Path

import numpy as np
import torch


class LoadDepthTransform:
    """Load depth supervision from episode sidecars or inline parquet fields."""

    def __init__(
        self,
        depth_root: str | None = None,
        temporal_offsets: tuple[int, ...] | list[int] | None = None,
        use_depth: bool = True,
        depth_key: str = "depth",
        wrist_depth_key: str = "wrist_depth",
    ):
        self.depth_root = Path(depth_root) if depth_root else None
        self.temporal_offsets = tuple(int(value) for value in (temporal_offsets or (0,)))
        self.use_depth = use_depth
        self.depth_key = depth_key
        self.wrist_depth_key = wrist_depth_key
        self._episode_cache: dict[Path, dict[str, np.ndarray | None]] = {}

    def _coerce_scalar_int(self, value) -> int:
        if isinstance(value, torch.Tensor):
            value = value.detach().cpu().numpy()
        if isinstance(value, np.ndarray):
            if value.size != 1:
                raise ValueError(f"Expected scalar metadata, got array with shape {value.shape}")
            value = value.reshape(-1)[0]
        if isinstance(value, (list, tuple)):
            if len(value) != 1:
                raise ValueError(f"Expected scalar metadata, got sequence of length {len(value)}")
            value = value[0]
        return int(value)

    def _sidecar_path(self, episode_index: int) -> Path:
        if self.depth_root is None:
            raise ValueError("depth_root is not configured")
        chunk_name = f"chunk-{episode_index // 1000:03d}"
        return self.depth_root / "data" / chunk_name / f"episode_{episode_index:06d}.npz"

    def _load_episode(self, sidecar_path: Path) -> dict[str, np.ndarray | None]:
        cached = self._episode_cache.get(sidecar_path)
        if cached is not None:
            return cached

        if not sidecar_path.exists():
            raise FileNotFoundError(f"Missing depth sidecar: {sidecar_path}")

        with np.load(sidecar_path, allow_pickle=False) as data:
            cached = {
                "depth": data["depth"].astype(np.float32, copy=False) if "depth" in data else None,
                "wrist_depth": data["wrist_depth"].astype(np.float32, copy=False) if "wrist_depth" in data else None,
            }

        self._episode_cache[sidecar_path] = cached
        if len(self._episode_cache) > 8:
            oldest_key = next(iter(self._episode_cache))
            self._episode_cache.pop(oldest_key, None)
        return cached

    def _normalize_depth_sequence(self, depth_sequence: np.ndarray | None) -> np.ndarray | None:
        if depth_sequence is None:
            return None
        depth_sequence = np.asarray(depth_sequence, dtype=np.float32)
        if depth_sequence.ndim == 4 and depth_sequence.shape[1] == 1:
            depth_sequence = depth_sequence[:, 0]
        elif depth_sequence.ndim == 4 and depth_sequence.shape[-1] == 1:
            depth_sequence = depth_sequence[..., 0]
        if depth_sequence.ndim != 3:
            raise ValueError(f"Expected depth sequence with shape [T,H,W], got {depth_sequence.shape}")
        return depth_sequence

    def _slice_temporal_depth(self, depth_sequence: np.ndarray | None, frame_index: int) -> np.ndarray | None:
        depth_sequence = self._normalize_depth_sequence(depth_sequence)
        if depth_sequence is None:
            return None
        num_frames, height, width = depth_sequence.shape
        output = np.zeros((len(self.temporal_offsets), 1, height, width), dtype=np.float32)
        for out_idx, offset in enumerate(self.temporal_offsets):
            src_idx = frame_index + offset
            if 0 <= src_idx < num_frames:
                output[out_idx, 0] = depth_sequence[src_idx]
        return output

    def _decode_depth_map(self, depth_data, depth_shape: tuple[int, int] | None = None) -> np.ndarray:
        if isinstance(depth_data, bytes):
            depth_array = np.frombuffer(depth_data, dtype=np.float32)
            if depth_shape is None:
                side = int(round(np.sqrt(depth_array.size)))
                if side * side != depth_array.size:
                    raise ValueError(f"Cannot infer square depth shape from {depth_array.size} float32 values")
                depth_shape = (side, side)
            return depth_array.reshape(depth_shape)
        return np.array(depth_data, dtype=np.float32)

    def _depth_to_tensor(self, depth_value) -> torch.Tensor:
        if isinstance(depth_value, torch.Tensor):
            depth_tensor = depth_value.detach().cpu().to(dtype=torch.float32)
            if depth_tensor.ndim == 2:
                return depth_tensor.unsqueeze(0).unsqueeze(0)
            if depth_tensor.ndim == 3:
                return depth_tensor.unsqueeze(1)
            if depth_tensor.ndim == 4:
                if depth_tensor.shape[1] == 1:
                    return depth_tensor
                if depth_tensor.shape[-1] == 1:
                    return depth_tensor.permute(0, 3, 1, 2).contiguous()
            raise ValueError(f"Expected inline depth tensor with 2-4 dims, got {depth_tensor.shape}")

        if isinstance(depth_value, np.ndarray):
            return self._depth_to_tensor(torch.from_numpy(np.asarray(depth_value, dtype=np.float32)))

        if isinstance(depth_value, (list, tuple)):
            depth_frames = [self._decode_depth_map(depth_data) for depth_data in depth_value]
            return torch.from_numpy(np.stack([frame.copy() for frame in depth_frames], axis=0)).unsqueeze(1)

        depth_map = self._decode_depth_map(depth_value)
        if depth_map.ndim == 2:
            return torch.from_numpy(depth_map.copy()).unsqueeze(0).unsqueeze(0)
        if depth_map.ndim == 3:
            return torch.from_numpy(depth_map.copy()).unsqueeze(1)
        raise ValueError(f"Expected inline depth map with 2 or 3 dims, got {depth_map.shape}")

    def _load_inline_depth(self, sample: dict) -> dict:
        if self.depth_key in sample:
            sample["observation/depth"] = self._depth_to_tensor(sample[self.depth_key])

        if self.wrist_depth_key in sample:
            sample["observation/wrist_depth"] = self._depth_to_tensor(sample[self.wrist_depth_key])

        return sample

    def __call__(self, sample: dict) -> dict:
        if not self.use_depth:
            return sample

        if self.depth_root is not None and "episode_index" in sample and "frame_index" in sample:
            episode_index = self._coerce_scalar_int(sample["episode_index"])
            frame_index = self._coerce_scalar_int(sample["frame_index"])
            episode_data = self._load_episode(self._sidecar_path(episode_index))
            depth_tensor = self._slice_temporal_depth(episode_data.get("depth"), frame_index)
            wrist_depth_tensor = self._slice_temporal_depth(episode_data.get("wrist_depth"), frame_index)
            if depth_tensor is not None:
                sample["observation/depth"] = depth_tensor
            if wrist_depth_tensor is not None:
                sample["observation/wrist_depth"] = wrist_depth_tensor
            return sample

        return self._load_inline_depth(sample)


class LoadFlowTransform:
    """Load precomputed pseudo scene flow sidecars for LeRobot episodes."""

    def __init__(self, flow_root: str | None, future_horizon: int = 1):
        self.flow_root = Path(flow_root) if flow_root else None
        self.future_horizon = max(1, int(future_horizon))
        self._episode_cache: dict[Path, dict[str, np.ndarray]] = {}
        self._grid_cache: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}
        self._target_cache: dict[tuple[Path, int], tuple[np.ndarray, np.ndarray]] = {}

    def _coerce_scalar_int(self, value) -> int:
        if isinstance(value, torch.Tensor):
            value = value.detach().cpu().numpy()
        if isinstance(value, np.ndarray):
            if value.size != 1:
                raise ValueError(f"Expected scalar metadata, got array with shape {value.shape}")
            value = value.reshape(-1)[0]
        if isinstance(value, (list, tuple)):
            if len(value) != 1:
                raise ValueError(f"Expected scalar metadata, got sequence of length {len(value)}")
            value = value[0]
        return int(value)

    def _sidecar_path(self, episode_index: int) -> Path:
        if self.flow_root is None:
            raise ValueError("flow_root is not configured")
        chunk_name = f"chunk-{episode_index // 1000:03d}"
        return self.flow_root / "data" / chunk_name / f"episode_{episode_index:06d}.npz"

    def _load_episode(self, sidecar_path: Path) -> dict[str, np.ndarray]:
        cached = self._episode_cache.get(sidecar_path)
        if cached is not None:
            return cached

        if not sidecar_path.exists():
            raise FileNotFoundError(f"Missing flow sidecar: {sidecar_path}")

        with np.load(sidecar_path, allow_pickle=False) as data:
            cached = {
                "flow_2d": data["flow_2d"].astype(np.float32, copy=False),
                "flow_3d": data["flow_3d"].astype(np.float32, copy=False),
                "valid_mask": data["valid_mask"].astype(np.bool_, copy=False),
            }

        self._episode_cache[sidecar_path] = cached
        if len(self._episode_cache) > 8:
            oldest_key = next(iter(self._episode_cache))
            self._episode_cache.pop(oldest_key, None)
        return cached

    def _bilinear_sample_field(self, field: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
        height, width = field.shape[:2]
        x0 = np.floor(xs).astype(np.int32)
        y0 = np.floor(ys).astype(np.int32)
        x1 = x0 + 1
        y1 = y0 + 1

        wx = xs - x0.astype(np.float32)
        wy = ys - y0.astype(np.float32)

        x0_clip = np.clip(x0, 0, width - 1)
        x1_clip = np.clip(x1, 0, width - 1)
        y0_clip = np.clip(y0, 0, height - 1)
        y1_clip = np.clip(y1, 0, height - 1)

        wa = (1.0 - wx) * (1.0 - wy)
        wb = (1.0 - wx) * wy
        wc = wx * (1.0 - wy)
        wd = wx * wy

        return (
            wa[..., None] * field[y0_clip, x0_clip]
            + wb[..., None] * field[y1_clip, x0_clip]
            + wc[..., None] * field[y0_clip, x1_clip]
            + wd[..., None] * field[y1_clip, x1_clip]
        ).astype(np.float32)

    def _sample_mask(self, mask: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
        height, width = mask.shape
        in_bounds = (xs >= 0.0) & (xs <= (width - 1)) & (ys >= 0.0) & (ys <= (height - 1))
        xi = np.rint(xs).astype(np.int32)
        yi = np.rint(ys).astype(np.int32)
        xi = np.clip(xi, 0, width - 1)
        yi = np.clip(yi, 0, height - 1)
        sampled = np.zeros_like(mask, dtype=np.bool_)
        sampled[in_bounds] = mask[yi[in_bounds], xi[in_bounds]]
        return sampled

    def _compose_anchor_flow_targets(
        self,
        sidecar_path: Path,
        flow_2d: np.ndarray,
        flow_3d: np.ndarray,
        valid_mask: np.ndarray,
        frame_index: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        cache_key = (sidecar_path, frame_index)
        cached_targets = self._target_cache.get(cache_key)
        if cached_targets is not None:
            return cached_targets

        height, width = flow_3d.shape[1:3]
        flow_targets = np.zeros((self.future_horizon, height, width, 3), dtype=np.float32)
        mask_targets = np.zeros((self.future_horizon, height, width), dtype=np.bool_)

        max_pairs = flow_3d.shape[0]
        if frame_index >= max_pairs:
            self._remember_flow_targets(cache_key, flow_targets, mask_targets)
            return flow_targets, mask_targets

        grid_key = (height, width)
        cached_grid = self._grid_cache.get(grid_key)
        if cached_grid is None:
            cached_grid = np.meshgrid(
                np.arange(width, dtype=np.float32),
                np.arange(height, dtype=np.float32),
                indexing="xy",
            )
            self._grid_cache[grid_key] = cached_grid
        grid_x, grid_y = cached_grid
        track_x = grid_x.copy()
        track_y = grid_y.copy()
        accumulated_flow = np.zeros((height, width, 3), dtype=np.float32)
        trajectory_valid = np.ones((height, width), dtype=np.bool_)

        max_horizon = min(self.future_horizon, max_pairs - frame_index)
        for horizon_idx in range(max_horizon):
            step_index = frame_index + horizon_idx

            sampled_flow_2d = self._bilinear_sample_field(flow_2d[step_index], track_x, track_y)
            sampled_flow_3d = self._bilinear_sample_field(flow_3d[step_index], track_x, track_y)
            sampled_mask = self._sample_mask(valid_mask[step_index], track_x, track_y)

            sampled_flow_2d = np.where(sampled_mask[..., None], sampled_flow_2d, 0.0)
            sampled_flow_3d = np.where(sampled_mask[..., None], sampled_flow_3d, 0.0)

            accumulated_flow = accumulated_flow + sampled_flow_3d
            trajectory_valid = trajectory_valid & sampled_mask

            flow_targets[horizon_idx] = np.where(trajectory_valid[..., None], accumulated_flow, 0.0)
            mask_targets[horizon_idx] = trajectory_valid

            track_x = track_x + sampled_flow_2d[..., 0]
            track_y = track_y + sampled_flow_2d[..., 1]

        self._remember_flow_targets(cache_key, flow_targets, mask_targets)
        return flow_targets, mask_targets

    def _remember_flow_targets(
        self,
        cache_key: tuple[Path, int],
        flow_targets: np.ndarray,
        mask_targets: np.ndarray,
    ) -> None:
        self._target_cache[cache_key] = (flow_targets, mask_targets)
        if len(self._target_cache) > 8:
            oldest_key = next(iter(self._target_cache))
            self._target_cache.pop(oldest_key, None)

    def __call__(self, sample: dict) -> dict:
        if self.flow_root is None:
            return sample

        if "episode_index" not in sample or "frame_index" not in sample:
            return sample

        episode_index = self._coerce_scalar_int(sample["episode_index"])
        frame_index = self._coerce_scalar_int(sample["frame_index"])
        sidecar_path = self._sidecar_path(episode_index)
        episode_data = self._load_episode(sidecar_path)

        flow_2d = episode_data["flow_2d"]
        flow_3d = episode_data["flow_3d"]
        valid_mask = episode_data["valid_mask"]
        if frame_index < 0 or frame_index >= flow_3d.shape[0]:
            height, width = flow_3d.shape[1:3]
            sample["observation/flow_3d"] = np.zeros((self.future_horizon, height, width, 3), dtype=np.float32)
            sample["observation/flow_valid_mask"] = np.zeros((self.future_horizon, height, width), dtype=np.bool_)
            return sample

        flow_targets, mask_targets = self._compose_anchor_flow_targets(
            sidecar_path,
            flow_2d,
            flow_3d,
            valid_mask,
            frame_index,
        )

        sample["observation/flow_3d"] = flow_targets
        sample["observation/flow_valid_mask"] = mask_targets
        return sample
