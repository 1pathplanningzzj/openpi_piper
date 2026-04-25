from collections.abc import Sequence
import logging
import os
import pathlib
import time
from typing import Any, TypeAlias

import flax
import flax.traverse_util
import jax
import jax.numpy as jnp
import numpy as np
from openpi_client import base_policy as _base_policy
import torch
from typing_extensions import override

from openpi import transforms as _transforms
from openpi.models import model as _model
from openpi.shared import array_typing as at
from openpi.shared import nnx_utils

BasePolicy: TypeAlias = _base_policy.BasePolicy


def _env_flag(name: str) -> bool:
    value = os.environ.get(name, "")
    return value.lower() not in ("", "0", "false", "no")


def _summarize_prompt(prompt: Any, *, max_chars: int = 120) -> str:
    if prompt is None:
        return "<none>"
    if not isinstance(prompt, str):
        prompt = str(prompt)
    prompt = prompt.strip()
    if len(prompt) <= max_chars:
        return prompt
    return f"{prompt[: max_chars - 3]}..."


def _summarize_vector(value: Any, *, dims: int = 7) -> str:
    if value is None:
        return "<none>"
    array = np.asarray(value)
    if array.ndim == 0:
        return np.array2string(array, precision=4, suppress_small=False)
    if array.ndim > 1:
        array = array.reshape(-1, array.shape[-1])[0]
    return np.array2string(array[:dims], precision=4, suppress_small=False)


def _summarize_action_chunk(actions: Any, *, dims: int = 7) -> str:
    if actions is None:
        return "<none>"
    array = np.asarray(actions)
    if array.ndim == 0:
        return np.array2string(array, precision=4, suppress_small=False)
    if array.ndim == 1:
        first = array[:dims]
    else:
        first = array[0, :dims]
    return f"shape={array.shape} first={np.array2string(first, precision=4, suppress_small=False)}"


class Policy(BasePolicy):
    def __init__(
        self,
        model: _model.BaseModel,
        *,
        rng: at.KeyArrayLike | None = None,
        transforms: Sequence[_transforms.DataTransformFn] = (),
        output_transforms: Sequence[_transforms.DataTransformFn] = (),
        sample_kwargs: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
        pytorch_device: str = "cpu",
        is_pytorch: bool = False,
    ):
        """Initialize the Policy.

        Args:
            model: The model to use for action sampling.
            rng: Random number generator key for JAX models. Ignored for PyTorch models.
            transforms: Input data transformations to apply before inference.
            output_transforms: Output data transformations to apply after inference.
            sample_kwargs: Additional keyword arguments to pass to model.sample_actions.
            metadata: Additional metadata to store with the policy.
            pytorch_device: Device to use for PyTorch models (e.g., "cpu", "cuda:0").
                          Only relevant when is_pytorch=True.
            is_pytorch: Whether the model is a PyTorch model. If False, assumes JAX model.
        """
        self._model = model
        self._input_transforms = tuple(transforms)
        self._output_transforms = tuple(output_transforms)
        self._input_transform = _transforms.compose(transforms)
        self._output_transform = _transforms.compose(output_transforms)
        self._sample_kwargs = sample_kwargs or {}
        self._metadata = metadata or {}
        self._is_pytorch_model = is_pytorch
        self._pytorch_device = pytorch_device
        self._debug_policy_io = _env_flag("OPENPI_DEBUG_POLICY_IO")

        if self._is_pytorch_model:
            self._model = self._model.to(pytorch_device)
            self._model.eval()
            logging.info(
                "PyTorch policy device: %s (cuda_available=%s, current_device=%s)",
                pytorch_device,
                torch.cuda.is_available(),
                torch.cuda.current_device() if torch.cuda.is_available() else "cpu",
            )
            self._sample_actions = model.sample_actions
        else:
            # JAX model setup
            self._sample_actions = nnx_utils.module_jit(model.sample_actions)
            self._rng = rng or jax.random.key(0)

    def _default_prompt(self) -> str | None:
        for transform in self._input_transforms:
            if isinstance(transform, _transforms.InjectDefaultPrompt):
                return transform.prompt
        return None

    def _effective_prompt(self, obs: dict) -> str | None:
        prompt = obs.get("prompt")
        if prompt is None:
            prompt = self._default_prompt()
        if prompt is not None and not isinstance(prompt, str):
            prompt = str(prompt)
        return prompt

    def _raw_state_from_obs(self, obs: dict) -> Any:
        if "state" in obs:
            return obs["state"]
        return obs.get("observation/state")

    def _log_policy_io(self, label: str, payload: dict, *, prompt: str | None = None, raw_state: Any = None) -> None:
        if not self._debug_policy_io:
            return
        state = payload.get("state")
        actions = payload.get("actions")
        logging.info(
            "POLICY DEBUG | %s | prompt=%s | raw_state[:7]=%s | state[:7]=%s | actions=%s",
            label,
            _summarize_prompt(prompt),
            _summarize_vector(raw_state),
            _summarize_vector(state),
            _summarize_action_chunk(actions),
        )

    @override
    def infer(self, obs: dict, *, noise: np.ndarray | None = None) -> dict:  # type: ignore[misc]
        # Make a copy since transformations may modify the inputs in place.
        effective_prompt = self._effective_prompt(obs)
        raw_state = self._raw_state_from_obs(obs)
        if self._debug_policy_io:
            logging.info(
                "POLICY DEBUG | input | prompt=%s | raw_state[:7]=%s",
                _summarize_prompt(effective_prompt),
                _summarize_vector(raw_state),
            )
        inputs = jax.tree.map(lambda x: x, obs)
        inputs = self._input_transform(inputs)
        if not self._is_pytorch_model:
            # Make a batch and convert to jax.Array.
            inputs = jax.tree.map(lambda x: jnp.asarray(x)[np.newaxis, ...], inputs)
            self._rng, sample_rng_or_pytorch_device = jax.random.split(self._rng)
        else:
            # Convert inputs to PyTorch tensors and move to correct device
            inputs = jax.tree.map(lambda x: torch.from_numpy(np.array(x)).to(self._pytorch_device)[None, ...], inputs)
            sample_rng_or_pytorch_device = self._pytorch_device
            logging.info(
                "PyTorch infer input ready on %s (state_shape=%s, image_keys=%s)",
                self._pytorch_device,
                tuple(inputs["state"].shape),
                tuple(inputs.get("image", {}).keys()),
            )

        # Prepare kwargs for sample_actions
        sample_kwargs = dict(self._sample_kwargs)
        if noise is not None:
            noise = torch.from_numpy(noise).to(self._pytorch_device) if self._is_pytorch_model else jnp.asarray(noise)

            if noise.ndim == 2:  # If noise is (action_horizon, action_dim), add batch dimension
                noise = noise[None, ...]  # Make it (1, action_horizon, action_dim)
            sample_kwargs["noise"] = noise

        observation = _model.Observation.from_dict(inputs)
        start_time = time.monotonic()
        outputs = {
            "state": inputs["state"],
            "actions": self._sample_actions(sample_rng_or_pytorch_device, observation, **sample_kwargs),
        }
        model_time = time.monotonic() - start_time
        if self._is_pytorch_model:
            outputs = jax.tree.map(lambda x: np.asarray(x[0, ...].detach().cpu()), outputs)
        else:
            outputs = jax.tree.map(lambda x: np.asarray(x[0, ...]), outputs)

        if self._debug_policy_io:
            self._log_policy_io("raw_model_output", outputs, prompt=effective_prompt, raw_state=raw_state)
            for transform in self._output_transforms:
                outputs = transform(outputs)
                name = transform.__class__.__name__
                if name in {"Unnormalize", "AbsoluteActions", "LiberoOutputs", "AlohaOutputs", "DroidOutputs"}:
                    self._log_policy_io(name, outputs, prompt=effective_prompt, raw_state=raw_state)
        else:
            outputs = self._output_transform(outputs)
        outputs["policy_timing"] = {
            "infer_ms": model_time * 1000,
        }
        return outputs

    @property
    def metadata(self) -> dict[str, Any]:
        return self._metadata


class PolicyRecorder(_base_policy.BasePolicy):
    """Records the policy's behavior to disk."""

    def __init__(self, policy: _base_policy.BasePolicy, record_dir: str):
        self._policy = policy

        logging.info(f"Dumping policy records to: {record_dir}")
        self._record_dir = pathlib.Path(record_dir)
        self._record_dir.mkdir(parents=True, exist_ok=True)
        self._record_step = 0

    @override
    def infer(self, obs: dict) -> dict:  # type: ignore[misc]
        results = self._policy.infer(obs)

        data = {"inputs": obs, "outputs": results}
        data = flax.traverse_util.flatten_dict(data, sep="/")

        output_path = self._record_dir / f"step_{self._record_step}"
        self._record_step += 1

        np.save(output_path, np.asarray(data))
        return results
