import dataclasses

import einops
import numpy as np

from openpi import transforms
from openpi.models import model as _model


def make_libero_example() -> dict:
    """Creates a random input example for the Libero policy."""
    return {
        "observation/state": np.random.rand(8),
        "observation/image": np.random.randint(256, size=(224, 224, 3), dtype=np.uint8),
        "observation/wrist_image": np.random.randint(256, size=(224, 224, 3), dtype=np.uint8),
        "prompt": "do something",
    }


def _parse_image(image) -> np.ndarray:
    if isinstance(image, dict):
        if "bytes" in image:
            from PIL import Image
            import io

            image = Image.open(io.BytesIO(image["bytes"]))
            image = np.array(image)
        else:
            raise ValueError(f"Unexpected dict format for image: {image.keys()}")
    elif isinstance(image, (list, tuple)) and len(image) > 0 and isinstance(image[0], dict):
        from PIL import Image
        import io

        frames = []
        for img_dict in image:
            if "bytes" not in img_dict:
                raise ValueError(f"Unexpected dict format for image: {img_dict.keys()}")
            img = Image.open(io.BytesIO(img_dict["bytes"]))
            frames.append(np.array(img))
        image = np.stack(frames, axis=0)
        return image
    else:
        image = np.asarray(image)

    if np.issubdtype(image.dtype, np.floating):
        image = (255 * image).astype(np.uint8)

    if image.ndim == 3 and image.shape[0] == 3:
        image = einops.rearrange(image, "c h w -> h w c")
    elif image.ndim == 4 and image.shape[1] == 3:
        image = einops.rearrange(image, "t c h w -> t h w c")

    return image


def _default_image_mask(model_type: _model.ModelType) -> dict[str, np.bool_]:
    return {
        "base_0_rgb": np.True_,
        "left_wrist_0_rgb": np.True_,
        "right_wrist_0_rgb": np.True_ if model_type == _model.ModelType.PI0_FAST else np.False_,
    }


def _expand_to_temporal(image: np.ndarray, temporal_len: int | None) -> np.ndarray:
    if temporal_len is None or image.ndim == 4:
        return image
    return np.stack([image] * temporal_len, axis=0)


def _resolve_inputs(data: dict, model_type: _model.ModelType) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, np.bool_], np.ndarray]:
    default_mask = _default_image_mask(model_type)

    if "observation/image" in data:
        state = data["observation/state"]
        base_image = _parse_image(data["observation/image"])
        wrist_image = _parse_image(data["observation/wrist_image"])
        right_wrist_image = np.zeros_like(base_image)
        image_mask = default_mask
    elif "image" in data:
        state = data["state"]
        image_dict = data["image"]
        base_image = _parse_image(image_dict["base_0_rgb"])
        wrist_image = _parse_image(image_dict["left_wrist_0_rgb"])
        right_wrist_value = image_dict.get("right_wrist_0_rgb")
        right_wrist_image = _parse_image(right_wrist_value) if right_wrist_value is not None else np.zeros_like(base_image)
        image_mask_data = data.get("image_mask", {})
        image_mask = {
            "base_0_rgb": np.bool_(image_mask_data.get("base_0_rgb", default_mask["base_0_rgb"])),
            "left_wrist_0_rgb": np.bool_(image_mask_data.get("left_wrist_0_rgb", default_mask["left_wrist_0_rgb"])),
            "right_wrist_0_rgb": np.bool_(image_mask_data.get("right_wrist_0_rgb", default_mask["right_wrist_0_rgb"])),
        }
    else:
        raise KeyError("Expected either observation/image or image in policy inputs")

    temporal_len = next((img.shape[0] for img in (base_image, wrist_image, right_wrist_image) if img.ndim == 4), None)
    base_image = _expand_to_temporal(base_image, temporal_len)
    wrist_image = _expand_to_temporal(wrist_image, temporal_len)
    right_wrist_image = _expand_to_temporal(right_wrist_image, temporal_len)

    return state, base_image, wrist_image, right_wrist_image, image_mask


@dataclasses.dataclass(frozen=True)
class LiberoInputs(transforms.DataTransformFn):
    """
    This class is used to convert inputs to the model to the expected format. It is used for both training and inference.

    For your own dataset, you can copy this class and modify the keys based on the comments below to pipe
    the correct elements of your dataset into the model.
    """

    model_type: _model.ModelType

    def __call__(self, data: dict) -> dict:
        state, base_image, wrist_image, right_wrist_image, image_mask = _resolve_inputs(data, self.model_type)

        inputs = {
            "state": state,
            "image": {
                "base_0_rgb": base_image,
                "left_wrist_0_rgb": wrist_image,
                "right_wrist_0_rgb": right_wrist_image,
            },
            "image_mask": image_mask,
        }

        if "actions" in data:
            inputs["actions"] = data["actions"]

        if "prompt" in data:
            inputs["prompt"] = data["prompt"]

        if "observation/depth" in data:
            inputs["depth"] = data["observation/depth"]
        if "observation/flow_3d" in data:
            inputs["flow_3d"] = data["observation/flow_3d"]
        if "observation/flow_valid_mask" in data:
            inputs["flow_valid_mask"] = data["observation/flow_valid_mask"]

        return inputs


@dataclasses.dataclass(frozen=True)
class LiberoOutputs(transforms.DataTransformFn):
    """
    This class is used to convert outputs from the model back the the dataset specific format. It is
    used for inference only.

    For your own dataset, you can copy this class and modify the action dimension based on the comments below.
    """

    action_dim: int = 7

    def __call__(self, data: dict) -> dict:
        return {"actions": np.asarray(data["actions"][:, : self.action_dim])}
