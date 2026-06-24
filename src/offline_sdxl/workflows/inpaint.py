from typing import Any

import torch
from PIL import Image


def call_inpaint_pipeline(
    pipe: Any,
    *,
    image: Image.Image,
    mask_image: Image.Image,
    prompt: str,
    negative_prompt: str | None,
    strength: float,
    guidance_scale: float,
    steps: int,
    generator: torch.Generator | None,
    ip_adapter_image: Image.Image | None = None,
) -> Image.Image:
    if image.mode != "RGB":
        raise ValueError(f"Inpaint source must be RGB, got {image.mode}.")
    if mask_image.mode != "L":
        raise ValueError(f"Inpaint mask must be L mode, got {mask_image.mode}.")
    if image.size != mask_image.size:
        raise ValueError(f"Inpaint source/mask size mismatch: {image.size} vs {mask_image.size}.")
    call_kwargs = {
        "prompt": prompt,
        "negative_prompt": negative_prompt or None,
        "image": image,
        "mask_image": mask_image,
        "width": image.width,
        "height": image.height,
        "strength": float(strength),
        "guidance_scale": float(guidance_scale),
        "num_inference_steps": int(steps),
        "generator": generator,
    }
    if ip_adapter_image is not None:
        call_kwargs["ip_adapter_image"] = ip_adapter_image.convert("RGB")
    with torch.inference_mode():
        return pipe(
            **call_kwargs,
        ).images[0]
