from typing import Any

from PIL import Image


def resize_mask(mask: Image.Image, size: tuple[int, int]) -> Image.Image:
    if mask.size == size:
        return mask
    return mask.resize(size, Image.Resampling.NEAREST)


def normalize_inpaint_mask(
    mask: Image.Image,
    target_size: tuple[int, int],
    threshold: int = 128,
) -> tuple[Image.Image, dict[str, Any]]:
    original_mode = mask.mode
    original_size = mask.size
    channel_source = "luminance"

    if "A" in mask.getbands():
        alpha = mask.getchannel("A")
        alpha_min, alpha_max = alpha.getextrema()
        if alpha_min < 250 and alpha_max - alpha_min >= 8:
            working = alpha
            channel_source = "alpha"
        else:
            working = mask.convert("L")
    else:
        working = mask.convert("L")

    working = resize_mask(working, target_size)
    minimum, maximum = working.getextrema()
    applied_threshold = int(threshold)
    adaptive_threshold = False
    if maximum < applied_threshold and maximum - minimum >= 16:
        applied_threshold = max(1, int(round((minimum + maximum) / 2)))
        adaptive_threshold = True

    values = list(working.getdata())
    thresholded = any(value not in (0, 255) for value in values)
    normalized = working.point(lambda value: 255 if value >= applied_threshold else 0, mode="L")
    histogram = normalized.histogram()
    total_pixels = max(1, normalized.width * normalized.height)
    white_pixels = histogram[255]
    diagnostics = {
        "source_size": None,
        "mask_size_before": original_size,
        "mask_size_after": normalized.size,
        "mask_mode_before": original_mode,
        "mask_mode_after": normalized.mode,
        "mask_channel": channel_source,
        "mask_range_before_threshold": (minimum, maximum),
        "mask_threshold": applied_threshold,
        "mask_thresholded": thresholded,
        "mask_adaptive_threshold": adaptive_threshold,
        "mask_inverted": False,
        "mask_edit_coverage_percent": round(white_pixels * 100.0 / total_pixels, 2),
    }
    if white_pixels == 0:
        raise ValueError(
            "The normalized inpaint mask contains no white/edit pixels. "
            f"Input mode={original_mode}, channel={channel_source}, range={minimum}-{maximum}, "
            f"threshold={applied_threshold}. White pixels must mark the area to edit."
        )
    return normalized, diagnostics


def format_inpaint_diagnostics(diagnostics: dict[str, Any]) -> str:
    if not diagnostics:
        return ""
    return "\n".join(
        [
            "### Inpaint mask diagnostics",
            f"- Route: **`{diagnostics.get('route', 'inpaint')}`**",
            f"- Model: **{diagnostics.get('model', 'SDXL inpaint')}**",
            f"- Source image size: `{diagnostics.get('source_size')}`",
            f"- Mask size before resize: `{diagnostics.get('mask_size_before')}`",
            f"- Mask size after resize: `{diagnostics.get('mask_size_after')}`",
            f"- Mask mode: `{diagnostics.get('mask_mode_before')}` -> `{diagnostics.get('mask_mode_after')}`",
            f"- Mask channel used: **{diagnostics.get('mask_channel')}**",
            f"- White/edit coverage: **{diagnostics.get('mask_edit_coverage_percent')}%**",
            f"- Thresholded: **{'Yes' if diagnostics.get('mask_thresholded') else 'No'}** "
            f"(threshold {diagnostics.get('mask_threshold')})",
            f"- Adaptive threshold: **{'Yes' if diagnostics.get('mask_adaptive_threshold') else 'No'}**",
            f"- Inverted: **{'Yes' if diagnostics.get('mask_inverted') else 'No'}**",
        ]
    )
