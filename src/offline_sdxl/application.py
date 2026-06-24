from __future__ import annotations

import argparse
import base64
import gc
import io
import json
import os
import re
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any

from .config import (
    DEFAULT_ANNOTATORS_DIR,
    DEFAULT_CONTROLNET_OPENPOSE_MODEL,
    DEFAULT_IMG2IMG_MODEL,
    DEFAULT_INPAINT_MODEL,
    DEFAULT_IP_ADAPTER_IMAGE_ENCODER,
    DEFAULT_IP_ADAPTER_MODEL,
    DEFAULT_IP_ADAPTER_SUBFOLDER,
    DEFAULT_IP_ADAPTER_WEIGHT,
    DEFAULT_LORA_DIRS,
    DEFAULT_MODELS_DIR,
    DEFAULT_NEGATIVE_PROMPT,
    DEFAULT_OUTPUT_DIR,
    DEFAULT_TEXT2IMG_MODEL,
    LORA_ADAPTER_NAME,
    OLLAMA_BASE_URL,
    OLLAMA_TEXT_MODEL,
    OLLAMA_VISION_MODEL,
    PROJECT_ROOT,
    SMART_CONTROL_SCALE,
    SMART_CPU_OFFLOAD,
    SMART_GUIDANCE,
    SMART_IMAGE_MAX_SIDE,
    SMART_IMG2IMG_STRENGTH,
    SMART_INPAINT_GUIDANCE,
    SMART_INPAINT_STRENGTH,
    SMART_IP_SCALE,
    SMART_MAX_IMAGES,
    SMART_STEPS,
    SMART_TEXT2IMG_SIZE,
)
from .offline_env import configure_offline_environment
from .models.validation import component_availability
from .utils.masks import format_inpaint_diagnostics, normalize_inpaint_mask, resize_mask
from .workflows.inpaint import call_inpaint_pipeline


class SmartRoute(str, Enum):
    TEXT_TO_IMAGE = "text_to_image"
    IMAGE_TO_IMAGE = "image_to_image"
    INPAINT = "inpaint"
    OPENPOSE = "openpose"
    IP_ADAPTER = "ip_adapter"
    OPENPOSE_IP_ADAPTER = "openpose_ip_adapter"
    INPAINT_IP_ADAPTER = "inpaint_ip_adapter"
    STUDIO_COMBO = "studio_combo"
    FALLBACK_TEXT_TO_IMAGE = "fallback_text_to_image"
    FALLBACK_IMAGE_TO_IMAGE = "fallback_image_to_image"


@dataclass
class SmartImageInput:
    path: Path
    image: Image.Image | None = None
    role: str = "unknown"
    role_source: str = "heuristic"
    confidence: float = 0.0
    summary: str = ""
    visual_prompt_details: str = ""
    metrics: dict[str, Any] = field(default_factory=dict)


@dataclass
class SmartPlan:
    route: SmartRoute
    positive_prompt: str
    negative_prompt: str
    source: SmartImageInput | None = None
    reference: SmartImageInput | None = None
    mask: SmartImageInput | None = None
    control: SmartImageInput | None = None
    image_inputs: list[SmartImageInput] = field(default_factory=list)
    models_used: list[str] = field(default_factory=list)
    controls_used: list[str] = field(default_factory=list)
    explanation: list[str] = field(default_factory=list)
    ollama_used: list[str] = field(default_factory=list)
    fallback_used: bool = False
    inpaint_diagnostics: dict[str, Any] = field(default_factory=dict)


configure_offline_environment()

import torch
from diffusers import (
    ControlNetModel,
    StableDiffusionXLControlNetImg2ImgPipeline,
    StableDiffusionXLImg2ImgPipeline,
    StableDiffusionXLInpaintPipeline,
    StableDiffusionXLPipeline,
)
from PIL import Image, ImageChops


PIPELINE_TYPES = {
    "text2img": StableDiffusionXLPipeline,
    "img2img": StableDiffusionXLImg2ImgPipeline,
    "inpaint": StableDiffusionXLInpaintPipeline,
}


def normalize_uploaded_items(uploaded_files: Any) -> list[tuple[Path | None, Image.Image | None, str]]:
    if not uploaded_files:
        return []
    values = uploaded_files if isinstance(uploaded_files, (list, tuple)) else [uploaded_files]
    items: list[tuple[Path | None, Image.Image | None, str]] = []
    for index, value in enumerate(values[:SMART_MAX_IMAGES]):
        if isinstance(value, Image.Image):
            original_name = Path(str(getattr(value, "filename", "") or f"uploaded_image_{index + 1}.png")).name
            items.append((None, value.copy(), original_name))
            continue

        inline_image: Image.Image | None = None
        path_value: Any = None
        original_name_value: Any = None
        if isinstance(value, dict):
            for key in ("image", "background", "composite", "data"):
                if isinstance(value.get(key), Image.Image):
                    inline_image = value[key].copy()
                    break
            path_value = value.get("path") or value.get("name") or value.get("file")
            original_name_value = value.get("orig_name") or value.get("original_name") or value.get("filename")
        else:
            path_value = getattr(value, "path", None) or getattr(value, "name", None) or value
            original_name_value = getattr(value, "orig_name", None) or getattr(value, "original_name", None)

        path: Path | None = None
        if isinstance(path_value, (str, os.PathLike)) and str(path_value).strip():
            path = Path(path_value)
        original_name = Path(str(original_name_value or (path.name if path else f"uploaded_image_{index + 1}.png"))).name
        if path is not None or inline_image is not None:
            items.append((path, inline_image, original_name))
    return items


def normalize_uploaded_paths(uploaded_files: Any) -> list[Path]:
    return [path for path, _, _ in normalize_uploaded_items(uploaded_files) if path is not None]


def image_metrics(image: Image.Image) -> dict[str, Any]:
    rgb = image.convert("RGB")
    thumb = rgb.copy()
    thumb.thumbnail((128, 128), Image.Resampling.LANCZOS)
    pixels = list(thumb.getdata())
    total = max(1, len(pixels))
    dark = sum(max(pixel) <= 28 for pixel in pixels) / total
    light = sum(min(pixel) >= 227 for pixel in pixels) / total
    grayscale = sum(max(pixel) - min(pixel) <= 10 for pixel in pixels) / total
    colorful = sum(max(pixel) - min(pixel) >= 55 and max(pixel) >= 90 for pixel in pixels) / total
    unique_colors = len(set(pixels))
    alpha_ratio = 0.0
    if "A" in image.getbands():
        alpha = image.getchannel("A")
        alpha_thumb = alpha.resize(thumb.size, Image.Resampling.NEAREST)
        alpha_values = list(alpha_thumb.getdata())
        alpha_ratio = sum(value < 250 for value in alpha_values) / max(1, len(alpha_values))
    return {
        "width": image.width,
        "height": image.height,
        "dark_ratio": round(dark, 4),
        "light_ratio": round(light, 4),
        "grayscale_ratio": round(grayscale, 4),
        "colorful_ratio": round(colorful, 4),
        "unique_colors": unique_colors,
        "transparent_ratio": round(alpha_ratio, 4),
    }


def heuristic_image_role(path: Path, image: Image.Image, prompt: str) -> tuple[str, float, str]:
    name = path.name.lower()
    prompt_text = prompt.lower()
    metrics = image_metrics(image)
    if any(word in name for word in ("mask", "matte", "alpha")):
        return "mask", 0.99, "filename"
    if any(word in name for word in ("pose", "openpose", "control", "skeleton")):
        return "pose_control", 0.99, "filename"
    if any(word in name for word in ("reference", "ref_", "style", "inspiration")):
        return "reference", 0.95, "filename"
    if any(word in name for word in ("source", "input", "original", "base")):
        return "source", 0.95, "filename"

    binary_dominance = metrics["dark_ratio"] + metrics["light_ratio"]
    looks_like_mask = (
        metrics["grayscale_ratio"] >= 0.96
        and binary_dominance >= 0.86
        and metrics["dark_ratio"] >= 0.03
        and metrics["light_ratio"] >= 0.03
        and metrics["unique_colors"] <= 48
    )
    if looks_like_mask:
        return "mask", 0.9, "pixel heuristics"
    if (
        metrics["transparent_ratio"] >= 0.05
        and metrics["grayscale_ratio"] >= 0.9
        and metrics["unique_colors"] <= 128
    ):
        return "mask", 0.72, "alpha/transparency heuristics"

    looks_like_pose = (
        metrics["dark_ratio"] >= 0.48
        and 0.004 <= metrics["colorful_ratio"] <= 0.35
        and metrics["unique_colors"] <= 500
    )
    if looks_like_pose:
        return "pose_control", 0.72, "pixel heuristics"

    reference_only = any(word in prompt_text for word in ("use this as reference", "use this as a reference", "style reference", "inspiration"))
    edit_words = ("edit", "change", "transform", "convert", "restyle", "improve", "enhance", "keep this", "make this")
    if reference_only and not any(word in prompt_text for word in edit_words):
        return "reference", 0.7, "prompt hint"
    return "unknown", 0.25, "natural image"


def load_smart_images(uploaded_files: Any, prompt: str) -> list[SmartImageInput]:
    images: list[SmartImageInput] = []
    for path, inline_image, original_name in normalize_uploaded_items(uploaded_files):
        if inline_image is not None:
            image = inline_image
        elif path is not None:
            try:
                with Image.open(path) as opened:
                    image = opened.copy()
            except (OSError, ValueError) as exc:
                raise ValueError(f"Could not open uploaded image `{original_name}`: {exc}") from exc
        else:
            continue
        display_path = Path(original_name)
        role, confidence, source = heuristic_image_role(display_path, image, prompt)
        images.append(
            SmartImageInput(
                path=display_path,
                image=image,
                role=role,
                role_source=source,
                confidence=confidence,
                metrics=image_metrics(image),
            )
        )
    return images


def ollama_json_request(payload: dict[str, Any], timeout: float) -> dict[str, Any] | None:
    request = urllib.request.Request(
        f"{OLLAMA_BASE_URL}/api/chat",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            data = json.loads(response.read().decode("utf-8"))
    except (OSError, TimeoutError, urllib.error.URLError, json.JSONDecodeError):
        return None
    content = data.get("message", {}).get("content")
    if not isinstance(content, str):
        return None
    try:
        parsed = json.loads(content.strip())
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


def get_ollama_status(timeout: float = 1.5) -> dict[str, Any]:
    result: dict[str, Any] = {
        "running": False,
        "models": [],
        "text_model": False,
        "vision_model": False,
        "error": "Ollama is not responding.",
    }
    try:
        with urllib.request.urlopen(f"{OLLAMA_BASE_URL}/api/tags", timeout=timeout) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except (OSError, TimeoutError, urllib.error.URLError, json.JSONDecodeError) as exc:
        result["error"] = str(exc)
        return result
    names = [str(item.get("name", "")) for item in payload.get("models", []) if isinstance(item, dict)]
    result.update(
        {
            "running": True,
            "models": names,
            "text_model": any(name == OLLAMA_TEXT_MODEL or name.startswith(f"{OLLAMA_TEXT_MODEL}-") for name in names),
            "vision_model": any(name == OLLAMA_VISION_MODEL or name.startswith(f"{OLLAMA_VISION_MODEL}-") for name in names),
            "error": "",
        }
    )
    return result


def image_to_ollama_base64(image: Image.Image) -> str:
    prepared = image.convert("RGB")
    prepared.thumbnail((640, 640), Image.Resampling.LANCZOS)
    buffer = io.BytesIO()
    prepared.save(buffer, format="JPEG", quality=86, optimize=True)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def analyze_images_with_ollama(images: list[SmartImageInput], ollama_status: dict[str, Any]) -> bool:
    if not images or not ollama_status.get("vision_model"):
        return False
    labels = "\n".join(f"Image {index + 1}: {item.path.name}" for index, item in enumerate(images))
    prompt = (
        "Analyze the attached images in order for a local SDXL editor. Return strict JSON only with an `images` array. "
        "Each array item must contain: index (1-based integer), image_summary (short string), likely_role "
        "(source|reference|mask|pose_control|unknown), visual_prompt_details (short string), objects (array), "
        "style (string), composition (string), pose_or_layout (string), confidence (number 0 to 1). "
        "Do not include markdown or extra keys outside the JSON object.\n" + labels
    )
    payload = {
        "model": OLLAMA_VISION_MODEL,
        "messages": [
            {
                "role": "user",
                "content": prompt,
                "images": [image_to_ollama_base64(item.image) for item in images if item.image is not None],
            }
        ],
        "format": "json",
        "stream": False,
        "keep_alive": "0s",
        "options": {"temperature": 0},
    }
    result = ollama_json_request(payload, timeout=45.0)
    entries = result.get("images") if result else None
    if not isinstance(entries, list):
        return False
    valid_roles = {"source", "reference", "mask", "pose_control", "unknown"}
    updated = False
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        try:
            index = int(entry.get("index", 0)) - 1
            confidence = max(0.0, min(1.0, float(entry.get("confidence", 0.0))))
        except (TypeError, ValueError):
            continue
        if not 0 <= index < len(images):
            continue
        item = images[index]
        summary = entry.get("image_summary")
        details = entry.get("visual_prompt_details")
        if isinstance(summary, str):
            item.summary = summary.strip()[:500]
        if isinstance(details, str):
            item.visual_prompt_details = details.strip()[:500]
        suggested_role = str(entry.get("likely_role", "unknown")).strip().lower()
        if item.role == "unknown" and suggested_role in valid_roles and confidence >= 0.65:
            item.role = suggested_role
            item.role_source = "qwen3-vl"
            item.confidence = confidence
        updated = True
    return updated


def assign_natural_image_roles(images: list[SmartImageInput], prompt: str) -> None:
    prompt_text = prompt.lower()
    unknown = [item for item in images if item.role == "unknown"]
    sources = [item for item in images if item.role == "source"]
    references = [item for item in images if item.role == "reference"]
    edit_implied = any(
        word in prompt_text
        for word in ("edit", "change", "transform", "convert", "restyle", "improve", "enhance", "keep", "preserve")
    )

    if not sources and references and edit_implied:
        references[0].role = "source"
        references[0].role_source = "prompt override"
        references[0].confidence = 0.75
        sources.append(references.pop(0))

    if not sources and unknown:
        reference_only = any(
            phrase in prompt_text
            for phrase in ("use this as reference", "use this as a reference", "style reference", "inspiration image")
        )
        if len(unknown) == 1 and reference_only and not edit_implied:
            unknown[0].role = "reference"
            unknown[0].role_source = "prompt/order"
            unknown[0].confidence = 0.72
            references.append(unknown.pop(0))
        else:
            unknown[0].role = "source"
            unknown[0].role_source = "upload order"
            unknown[0].confidence = 0.7
            sources.append(unknown.pop(0))

    if not references and unknown:
        unknown[0].role = "reference"
        unknown[0].role_source = "upload order"
        unknown[0].confidence = 0.65
        references.append(unknown.pop(0))

    for item in unknown:
        item.role = "unknown"
        item.role_source = "extra upload"
        item.confidence = min(item.confidence, 0.4)


def prompt_requests_pose(prompt: str) -> bool:
    text = prompt.lower()
    return any(
        phrase in text
        for phrase in (
            "preserve pose",
            "keep the pose",
            "keep pose",
            "same pose",
            "body position",
            "same posture",
            "preserve posture",
            "preserve body",
            "keep posture",
            "follow this pose",
        )
    )


def prompt_requests_edit(prompt: str) -> bool:
    text = prompt.lower()
    return any(
        word in text
        for word in (
            "edit",
            "change",
            "transform",
            "convert",
            "restyle",
            "improve",
            "enhance",
            "replace",
            "remove",
            "make this",
            "keep this",
        )
    )


def deterministic_route(
    prompt: str,
    source: SmartImageInput | None,
    reference: SmartImageInput | None,
    mask: SmartImageInput | None,
    control: SmartImageInput | None,
    text_analysis: dict[str, Any] | None = None,
) -> SmartRoute:
    if source is None:
        return SmartRoute.FALLBACK_TEXT_TO_IMAGE if reference is not None else SmartRoute.TEXT_TO_IMAGE

    intent = str((text_analysis or {}).get("intent", "")).lower()
    confidence = float((text_analysis or {}).get("confidence", 0.0) or 0.0)
    pose_requested = control is not None or prompt_requests_pose(prompt)
    if confidence >= 0.65 and intent in {"preserve_pose", "combined"}:
        pose_requested = True

    if mask is not None:
        if pose_requested:
            return SmartRoute.STUDIO_COMBO
        if reference is not None:
            return SmartRoute.INPAINT_IP_ADAPTER
        return SmartRoute.INPAINT
    if pose_requested and reference is not None:
        return SmartRoute.OPENPOSE_IP_ADAPTER
    if pose_requested:
        return SmartRoute.OPENPOSE
    if reference is not None:
        return SmartRoute.IP_ADAPTER
    return SmartRoute.IMAGE_TO_IMAGE


def analyze_text_with_ollama(
    user_prompt: str,
    route: SmartRoute,
    images: list[SmartImageInput],
    ollama_status: dict[str, Any],
) -> dict[str, Any] | None:
    if not ollama_status.get("text_model"):
        return None
    role_context = [
        {
            "index": index + 1,
            "role": item.role,
            "summary": item.summary,
            "visual_prompt_details": item.visual_prompt_details,
        }
        for index, item in enumerate(images)
    ]
    system_prompt = (
        "You are a local prompt planner for SDXL. Return strict JSON only. Never include commands, paths, markdown, "
        "or commentary outside JSON. Convert conversational wording into concise visual SDXL language. Do not invent "
        "people, objects, identity details, or image contents not supplied by the user or image summaries."
    )
    request_prompt = {
        "user_prompt": user_prompt,
        "deterministic_route": route.value,
        "image_context": role_context,
        "required_schema": {
            "intent": "generate|edit|inpaint|preserve_pose|use_reference|combined",
            "route_hint": "one supported route name",
            "enhanced_prompt": "visual SDXL prompt",
            "negative_prompt": "short comma-separated negatives",
            "explanation": "one short sentence",
            "confidence": 0.0,
        },
    }
    payload = {
        "model": OLLAMA_TEXT_MODEL,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": json.dumps(request_prompt)},
        ],
        "format": "json",
        "stream": False,
        "keep_alive": "0s",
        "options": {"temperature": 0.1},
    }
    result = ollama_json_request(payload, timeout=30.0)
    if not result:
        return None
    try:
        confidence = max(0.0, min(1.0, float(result.get("confidence", 0.0))))
    except (TypeError, ValueError):
        confidence = 0.0
    result["confidence"] = confidence
    for key in ("intent", "route_hint", "enhanced_prompt", "negative_prompt", "explanation"):
        if not isinstance(result.get(key), str):
            result[key] = ""
        else:
            result[key] = result[key].strip()
    return result


def fallback_enhanced_prompt(
    user_prompt: str,
    route: SmartRoute,
    source: SmartImageInput | None,
    reference: SmartImageInput | None,
) -> str:
    prompt = re.sub(r"\s+", " ", user_prompt.strip())
    if not prompt:
        prompt = "enhance the supplied image with coherent detail" if source is not None else "high quality detailed image"
    additions: list[str] = []
    if route in {SmartRoute.OPENPOSE, SmartRoute.OPENPOSE_IP_ADAPTER, SmartRoute.STUDIO_COMBO}:
        additions.append("preserve the original pose and body structure")
    if route in {SmartRoute.IP_ADAPTER, SmartRoute.OPENPOSE_IP_ADAPTER, SmartRoute.INPAINT_IP_ADAPTER, SmartRoute.STUDIO_COMBO}:
        additions.append("use the reference image for visual guidance")
    if route in {SmartRoute.INPAINT, SmartRoute.INPAINT_IP_ADAPTER, SmartRoute.STUDIO_COMBO}:
        additions.append("coherent localized edit with natural transitions")
    if reference is not None and reference.visual_prompt_details:
        additions.append(f"reference details: {reference.visual_prompt_details}")
    additions.extend(("balanced composition", "clean details", "sharp focus", "high quality"))
    return ", ".join(dict.fromkeys([prompt, *additions]))


def degrade_route(
    desired: SmartRoute,
    source: SmartImageInput | None,
    reference: SmartImageInput | None,
    mask: SmartImageInput | None,
    control: SmartImageInput | None,
    availability: dict[str, bool],
) -> tuple[SmartRoute, list[str], bool]:
    notes: list[str] = []
    fallback = desired in {SmartRoute.FALLBACK_TEXT_TO_IMAGE, SmartRoute.FALLBACK_IMAGE_TO_IMAGE}
    control_ready = availability["controlnet"] and (control is not None or availability["annotators"])
    ip_ready = availability["ip_adapter"]
    inpaint_ready = availability["inpaint"]

    route = desired
    if desired == SmartRoute.OPENPOSE and not control_ready:
        route = SmartRoute.FALLBACK_IMAGE_TO_IMAGE
        notes.append("OpenPose components are unavailable, so pose control was removed.")
    elif desired == SmartRoute.IP_ADAPTER and not ip_ready:
        route = SmartRoute.FALLBACK_IMAGE_TO_IMAGE
        notes.append("IP-Adapter components are unavailable, so reference conditioning was removed.")
    elif desired == SmartRoute.OPENPOSE_IP_ADAPTER:
        if control_ready and not ip_ready:
            route = SmartRoute.OPENPOSE
            notes.append("IP-Adapter is unavailable; continuing with OpenPose only.")
        elif ip_ready and not control_ready:
            route = SmartRoute.IP_ADAPTER
            notes.append("OpenPose is unavailable; continuing with reference conditioning only.")
        elif not control_ready and not ip_ready:
            route = SmartRoute.FALLBACK_IMAGE_TO_IMAGE
            notes.append("OpenPose and IP-Adapter are unavailable; using image-to-image.")
    elif desired == SmartRoute.INPAINT and not inpaint_ready:
        route = SmartRoute.FALLBACK_IMAGE_TO_IMAGE
        notes.append("The inpaint model is unavailable; using whole-image editing instead.")
    elif desired == SmartRoute.INPAINT_IP_ADAPTER:
        if inpaint_ready and not ip_ready:
            route = SmartRoute.INPAINT
            notes.append("IP-Adapter is unavailable; continuing with masked inpainting only.")
        elif ip_ready and not inpaint_ready:
            route = SmartRoute.IP_ADAPTER
            notes.append("The inpaint model is unavailable; the mask cannot be enforced, so reference image-to-image is used.")
        elif not inpaint_ready and not ip_ready:
            route = SmartRoute.FALLBACK_IMAGE_TO_IMAGE
            notes.append("Inpaint and IP-Adapter components are unavailable; using image-to-image.")
    elif desired == SmartRoute.STUDIO_COMBO:
        needs_control = control is not None or True
        needs_reference = reference is not None
        needs_inpaint = mask is not None
        missing_control = needs_control and not control_ready
        missing_reference = needs_reference and not ip_ready
        missing_inpaint = needs_inpaint and not inpaint_ready
        if missing_control or missing_reference or missing_inpaint:
            missing = [
                name
                for name, absent in (("OpenPose", missing_control), ("IP-Adapter", missing_reference), ("inpaint", missing_inpaint))
                if absent
            ]
            notes.append(f"Studio combination is missing {', '.join(missing)}; using the strongest available route.")
            if needs_inpaint and inpaint_ready and needs_reference and ip_ready:
                route = SmartRoute.INPAINT_IP_ADAPTER
            elif needs_inpaint and inpaint_ready:
                route = SmartRoute.INPAINT
            elif control_ready and needs_reference and ip_ready:
                route = SmartRoute.OPENPOSE_IP_ADAPTER
            elif control_ready:
                route = SmartRoute.OPENPOSE
            elif needs_reference and ip_ready:
                route = SmartRoute.IP_ADAPTER
            else:
                route = SmartRoute.FALLBACK_IMAGE_TO_IMAGE

    if route != desired:
        fallback = True
    if source is None and route not in {SmartRoute.TEXT_TO_IMAGE, SmartRoute.FALLBACK_TEXT_TO_IMAGE}:
        route = SmartRoute.FALLBACK_TEXT_TO_IMAGE
        notes.append("No source image is available for the selected image-edit workflow.")
        fallback = True
    return route, notes, fallback


def route_models_and_controls(route: SmartRoute) -> tuple[list[str], list[str]]:
    mapping = {
        SmartRoute.TEXT_TO_IMAGE: (["SDXL base"], ["text prompt"]),
        SmartRoute.FALLBACK_TEXT_TO_IMAGE: (["SDXL base"], ["text prompt", "vision description when available"]),
        SmartRoute.IMAGE_TO_IMAGE: (["SDXL base"], ["source image"]),
        SmartRoute.FALLBACK_IMAGE_TO_IMAGE: (["SDXL base"], ["source image", "reduced fallback controls"]),
        SmartRoute.INPAINT: (["SDXL inpaint"], ["source image", "mask"]),
        SmartRoute.OPENPOSE: (["SDXL base", "OpenPose ControlNet"], ["source image", "pose control"]),
        SmartRoute.IP_ADAPTER: (["SDXL base", "IP-Adapter", "CLIP vision encoder"], ["source image", "reference image"]),
        SmartRoute.OPENPOSE_IP_ADAPTER: (
            ["SDXL base", "OpenPose ControlNet", "IP-Adapter", "CLIP vision encoder"],
            ["source image", "pose control", "reference image"],
        ),
        SmartRoute.INPAINT_IP_ADAPTER: (
            ["SDXL inpaint", "IP-Adapter", "CLIP vision encoder"],
            ["source image", "mask", "reference image"],
        ),
        SmartRoute.STUDIO_COMBO: (
            ["SDXL base", "OpenPose ControlNet", "IP-Adapter", "SDXL inpaint"],
            ["source image", "pose control", "reference image", "mask refinement"],
        ),
    }
    return mapping[route]


def build_smart_plan(user_prompt: str, uploaded_files: Any) -> tuple[SmartPlan, dict[str, Any]]:
    images = load_smart_images(uploaded_files, user_prompt)
    ollama_status = get_ollama_status()
    vision_used = analyze_images_with_ollama(images, ollama_status)
    assign_natural_image_roles(images, user_prompt)

    source = next((item for item in images if item.role == "source"), None)
    reference = next((item for item in images if item.role == "reference"), None)
    mask = next((item for item in images if item.role == "mask"), None)
    control = next((item for item in images if item.role == "pose_control"), None)
    preliminary = deterministic_route(user_prompt, source, reference, mask, control)
    text_analysis = analyze_text_with_ollama(user_prompt, preliminary, images, ollama_status)
    desired = deterministic_route(user_prompt, source, reference, mask, control, text_analysis)
    availability = component_availability()
    route, fallback_notes, fallback_used = degrade_route(
        desired, source, reference, mask, control, availability
    )

    positive_prompt = ""
    negative_prompt = DEFAULT_NEGATIVE_PROMPT
    if text_analysis and text_analysis.get("confidence", 0.0) >= 0.45:
        positive_prompt = str(text_analysis.get("enhanced_prompt", ""))[:2000]
        supplied_negative = str(text_analysis.get("negative_prompt", ""))[:1000]
        if supplied_negative:
            negative_prompt = supplied_negative
    if not positive_prompt:
        positive_prompt = fallback_enhanced_prompt(user_prompt, route, source, reference)

    if route == SmartRoute.FALLBACK_TEXT_TO_IMAGE and reference is not None:
        visual = reference.visual_prompt_details or reference.summary
        if visual:
            positive_prompt = f"{positive_prompt}, visual reference description: {visual}"

    models, controls = route_models_and_controls(route)
    explanation = [f"Deterministic planner selected `{desired.value}`.", *fallback_notes]
    if text_analysis and text_analysis.get("explanation"):
        explanation.append(f"Local text model: {text_analysis['explanation'][:300]}")
    if reference is not None and source is None:
        explanation.append(
            "The current backend has no reference-only IP-Adapter text-to-image pipeline; it uses SDXL text-to-image with the local visual description."
        )
        fallback_used = True

    ollama_used: list[str] = []
    if vision_used:
        ollama_used.append(OLLAMA_VISION_MODEL)
    if text_analysis:
        ollama_used.append(OLLAMA_TEXT_MODEL)
    plan = SmartPlan(
        route=route,
        positive_prompt=positive_prompt,
        negative_prompt=negative_prompt,
        source=source,
        reference=reference,
        mask=mask,
        control=control,
        image_inputs=images,
        models_used=models,
        controls_used=controls,
        explanation=explanation,
        ollama_used=ollama_used,
        fallback_used=fallback_used,
    )
    return plan, ollama_status


def project_relative(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path.resolve())


def validate_json_file(path: Path) -> str | None:
    try:
        with path.open("r", encoding="utf-8") as handle:
            parsed = json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        return str(exc)
    if not isinstance(parsed, dict):
        return "JSON root is not an object"
    return None


def deep_validate_local_components() -> list[str]:
    findings: list[str] = []
    json_paths = (
        DEFAULT_TEXT2IMG_MODEL / "model_index.json",
        DEFAULT_INPAINT_MODEL / "model_index.json",
        DEFAULT_CONTROLNET_OPENPOSE_MODEL / "config.json",
        DEFAULT_IP_ADAPTER_MODEL / "sdxl_models" / "image_encoder" / "config.json",
    )
    for path in json_paths:
        if path.is_file():
            error = validate_json_file(path)
            if error:
                findings.append(f"ERROR: `{project_relative(path)}` is invalid JSON: {error}")

    safetensor_paths = (
        DEFAULT_CONTROLNET_OPENPOSE_MODEL / "diffusion_pytorch_model.safetensors",
        DEFAULT_IP_ADAPTER_MODEL / "sdxl_models" / "image_encoder" / "model.safetensors",
    )
    try:
        from safetensors import safe_open

        for path in safetensor_paths:
            if not path.is_file():
                continue
            try:
                with safe_open(path, framework="pt", device="cpu") as handle:
                    if not list(handle.keys()):
                        findings.append(f"ERROR: `{project_relative(path)}` has no tensor keys.")
            except Exception as exc:
                findings.append(f"ERROR: `{project_relative(path)}` header could not be read: {exc}")
    except ImportError:
        findings.append("WARNING: safetensors is unavailable, so weight headers were not checked.")

    adapter_path = DEFAULT_IP_ADAPTER_MODEL / "sdxl_models" / "ip-adapter_sdxl.bin"
    if adapter_path.is_file():
        try:
            state = torch.load(adapter_path, map_location="cpu", weights_only=True)
            if not isinstance(state, dict) or not {"image_proj", "ip_adapter"}.issubset(state):
                findings.append("ERROR: IP-Adapter weight does not contain expected `image_proj` and `ip_adapter` sections.")
            del state
            gc.collect()
        except Exception as exc:
            findings.append(f"ERROR: IP-Adapter weight could not be inspected: {exc}")
    return findings


def model_status_rows() -> list[dict[str, str]]:
    specs = [
        {
            "component": "SDXL base",
            "paths": [DEFAULT_TEXT2IMG_MODEL / "model_index.json"],
            "purpose": "Text-to-image and all source-based first passes",
            "workflows": "text, image, OpenPose, IP-Adapter, Studio",
            "fix": "Download the complete SDXL base Diffusers folder.",
        },
        {
            "component": "SDXL inpaint",
            "paths": [DEFAULT_INPAINT_MODEL / "model_index.json"],
            "purpose": "Masked edits",
            "workflows": "inpaint, inpaint + reference, Studio refinement",
            "fix": "Download the SDXL 1.0 inpainting Diffusers folder.",
        },
        {
            "component": "OpenPose ControlNet",
            "paths": [
                DEFAULT_CONTROLNET_OPENPOSE_MODEL / "config.json",
                DEFAULT_CONTROLNET_OPENPOSE_MODEL / "diffusion_pytorch_model.safetensors",
            ],
            "purpose": "Pose and body-layout conditioning",
            "workflows": "OpenPose and combined Studio",
            "fix": "Download the xinsir SDXL OpenPose ControlNet config and main safetensors weight.",
        },
        {
            "component": "OpenPose annotators",
            "paths": [
                DEFAULT_ANNOTATORS_DIR / "body_pose_model.pth",
                DEFAULT_ANNOTATORS_DIR / "hand_pose_model.pth",
                DEFAULT_ANNOTATORS_DIR / "facenet.pth",
            ],
            "purpose": "Local pose-map extraction",
            "workflows": "Automatic OpenPose extraction",
            "fix": "Download all three lllyasviel/Annotators files.",
        },
        {
            "component": "IP-Adapter",
            "paths": [DEFAULT_IP_ADAPTER_MODEL / "sdxl_models" / "ip-adapter_sdxl.bin"],
            "purpose": "Reference-image conditioning",
            "workflows": "IP-Adapter and combined Studio",
            "fix": "Download `sdxl_models/ip-adapter_sdxl.bin` from h94/IP-Adapter.",
        },
        {
            "component": "IP-Adapter image encoder",
            "paths": [
                DEFAULT_IP_ADAPTER_MODEL / "sdxl_models" / "image_encoder" / "config.json",
                DEFAULT_IP_ADAPTER_MODEL / "sdxl_models" / "image_encoder" / "model.safetensors",
            ],
            "purpose": "Converts reference images to matching SDXL embeddings",
            "workflows": "Every IP-Adapter route",
            "fix": "Download the matching `sdxl_models/image_encoder` config and safetensors weight.",
        },
    ]
    rows: list[dict[str, str]] = []
    for spec in specs:
        missing = [path for path in spec["paths"] if not path.is_file()]
        rows.append(
            {
                "component": spec["component"],
                "status": "OK" if not missing else "MISSING",
                "path": "<br>".join(f"`{project_relative(path)}`" for path in spec["paths"]),
                "purpose": spec["purpose"],
                "workflows": spec["workflows"],
                "fix": "" if not missing else spec["fix"],
            }
        )

    lora_files: list[Path] = []
    existing_dirs = [path for path in DEFAULT_LORA_DIRS if path.is_dir()]
    for directory in existing_dirs:
        lora_files.extend(sorted(directory.glob("*.safetensors")))
        lora_files.extend(sorted(directory.glob("*.bin")))
    rows.append(
        {
            "component": "Optional LoRA folders",
            "status": "NOT TESTED" if lora_files else ("WARNING" if existing_dirs else "MISSING"),
            "path": "<br>".join(f"`{project_relative(path)}`" for path in existing_dirs or DEFAULT_LORA_DIRS),
            "purpose": f"Optional style/character adapters ({len(lora_files)} file(s) found)",
            "workflows": "CLI and legacy UI when explicitly enabled",
            "fix": "No action required; smart UI intentionally leaves LoRA disabled.",
        }
    )
    return rows


def render_system_status(deep: bool = False) -> tuple[str, str]:
    rows = model_status_rows()
    ollama = get_ollama_status(timeout=2.0)
    cuda_available = torch.cuda.is_available()
    gpu_name = torch.cuda.get_device_name(0) if cuda_available else "Not detected"
    vram = f"{cuda_vram_gb():.1f} GB" if cuda_available else "0 GB"
    cuda_runtime = torch.version.cuda or "None (CPU-only PyTorch build)"
    system_lines = [
        "### Runtime",
        f"- CUDA available: **{'Yes' if cuda_available else 'No'}**",
        f"- PyTorch: `{torch.__version__}`",
        f"- PyTorch CUDA runtime: `{cuda_runtime}`",
        f"- GPU: `{gpu_name}`",
        f"- VRAM: `{vram}`",
        f"- Ollama: **{'Running' if ollama['running'] else 'Unavailable'}** at `{OLLAMA_BASE_URL}`",
        f"- `{OLLAMA_TEXT_MODEL}`: **{'Found' if ollama['text_model'] else 'Missing'}**",
        f"- `{OLLAMA_VISION_MODEL}`: **{'Found' if ollama['vision_model'] else 'Missing'}**",
        "",
        "### Local components",
        "| Component | Status | Path | Purpose / dependent workflows |",
        "| --- | --- | --- | --- |",
    ]
    for row in rows:
        details = f"{row['purpose']}; {row['workflows']}"
        if row["fix"]:
            details += f". Fix: {row['fix']}"
        system_lines.append(f"| {row['component']} | **{row['status']}** | {row['path']} | {details} |")

    diagnostics: list[str] = []
    if not cuda_available:
        diagnostics.append(
            "CUDA is unavailable. Confirm the NVIDIA driver and install a CUDA-enabled PyTorch build; CPU generation will be extremely slow."
        )
    if torch.version.cuda is None:
        diagnostics.append("CPU-only PyTorch is installed. Reinstall torch and torchvision together from the CUDA 12.6 index.")
    missing_components = [row["component"] for row in rows if row["status"] == "MISSING"]
    if missing_components:
        diagnostics.append(f"Missing components: {', '.join(missing_components)}.")
    if not ollama["running"]:
        diagnostics.append("Ollama is optional and is not running; deterministic routing and prompt enhancement remain available.")
    else:
        if not ollama["text_model"]:
            diagnostics.append(f"Optional text model `{OLLAMA_TEXT_MODEL}` is missing; deterministic text routing will be used.")
        if not ollama["vision_model"]:
            diagnostics.append(f"Optional vision model `{OLLAMA_VISION_MODEL}` is missing; image heuristics will be used.")
    if deep:
        deep_findings = deep_validate_local_components()
        diagnostics.extend(deep_findings or ["Deep structural validation passed. No model was downloaded and no image was generated."])
    if not diagnostics:
        diagnostics.append("System and structural model checks passed.")
    return "\n".join(system_lines), "\n\n".join(f"- {item}" for item in diagnostics)


def validate_model_path(model_path: Path) -> Path:
    model_path = model_path.resolve()
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model folder not found: {model_path}\n"
            "Run the README download commands first, or pass --model-path."
        )
    if not (model_path / "model_index.json").exists():
        raise FileNotFoundError(
            f"Missing model_index.json in {model_path}. This must be a Diffusers model folder."
        )
    return model_path


def validate_component_path(component_path: str | Path, label: str) -> Path:
    resolved_path = Path(component_path).resolve()
    if not resolved_path.exists():
        raise FileNotFoundError(f"{label} folder not found: {resolved_path}")
    if not (resolved_path / "config.json").exists() and not (resolved_path / "model_index.json").exists():
        raise FileNotFoundError(
            f"{label} folder is missing config.json/model_index.json: {resolved_path}"
        )
    return resolved_path


def validate_ip_adapter_path(
    ip_adapter_path: str | Path,
    subfolder: str | None,
    weight_name: str,
    image_encoder_folder: str | None = DEFAULT_IP_ADAPTER_IMAGE_ENCODER,
) -> Path:
    adapter_text = str(ip_adapter_path).strip()
    if not adapter_text:
        raise FileNotFoundError("IP-Adapter folder is required.")

    resolved_path = Path(adapter_text)
    if not resolved_path.is_absolute():
        resolved_path = PROJECT_ROOT / resolved_path
    resolved_path = resolved_path.resolve()

    if not resolved_path.exists():
        raise FileNotFoundError(f"IP-Adapter folder not found: {resolved_path}")
    if not resolved_path.is_dir():
        raise FileNotFoundError(f"IP-Adapter path must be a folder: {resolved_path}")

    weight_text = str(weight_name).strip()
    if not weight_text:
        raise FileNotFoundError("IP-Adapter weight file name is required.")

    subfolder_text = str(subfolder or "").strip()
    weight_path = resolved_path / subfolder_text / weight_text if subfolder_text else resolved_path / weight_text
    if not weight_path.exists():
        raise FileNotFoundError(
            f"IP-Adapter weight not found: {weight_path}\n"
            "Run the README IP-Adapter download command, or update the folder/subfolder/weight fields."
        )

    image_encoder_path = resolve_ip_adapter_image_encoder_path(
        resolved_path,
        subfolder_text,
        image_encoder_folder,
    )
    if image_encoder_path is not None:
        if not image_encoder_path.exists():
            raise FileNotFoundError(
                f"IP-Adapter image encoder folder not found: {image_encoder_path}\n"
                "Run the README IP-Adapter download command, or update the image encoder folder field."
            )
        if not (image_encoder_path / "config.json").exists():
            raise FileNotFoundError(
                f"IP-Adapter image encoder folder is missing config.json: {image_encoder_path}"
            )

    return resolved_path


def resolve_ip_adapter_image_encoder_path(
    ip_adapter_path: Path,
    subfolder: str | None,
    image_encoder_folder: str | None,
) -> Path | None:
    image_encoder_text = str(image_encoder_folder or "").strip()
    if not image_encoder_text:
        return None

    normalized = image_encoder_text.replace("\\", "/")
    if "/" in normalized:
        return ip_adapter_path / normalized

    subfolder_text = str(subfolder or "").strip()
    if subfolder_text:
        return ip_adapter_path / subfolder_text / image_encoder_text
    return ip_adapter_path / image_encoder_text


def validate_lora_path(lora_path: str | Path | None) -> Path | None:
    if lora_path is None:
        return None
    lora_text = str(lora_path).strip()
    if not lora_text:
        return None

    candidate = Path(lora_text)
    if not candidate.is_absolute():
        candidate = PROJECT_ROOT / candidate
    candidate = candidate.resolve()

    if not candidate.exists():
        raise FileNotFoundError(f"LoRA file or folder not found: {candidate}")
    if not candidate.is_file() and not candidate.is_dir():
        raise FileNotFoundError(f"LoRA path must be a file or folder: {candidate}")
    return candidate


def apply_lora(pipe: Any, lora_path: str | Path | None, lora_scale: float) -> None:
    resolved_lora = validate_lora_path(lora_path)
    if resolved_lora is None:
        return
    if not hasattr(pipe, "load_lora_weights"):
        raise RuntimeError("This pipeline does not support LoRA loading.")

    lora_scale = float(lora_scale)
    load_kwargs: dict[str, Any] = {
        "adapter_name": LORA_ADAPTER_NAME,
        "local_files_only": True,
    }

    def load_weights(kwargs: dict[str, Any]) -> None:
        if resolved_lora.is_file():
            pipe.load_lora_weights(str(resolved_lora.parent), weight_name=resolved_lora.name, **kwargs)
        else:
            pipe.load_lora_weights(str(resolved_lora), **kwargs)

    try:
        try:
            load_weights(load_kwargs)
        except TypeError:
            load_kwargs.pop("local_files_only", None)
            load_weights(load_kwargs)
    except ValueError as exc:
        message = str(exc)
        if "Invalid LoRA checkpoint" in message:
            raise ValueError(
                "Invalid LoRA checkpoint for this Diffusers SDXL pipeline. "
                "Choose an SDXL LoRA file, not a full model checkpoint, embedding, ControlNet, IP-Adapter, "
                "Flux/Pony/SD1.5 LoRA, or LyCORIS/LoHa/LoKr file. "
                f"Selected path: {resolved_lora}"
            ) from exc
        raise

    if hasattr(pipe, "set_adapters"):
        try:
            pipe.set_adapters([LORA_ADAPTER_NAME], adapter_weights=[lora_scale])
        except TypeError:
            pipe.set_adapters([LORA_ADAPTER_NAME], weights=[lora_scale])


def lora_path_from_ui(enabled: bool, lora_path: str | Path | None) -> str | Path | None:
    if not enabled:
        return None
    return lora_path


def default_existing_lora_dir() -> str:
    for directory in DEFAULT_LORA_DIRS:
        if directory.exists():
            return str(directory)
    return ""


def load_image(path: Path, mode: str = "RGB") -> Image.Image:
    if not path.exists():
        raise FileNotFoundError(f"Input image not found: {path}")
    return Image.open(path).convert(mode)


def load_native_image(path: Path) -> Image.Image:
    if not path.exists():
        raise FileNotFoundError(f"Input image not found: {path}")
    with Image.open(path) as opened:
        return opened.copy()


def round_to_multiple(value: int, multiple: int = 64) -> int:
    return max(multiple, int(round(value / multiple) * multiple))


def resize_for_sdxl(
    image: Image.Image,
    width: int | None,
    height: int | None,
    max_side: int,
) -> Image.Image:
    if width and height:
        target_size = (round_to_multiple(width), round_to_multiple(height))
    else:
        current_width, current_height = image.size
        scale = min(1.0, max_side / max(current_width, current_height))
        target_size = (
            round_to_multiple(int(current_width * scale)),
            round_to_multiple(int(current_height * scale)),
        )

    if image.size == target_size:
        return image
    return image.resize(target_size, Image.Resampling.LANCZOS)


def image_from_editor(editor_value: Any) -> Image.Image | None:
    if isinstance(editor_value, Image.Image):
        return editor_value.convert("RGB")
    if not isinstance(editor_value, dict):
        return None
    image = editor_value.get("background") or editor_value.get("image")
    if image is None:
        image = editor_value.get("composite")
    if isinstance(image, Image.Image):
        return image.convert("RGB")
    return None


def mask_from_editor(editor_value: Any) -> Image.Image | None:
    if not isinstance(editor_value, dict):
        return None

    background = image_from_editor(editor_value)
    layers = editor_value.get("layers") or []
    if background is None or not layers:
        return None

    mask = Image.new("L", background.size, 0)
    for layer in layers:
        if not isinstance(layer, Image.Image):
            continue
        if layer.mode == "RGBA":
            layer_mask = layer.getchannel("A")
        else:
            layer_mask = layer.convert("L")
        if layer_mask.size != background.size:
            layer_mask = layer_mask.resize(background.size, Image.Resampling.NEAREST)
        mask = ImageChops.lighter(mask, layer_mask)

    if not mask.getbbox():
        return None
    return mask


def resolve_inpaint_inputs(
    editor_value: Any,
    uploaded_mask: Image.Image | None,
    width: int | None,
    height: int | None,
    max_side: int,
) -> tuple[Image.Image, Image.Image]:
    image = image_from_editor(editor_value)
    if image is None:
        raise ValueError("Upload an input image.")

    image = resize_for_sdxl(image, width, height, max_side)
    if uploaded_mask is not None:
        mask = uploaded_mask
    else:
        mask = mask_from_editor(editor_value)

    if mask is None:
        raise ValueError("Draw a mask or upload a black/white mask image.")

    normalized_mask, _ = normalize_inpaint_mask(mask, image.size)
    return image, normalized_mask


def cuda_vram_gb() -> float:
    if not torch.cuda.is_available():
        return 0.0
    return torch.cuda.get_device_properties(0).total_memory / (1024**3)


def should_cpu_offload(mode: str) -> bool:
    if not torch.cuda.is_available():
        return False
    if mode == "always":
        return True
    if mode == "never":
        return False
    return cuda_vram_gb() <= 10.0


def clear_gpu_memory() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        try:
            torch.cuda.ipc_collect()
        except RuntimeError:
            pass


def prepare_pipeline_for_inference(pipe: Any, cpu_offload: str, attention_slicing: bool = True) -> Any:
    pipe.set_progress_bar_config(disable=False)

    if attention_slicing and hasattr(pipe, "enable_attention_slicing"):
        pipe.enable_attention_slicing()
    if hasattr(pipe, "enable_vae_slicing"):
        pipe.enable_vae_slicing()
    if hasattr(pipe, "enable_vae_tiling"):
        pipe.enable_vae_tiling()

    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        if should_cpu_offload(cpu_offload):
            pipe.enable_model_cpu_offload()
        else:
            pipe.to("cuda")
    else:
        pipe.to("cpu")

    return pipe


def load_local_ip_adapter(
    pipe: Any,
    ip_adapter_path: Path,
    ip_adapter_subfolder: str,
    ip_adapter_weight: str,
    ip_adapter_image_encoder: str | None,
) -> None:
    load_kwargs: dict[str, Any] = {
        "subfolder": str(ip_adapter_subfolder).strip() or None,
        "weight_name": str(ip_adapter_weight).strip(),
        "image_encoder_folder": str(ip_adapter_image_encoder or "").strip() or None,
        "local_files_only": True,
    }
    try:
        pipe.load_ip_adapter(str(ip_adapter_path), **load_kwargs)
    except TypeError as exc:
        if "local_files_only" not in str(exc):
            raise
        load_kwargs.pop("local_files_only", None)
        pipe.load_ip_adapter(str(ip_adapter_path), **load_kwargs)

    validate_loaded_ip_adapter_compatibility(
        pipe,
        ip_adapter_path,
        ip_adapter_subfolder,
        ip_adapter_weight,
        ip_adapter_image_encoder,
    )


def validate_loaded_ip_adapter_compatibility(
    pipe: Any,
    ip_adapter_path: Path,
    ip_adapter_subfolder: str,
    ip_adapter_weight: str,
    ip_adapter_image_encoder: str | None,
) -> None:
    image_encoder = getattr(pipe, "image_encoder", None)
    unet = getattr(pipe, "unet", None)
    encoder_hid_proj = getattr(unet, "encoder_hid_proj", None)
    projection_layers = getattr(encoder_hid_proj, "image_projection_layers", None)
    if image_encoder is None or not projection_layers:
        return

    projection_layer = projection_layers[0]
    image_embeds = getattr(projection_layer, "image_embeds", None)
    expected_dim = getattr(image_embeds, "in_features", None)
    actual_dim = getattr(getattr(image_encoder, "config", None), "projection_dim", None)
    if expected_dim is None or actual_dim is None or int(expected_dim) == int(actual_dim):
        return

    encoder_path = resolve_ip_adapter_image_encoder_path(
        ip_adapter_path,
        ip_adapter_subfolder,
        ip_adapter_image_encoder,
    )
    raise RuntimeError(
        "IP-Adapter image encoder is incompatible with the selected adapter weight. "
        f"The adapter expects image embeddings with width {expected_dim}, but the selected image encoder outputs "
        f"width {actual_dim}. Selected weight: {ip_adapter_path / ip_adapter_subfolder / ip_adapter_weight}. "
        f"Selected image encoder: {encoder_path}. For h94/IP-Adapter standard SDXL, use subfolder "
        f"`{DEFAULT_IP_ADAPTER_SUBFOLDER}`, weight `{DEFAULT_IP_ADAPTER_WEIGHT}`, and image encoder folder "
        f"`{DEFAULT_IP_ADAPTER_IMAGE_ENCODER}` after downloading `sdxl_models/image_encoder/*`."
    )


def load_pipeline(
    task: str,
    model_path: Path,
    cpu_offload: str,
    lora_path: str | Path | None = None,
    lora_scale: float = 0.8,
) -> Any:
    model_path = validate_model_path(model_path)
    pipeline_cls = PIPELINE_TYPES[task]

    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    common_kwargs = {
        "torch_dtype": dtype,
        "use_safetensors": True,
        "local_files_only": True,
    }

    try:
        pipe = pipeline_cls.from_pretrained(model_path, variant="fp16", **common_kwargs)
    except (OSError, ValueError):
        pipe = pipeline_cls.from_pretrained(model_path, **common_kwargs)

    if hasattr(pipe, "safety_checker"):
        pipe.safety_checker = None
    if hasattr(pipe, "requires_safety_checker"):
        pipe.requires_safety_checker = False

    apply_lora(pipe, lora_path, lora_scale)

    return prepare_pipeline_for_inference(pipe, cpu_offload, attention_slicing=True)


def load_openpose_pipeline(
    base_model_path: Path,
    controlnet_path: Path,
    cpu_offload: str,
    lora_path: str | Path | None = None,
    lora_scale: float = 0.8,
) -> Any:
    base_model_path = validate_model_path(base_model_path)
    controlnet_path = validate_component_path(controlnet_path, "ControlNet OpenPose")

    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    common_kwargs = {
        "torch_dtype": dtype,
        "use_safetensors": True,
        "local_files_only": True,
    }

    try:
        controlnet = ControlNetModel.from_pretrained(controlnet_path, variant="fp16", **common_kwargs)
    except (OSError, ValueError):
        controlnet = ControlNetModel.from_pretrained(controlnet_path, **common_kwargs)

    try:
        pipe = StableDiffusionXLControlNetImg2ImgPipeline.from_pretrained(
            base_model_path,
            controlnet=controlnet,
            variant="fp16",
            **common_kwargs,
        )
    except (OSError, ValueError):
        pipe = StableDiffusionXLControlNetImg2ImgPipeline.from_pretrained(
            base_model_path,
            controlnet=controlnet,
            **common_kwargs,
        )

    if hasattr(pipe, "safety_checker"):
        pipe.safety_checker = None
    if hasattr(pipe, "requires_safety_checker"):
        pipe.requires_safety_checker = False

    apply_lora(pipe, lora_path, lora_scale)

    return prepare_pipeline_for_inference(pipe, cpu_offload, attention_slicing=True)


def load_ip_adapter_pipeline(
    base_model_path: Path,
    ip_adapter_path: Path,
    ip_adapter_subfolder: str,
    ip_adapter_weight: str,
    ip_adapter_image_encoder: str | None,
    cpu_offload: str,
    lora_path: str | Path | None = None,
    lora_scale: float = 0.8,
) -> Any:
    base_model_path = validate_model_path(base_model_path)
    ip_adapter_path = validate_ip_adapter_path(
        ip_adapter_path,
        ip_adapter_subfolder,
        ip_adapter_weight,
        ip_adapter_image_encoder,
    )

    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    common_kwargs = {
        "torch_dtype": dtype,
        "use_safetensors": True,
        "local_files_only": True,
    }

    try:
        pipe = StableDiffusionXLImg2ImgPipeline.from_pretrained(
            base_model_path,
            variant="fp16",
            **common_kwargs,
        )
    except (OSError, ValueError):
        pipe = StableDiffusionXLImg2ImgPipeline.from_pretrained(base_model_path, **common_kwargs)

    if hasattr(pipe, "safety_checker"):
        pipe.safety_checker = None
    if hasattr(pipe, "requires_safety_checker"):
        pipe.requires_safety_checker = False

    apply_lora(pipe, lora_path, lora_scale)

    load_local_ip_adapter(
        pipe,
        ip_adapter_path,
        ip_adapter_subfolder,
        ip_adapter_weight,
        ip_adapter_image_encoder,
    )

    # IP-Adapter must keep the default/IP attention processors. Attention slicing
    # swaps in SlicedAttnProcessor, which Diffusers cannot convert for IP-Adapter.
    return prepare_pipeline_for_inference(pipe, cpu_offload, attention_slicing=False)


def load_controlnet_ip_adapter_pipeline(
    base_model_path: Path,
    controlnet_path: Path,
    ip_adapter_path: Path,
    ip_adapter_subfolder: str,
    ip_adapter_weight: str,
    ip_adapter_image_encoder: str | None,
    cpu_offload: str,
    lora_path: str | Path | None = None,
    lora_scale: float = 0.8,
) -> Any:
    base_model_path = validate_model_path(base_model_path)
    controlnet_path = validate_component_path(controlnet_path, "ControlNet OpenPose")
    ip_adapter_path = validate_ip_adapter_path(
        ip_adapter_path,
        ip_adapter_subfolder,
        ip_adapter_weight,
        ip_adapter_image_encoder,
    )

    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    common_kwargs = {
        "torch_dtype": dtype,
        "use_safetensors": True,
        "local_files_only": True,
    }

    try:
        controlnet = ControlNetModel.from_pretrained(controlnet_path, variant="fp16", **common_kwargs)
    except (OSError, ValueError):
        controlnet = ControlNetModel.from_pretrained(controlnet_path, **common_kwargs)

    try:
        pipe = StableDiffusionXLControlNetImg2ImgPipeline.from_pretrained(
            base_model_path,
            controlnet=controlnet,
            variant="fp16",
            **common_kwargs,
        )
    except (OSError, ValueError):
        pipe = StableDiffusionXLControlNetImg2ImgPipeline.from_pretrained(
            base_model_path,
            controlnet=controlnet,
            **common_kwargs,
        )

    if hasattr(pipe, "safety_checker"):
        pipe.safety_checker = None
    if hasattr(pipe, "requires_safety_checker"):
        pipe.requires_safety_checker = False

    apply_lora(pipe, lora_path, lora_scale)
    load_local_ip_adapter(
        pipe,
        ip_adapter_path,
        ip_adapter_subfolder,
        ip_adapter_weight,
        ip_adapter_image_encoder,
    )

    return prepare_pipeline_for_inference(pipe, cpu_offload, attention_slicing=False)


def load_inpaint_ip_adapter_pipeline(
    inpaint_model_path: Path,
    ip_adapter_path: Path,
    ip_adapter_subfolder: str,
    ip_adapter_weight: str,
    ip_adapter_image_encoder: str | None,
    cpu_offload: str,
    lora_path: str | Path | None = None,
    lora_scale: float = 0.8,
) -> Any:
    inpaint_model_path = validate_model_path(inpaint_model_path)
    ip_adapter_path = validate_ip_adapter_path(
        ip_adapter_path,
        ip_adapter_subfolder,
        ip_adapter_weight,
        ip_adapter_image_encoder,
    )

    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    common_kwargs = {
        "torch_dtype": dtype,
        "use_safetensors": True,
        "local_files_only": True,
    }

    try:
        pipe = StableDiffusionXLInpaintPipeline.from_pretrained(
            inpaint_model_path,
            variant="fp16",
            **common_kwargs,
        )
    except (OSError, ValueError):
        pipe = StableDiffusionXLInpaintPipeline.from_pretrained(inpaint_model_path, **common_kwargs)

    if hasattr(pipe, "safety_checker"):
        pipe.safety_checker = None
    if hasattr(pipe, "requires_safety_checker"):
        pipe.requires_safety_checker = False

    apply_lora(pipe, lora_path, lora_scale)
    load_local_ip_adapter(
        pipe,
        ip_adapter_path,
        ip_adapter_subfolder,
        ip_adapter_weight,
        ip_adapter_image_encoder,
    )

    return prepare_pipeline_for_inference(pipe, cpu_offload, attention_slicing=False)


def make_openpose_control_image(
    image: Image.Image,
    annotators_path: str | Path,
    include_hand_face: bool = True,
) -> Image.Image:
    annotators_dir = Path(annotators_path).resolve()
    if not annotators_dir.exists():
        raise FileNotFoundError(f"OpenPose annotators folder not found: {annotators_dir}")

    try:
        from controlnet_aux import OpenposeDetector
    except ImportError as exc:
        raise RuntimeError("controlnet-aux is not installed. Install it before using OpenPose.") from exc

    try:
        detector = OpenposeDetector.from_pretrained(str(annotators_dir), local_files_only=True)
    except TypeError:
        detector = OpenposeDetector.from_pretrained(str(annotators_dir))

    try:
        control_image = detector(image.convert("RGB"), hand_and_face=include_hand_face)
    except TypeError:
        control_image = detector(image.convert("RGB"))

    return control_image.convert("RGB")


def make_generator(seed: int | float | None) -> torch.Generator | None:
    if seed is None or seed < 0:
        return None
    seed = int(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.Generator(device=device).manual_seed(seed)


def save_image(image: Image.Image, output_path: Path) -> Path:
    output_path = output_path.resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(output_path)
    return output_path


def compose_studio_prompt(
    instruction: str,
    source_description: str = "",
    reference_description: str = "",
) -> str:
    parts = [str(instruction or "").strip()]
    source_text = str(source_description or "").strip()
    reference_text = str(reference_description or "").strip()
    if source_text:
        parts.append(f"Source image context: {source_text}")
    if reference_text:
        parts.append(f"Reference image guidance: {reference_text}")
    parts.append("coherent controlled edit, clean details, high quality")
    return ", ".join(part for part in parts if part)


def run_text2img(args: argparse.Namespace) -> Path:
    pipe = load_pipeline("text2img", args.model_path, args.cpu_offload, args.lora_path, args.lora_scale)
    width = round_to_multiple(args.width)
    height = round_to_multiple(args.height)

    with torch.inference_mode():
        result = pipe(
            prompt=args.prompt,
            negative_prompt=args.negative_prompt or None,
            width=width,
            height=height,
            guidance_scale=args.guidance_scale,
            num_inference_steps=args.steps,
            generator=make_generator(args.seed),
        ).images[0]

    output_path = save_image(result, args.output)
    clear_gpu_memory()
    return output_path


def run_img2img(args: argparse.Namespace) -> Path:
    pipe = load_pipeline("img2img", args.model_path, args.cpu_offload, args.lora_path, args.lora_scale)
    init_image = resize_for_sdxl(load_image(args.image), args.width, args.height, args.max_side)

    with torch.inference_mode():
        result = pipe(
            prompt=args.prompt,
            negative_prompt=args.negative_prompt or None,
            image=init_image,
            strength=args.strength,
            guidance_scale=args.guidance_scale,
            num_inference_steps=args.steps,
            generator=make_generator(args.seed),
        ).images[0]

    output_path = save_image(result, args.output)
    clear_gpu_memory()
    return output_path


def run_inpaint(args: argparse.Namespace) -> Path:
    pipe = load_pipeline("inpaint", args.model_path, args.cpu_offload, args.lora_path, args.lora_scale)
    init_image = resize_for_sdxl(load_image(args.image).convert("RGB"), args.width, args.height, args.max_side)
    mask_image, diagnostics = normalize_inpaint_mask(load_native_image(args.mask), init_image.size)
    diagnostics.update({"source_size": init_image.size, "route": "inpaint", "model": "SDXL inpaint"})
    print(format_inpaint_diagnostics(diagnostics))

    result = call_inpaint_pipeline(
        pipe,
        image=init_image,
        mask_image=mask_image,
        prompt=args.prompt,
        negative_prompt=args.negative_prompt,
        strength=args.strength,
        guidance_scale=args.guidance_scale,
        steps=args.steps,
        generator=make_generator(args.seed),
    )

    output_path = save_image(result, args.output)
    clear_gpu_memory()
    return output_path


def run_diagnose_inpaint(args: argparse.Namespace) -> Path:
    source = resize_for_sdxl(load_image(args.image).convert("RGB"), args.width, args.height, args.max_side)
    mask, diagnostics = normalize_inpaint_mask(load_native_image(args.mask), source.size)
    diagnostics.update({"source_size": source.size, "route": "diagnose-inpaint", "model": "SDXL inpaint"})
    diagnostic_dir = DEFAULT_OUTPUT_DIR / "inpaint diagnostics"
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    debug_mask_path = Path(args.debug_mask) if args.debug_mask else diagnostic_dir / f"normalized_mask_{timestamp}.png"
    saved_mask = save_image(mask, debug_mask_path)
    print(format_inpaint_diagnostics(diagnostics))
    print(f"Normalized debug mask: {saved_mask}")
    if args.validate_only:
        return saved_mask

    pipe = load_pipeline("inpaint", args.model_path, args.cpu_offload)
    result = call_inpaint_pipeline(
        pipe,
        image=source,
        mask_image=mask,
        prompt=args.prompt,
        negative_prompt=args.negative_prompt,
        strength=args.strength,
        guidance_scale=args.guidance_scale,
        steps=args.steps,
        generator=make_generator(args.seed),
    )
    output_path = save_image(result, args.output)
    clear_gpu_memory()
    return output_path


def run_openpose(args: argparse.Namespace) -> Path:
    pipe = load_openpose_pipeline(
        args.model_path,
        args.controlnet_path,
        args.cpu_offload,
        args.lora_path,
        args.lora_scale,
    )
    init_image = resize_for_sdxl(load_image(args.image), args.width, args.height, args.max_side)
    if args.control_image:
        control_image = load_image(args.control_image)
        if control_image.size != init_image.size:
            control_image = control_image.resize(init_image.size, Image.Resampling.LANCZOS)
    else:
        control_image = make_openpose_control_image(init_image, args.annotators_path, args.hand_face)
        if control_image.size != init_image.size:
            control_image = control_image.resize(init_image.size, Image.Resampling.LANCZOS)

    with torch.inference_mode():
        result = pipe(
            prompt=args.prompt,
            negative_prompt=args.negative_prompt or None,
            image=init_image,
            control_image=control_image,
            strength=args.strength,
            guidance_scale=args.guidance_scale,
            controlnet_conditioning_scale=args.control_scale,
            num_inference_steps=args.steps,
            generator=make_generator(args.seed),
        ).images[0]

    output_path = save_image(result, args.output)
    clear_gpu_memory()
    return output_path


def run_ip_adapter(args: argparse.Namespace) -> Path:
    pipe = load_ip_adapter_pipeline(
        args.model_path,
        args.ip_adapter_path,
        args.ip_adapter_subfolder,
        args.ip_adapter_weight,
        args.ip_adapter_image_encoder,
        args.cpu_offload,
        args.lora_path,
        args.lora_scale,
    )
    pipe.set_ip_adapter_scale(args.ip_scale)
    init_image = resize_for_sdxl(load_image(args.image), args.width, args.height, args.max_side)
    reference_image = load_image(args.reference_image)

    with torch.inference_mode():
        result = pipe(
            prompt=args.prompt,
            negative_prompt=args.negative_prompt or None,
            image=init_image,
            ip_adapter_image=reference_image,
            strength=args.strength,
            guidance_scale=args.guidance_scale,
            num_inference_steps=args.steps,
            generator=make_generator(args.seed),
        ).images[0]

    output_path = save_image(result, args.output)
    clear_gpu_memory()
    return output_path


def run_studio(args: argparse.Namespace) -> Path | None:
    if args.image is None and not str(args.instruction or "").strip():
        return run_ui(args)
    if args.image is None or not str(args.instruction or "").strip():
        raise SystemExit(
            "CLI Studio requires both --instruction and --image. "
            "Run `python .\\sdxl_offline.py studio` with no image/instruction to open the browser UI."
        )

    prompt = compose_studio_prompt(args.instruction, args.source_description, args.reference_description)
    init_image = resize_for_sdxl(load_image(args.image), args.width, args.height, args.max_side)
    reference_image = load_image(args.reference_image) if args.reference_image and args.use_reference else None
    control_image = None

    if args.use_openpose:
        if args.control_image:
            control_image = load_image(args.control_image)
            if control_image.size != init_image.size:
                control_image = control_image.resize(init_image.size, Image.Resampling.LANCZOS)
        else:
            control_image = make_openpose_control_image(init_image, args.annotators_path, args.hand_face)
            if control_image.size != init_image.size:
                control_image = control_image.resize(init_image.size, Image.Resampling.LANCZOS)

    if args.use_openpose and reference_image is not None:
        pipe = load_controlnet_ip_adapter_pipeline(
            args.model_path,
            args.controlnet_path,
            args.ip_adapter_path,
            args.ip_adapter_subfolder,
            args.ip_adapter_weight,
            args.ip_adapter_image_encoder,
            args.cpu_offload,
            args.lora_path,
            args.lora_scale,
        )
        pipe.set_ip_adapter_scale(args.ip_scale)
        with torch.inference_mode():
            result = pipe(
                prompt=prompt,
                negative_prompt=args.negative_prompt or None,
                image=init_image,
                control_image=control_image,
                ip_adapter_image=reference_image,
                strength=args.strength,
                guidance_scale=args.guidance_scale,
                controlnet_conditioning_scale=args.control_scale,
                num_inference_steps=args.steps,
                generator=make_generator(args.seed),
            ).images[0]
    elif args.use_openpose:
        pipe = load_openpose_pipeline(
            args.model_path,
            args.controlnet_path,
            args.cpu_offload,
            args.lora_path,
            args.lora_scale,
        )
        with torch.inference_mode():
            result = pipe(
                prompt=prompt,
                negative_prompt=args.negative_prompt or None,
                image=init_image,
                control_image=control_image,
                strength=args.strength,
                guidance_scale=args.guidance_scale,
                controlnet_conditioning_scale=args.control_scale,
                num_inference_steps=args.steps,
                generator=make_generator(args.seed),
            ).images[0]
    elif reference_image is not None:
        pipe = load_ip_adapter_pipeline(
            args.model_path,
            args.ip_adapter_path,
            args.ip_adapter_subfolder,
            args.ip_adapter_weight,
            args.ip_adapter_image_encoder,
            args.cpu_offload,
            args.lora_path,
            args.lora_scale,
        )
        pipe.set_ip_adapter_scale(args.ip_scale)
        with torch.inference_mode():
            result = pipe(
                prompt=prompt,
                negative_prompt=args.negative_prompt or None,
                image=init_image,
                ip_adapter_image=reference_image,
                strength=args.strength,
                guidance_scale=args.guidance_scale,
                num_inference_steps=args.steps,
                generator=make_generator(args.seed),
            ).images[0]
    else:
        pipe = load_pipeline("img2img", args.model_path, args.cpu_offload, args.lora_path, args.lora_scale)
        with torch.inference_mode():
            result = pipe(
                prompt=prompt,
                negative_prompt=args.negative_prompt or None,
                image=init_image,
                strength=args.strength,
                guidance_scale=args.guidance_scale,
                num_inference_steps=args.steps,
                generator=make_generator(args.seed),
            ).images[0]

    if args.mask and args.refine_mask:
        del pipe
        clear_gpu_memory()
        mask_image, mask_diagnostics = normalize_inpaint_mask(load_native_image(args.mask), result.size)
        mask_diagnostics.update({"source_size": result.size, "route": "studio_combo", "model": "SDXL inpaint"})
        print(format_inpaint_diagnostics(mask_diagnostics))
        if reference_image is not None:
            refine_pipe = load_inpaint_ip_adapter_pipeline(
                args.inpaint_model_path,
                args.ip_adapter_path,
                args.ip_adapter_subfolder,
                args.ip_adapter_weight,
                args.ip_adapter_image_encoder,
                args.cpu_offload,
                args.lora_path,
                args.lora_scale,
            )
            refine_pipe.set_ip_adapter_scale(args.ip_scale)
            result = call_inpaint_pipeline(
                refine_pipe,
                image=result.convert("RGB"),
                mask_image=mask_image,
                prompt=prompt,
                negative_prompt=args.negative_prompt,
                strength=args.inpaint_strength,
                guidance_scale=args.guidance_scale,
                steps=args.steps,
                generator=make_generator(args.seed),
                ip_adapter_image=reference_image,
            )
        else:
            refine_pipe = load_pipeline(
                "inpaint",
                args.inpaint_model_path,
                args.cpu_offload,
                args.lora_path,
                args.lora_scale,
            )
            result = call_inpaint_pipeline(
                refine_pipe,
                image=result.convert("RGB"),
                mask_image=mask_image,
                prompt=prompt,
                negative_prompt=args.negative_prompt,
                strength=args.inpaint_strength,
                guidance_scale=args.guidance_scale,
                steps=args.steps,
                generator=make_generator(args.seed),
            )

    output_path = save_image(result, args.output)
    clear_gpu_memory()
    return output_path


class PipelineCache:
    def __init__(self) -> None:
        self.task: str | None = None
        self.model_path: Path | None = None
        self.inpaint_model_path: Path | None = None
        self.cpu_offload: str | None = None
        self.controlnet_path: Path | None = None
        self.ip_adapter_path: Path | None = None
        self.ip_adapter_subfolder: str | None = None
        self.ip_adapter_weight: str | None = None
        self.ip_adapter_image_encoder: str | None = None
        self.lora_path: Path | None = None
        self.lora_scale: float | None = None
        self.pipe: Any | None = None

    def get(
        self,
        task: str,
        model_path: str,
        cpu_offload: str,
        lora_path: str | Path | None = None,
        lora_scale: float = 0.8,
        controlnet_path: str | Path | None = None,
        ip_adapter_path: str | Path | None = None,
        ip_adapter_subfolder: str = DEFAULT_IP_ADAPTER_SUBFOLDER,
        ip_adapter_weight: str = DEFAULT_IP_ADAPTER_WEIGHT,
        ip_adapter_image_encoder: str = DEFAULT_IP_ADAPTER_IMAGE_ENCODER,
        inpaint_model_path: str | Path | None = None,
    ) -> Any:
        resolved_path = validate_model_path(Path(model_path))
        resolved_inpaint_path = (
            validate_model_path(Path(inpaint_model_path))
            if task == "inpaint_ip_adapter" and inpaint_model_path is not None
            else None
        )
        resolved_controlnet = (
            validate_component_path(controlnet_path, "ControlNet OpenPose")
            if task in {"openpose", "controlnet_ip_adapter"} and controlnet_path is not None
            else None
        )
        resolved_ip_adapter = (
            validate_ip_adapter_path(
                ip_adapter_path,
                ip_adapter_subfolder,
                ip_adapter_weight,
                ip_adapter_image_encoder,
            )
            if task in {"ip_adapter", "controlnet_ip_adapter", "inpaint_ip_adapter"} and ip_adapter_path is not None
            else None
        )
        resolved_ip_adapter_subfolder = str(ip_adapter_subfolder or "").strip()
        resolved_ip_adapter_weight = str(ip_adapter_weight or "").strip()
        resolved_ip_adapter_image_encoder = str(ip_adapter_image_encoder or "").strip()
        resolved_lora = validate_lora_path(lora_path)
        lora_scale = float(lora_scale)
        if (
            self.pipe is None
            or self.task != task
            or self.model_path != resolved_path
            or self.inpaint_model_path != resolved_inpaint_path
            or self.cpu_offload != cpu_offload
            or self.controlnet_path != resolved_controlnet
            or self.ip_adapter_path != resolved_ip_adapter
            or self.ip_adapter_subfolder != resolved_ip_adapter_subfolder
            or self.ip_adapter_weight != resolved_ip_adapter_weight
            or self.ip_adapter_image_encoder != resolved_ip_adapter_image_encoder
            or self.lora_path != resolved_lora
            or self.lora_scale != lora_scale
        ):
            self.pipe = None
            clear_gpu_memory()
            if task == "openpose":
                if resolved_controlnet is None:
                    raise FileNotFoundError("ControlNet OpenPose model folder is required.")
                self.pipe = load_openpose_pipeline(
                    resolved_path,
                    resolved_controlnet,
                    cpu_offload,
                    resolved_lora,
                    lora_scale,
                )
            elif task == "controlnet_ip_adapter":
                if resolved_controlnet is None:
                    raise FileNotFoundError("ControlNet OpenPose model folder is required.")
                if resolved_ip_adapter is None:
                    raise FileNotFoundError("IP-Adapter model folder is required.")
                self.pipe = load_controlnet_ip_adapter_pipeline(
                    resolved_path,
                    resolved_controlnet,
                    resolved_ip_adapter,
                    resolved_ip_adapter_subfolder,
                    resolved_ip_adapter_weight,
                    resolved_ip_adapter_image_encoder,
                    cpu_offload,
                    resolved_lora,
                    lora_scale,
                )
            elif task == "ip_adapter":
                if resolved_ip_adapter is None:
                    raise FileNotFoundError("IP-Adapter model folder is required.")
                self.pipe = load_ip_adapter_pipeline(
                    resolved_path,
                    resolved_ip_adapter,
                    resolved_ip_adapter_subfolder,
                    resolved_ip_adapter_weight,
                    resolved_ip_adapter_image_encoder,
                    cpu_offload,
                    resolved_lora,
                    lora_scale,
                )
            elif task == "inpaint_ip_adapter":
                if resolved_inpaint_path is None:
                    raise FileNotFoundError("SDXL inpaint model folder is required.")
                if resolved_ip_adapter is None:
                    raise FileNotFoundError("IP-Adapter model folder is required.")
                self.pipe = load_inpaint_ip_adapter_pipeline(
                    resolved_inpaint_path,
                    resolved_ip_adapter,
                    resolved_ip_adapter_subfolder,
                    resolved_ip_adapter_weight,
                    resolved_ip_adapter_image_encoder,
                    cpu_offload,
                    resolved_lora,
                    lora_scale,
                )
            else:
                self.pipe = load_pipeline(task, resolved_path, cpu_offload, resolved_lora, lora_scale)
            self.task = task
            self.model_path = resolved_path
            self.inpaint_model_path = resolved_inpaint_path
            self.cpu_offload = cpu_offload
            self.controlnet_path = resolved_controlnet
            self.ip_adapter_path = resolved_ip_adapter
            self.ip_adapter_subfolder = resolved_ip_adapter_subfolder
            self.ip_adapter_weight = resolved_ip_adapter_weight
            self.ip_adapter_image_encoder = resolved_ip_adapter_image_encoder
            self.lora_path = resolved_lora
            self.lora_scale = lora_scale
        return self.pipe


def smart_control_image(plan: SmartPlan, source_image: Image.Image) -> Image.Image:
    if plan.control is not None and plan.control.image is not None:
        control = plan.control.image.convert("RGB")
    else:
        control = make_openpose_control_image(source_image, DEFAULT_ANNOTATORS_DIR, include_hand_face=True)
    if control.size != source_image.size:
        control = control.resize(source_image.size, Image.Resampling.LANCZOS)
    return control


def dispatch_smart_generation(plan: SmartPlan, cache: PipelineCache) -> tuple[Image.Image, Path]:
    if not component_availability()["base"]:
        raise FileNotFoundError(
            f"SDXL base model is missing: {DEFAULT_TEXT2IMG_MODEL / 'model_index.json'}"
        )
    generator = make_generator(-1)
    route = plan.route

    if route in {SmartRoute.TEXT_TO_IMAGE, SmartRoute.FALLBACK_TEXT_TO_IMAGE}:
        pipe = cache.get("text2img", str(DEFAULT_TEXT2IMG_MODEL), SMART_CPU_OFFLOAD)
        with torch.inference_mode():
            output = pipe(
                prompt=plan.positive_prompt,
                negative_prompt=plan.negative_prompt,
                width=SMART_TEXT2IMG_SIZE,
                height=SMART_TEXT2IMG_SIZE,
                guidance_scale=SMART_GUIDANCE,
                num_inference_steps=SMART_STEPS,
                generator=generator,
            ).images[0]
    else:
        if plan.source is None or plan.source.image is None:
            raise ValueError("The selected route requires a source image, but no source image was detected.")
        source_image = resize_for_sdxl(
            plan.source.image.convert("RGB"), None, None, SMART_IMAGE_MAX_SIDE
        )

        if route in {SmartRoute.IMAGE_TO_IMAGE, SmartRoute.FALLBACK_IMAGE_TO_IMAGE}:
            pipe = cache.get("img2img", str(DEFAULT_IMG2IMG_MODEL), SMART_CPU_OFFLOAD)
            with torch.inference_mode():
                output = pipe(
                    prompt=plan.positive_prompt,
                    negative_prompt=plan.negative_prompt,
                    image=source_image,
                    strength=SMART_IMG2IMG_STRENGTH,
                    guidance_scale=SMART_GUIDANCE,
                    num_inference_steps=SMART_STEPS,
                    generator=generator,
                ).images[0]
        elif route == SmartRoute.INPAINT:
            if plan.mask is None or plan.mask.image is None:
                raise ValueError("Inpainting requires a detected mask image.")
            mask_image, mask_diagnostics = normalize_inpaint_mask(plan.mask.image, source_image.size)
            mask_diagnostics.update(
                {"source_size": source_image.size, "route": route.value, "model": "SDXL inpaint"}
            )
            plan.inpaint_diagnostics = mask_diagnostics
            pipe = cache.get("inpaint", str(DEFAULT_INPAINT_MODEL), SMART_CPU_OFFLOAD)
            output = call_inpaint_pipeline(
                pipe,
                image=source_image,
                mask_image=mask_image,
                prompt=plan.positive_prompt,
                negative_prompt=plan.negative_prompt,
                strength=SMART_INPAINT_STRENGTH,
                guidance_scale=SMART_INPAINT_GUIDANCE,
                steps=SMART_STEPS,
                generator=generator,
            )
        elif route == SmartRoute.OPENPOSE:
            control_image = smart_control_image(plan, source_image)
            pipe = cache.get(
                "openpose",
                str(DEFAULT_IMG2IMG_MODEL),
                SMART_CPU_OFFLOAD,
                controlnet_path=DEFAULT_CONTROLNET_OPENPOSE_MODEL,
            )
            with torch.inference_mode():
                output = pipe(
                    prompt=plan.positive_prompt,
                    negative_prompt=plan.negative_prompt,
                    image=source_image,
                    control_image=control_image,
                    strength=SMART_IMG2IMG_STRENGTH,
                    guidance_scale=SMART_GUIDANCE,
                    controlnet_conditioning_scale=SMART_CONTROL_SCALE,
                    num_inference_steps=SMART_STEPS,
                    generator=generator,
                ).images[0]
        elif route == SmartRoute.IP_ADAPTER:
            if plan.reference is None or plan.reference.image is None:
                raise ValueError("IP-Adapter requires a detected reference image.")
            pipe = cache.get(
                "ip_adapter",
                str(DEFAULT_IMG2IMG_MODEL),
                SMART_CPU_OFFLOAD,
                ip_adapter_path=DEFAULT_IP_ADAPTER_MODEL,
                ip_adapter_subfolder=DEFAULT_IP_ADAPTER_SUBFOLDER,
                ip_adapter_weight=DEFAULT_IP_ADAPTER_WEIGHT,
                ip_adapter_image_encoder=DEFAULT_IP_ADAPTER_IMAGE_ENCODER,
            )
            pipe.set_ip_adapter_scale(SMART_IP_SCALE)
            with torch.inference_mode():
                output = pipe(
                    prompt=plan.positive_prompt,
                    negative_prompt=plan.negative_prompt,
                    image=source_image,
                    ip_adapter_image=plan.reference.image.convert("RGB"),
                    strength=SMART_IMG2IMG_STRENGTH,
                    guidance_scale=SMART_GUIDANCE,
                    num_inference_steps=SMART_STEPS,
                    generator=generator,
                ).images[0]
        elif route == SmartRoute.OPENPOSE_IP_ADAPTER:
            if plan.reference is None or plan.reference.image is None:
                raise ValueError("Combined pose/reference generation requires a reference image.")
            control_image = smart_control_image(plan, source_image)
            pipe = cache.get(
                "controlnet_ip_adapter",
                str(DEFAULT_IMG2IMG_MODEL),
                SMART_CPU_OFFLOAD,
                controlnet_path=DEFAULT_CONTROLNET_OPENPOSE_MODEL,
                ip_adapter_path=DEFAULT_IP_ADAPTER_MODEL,
                ip_adapter_subfolder=DEFAULT_IP_ADAPTER_SUBFOLDER,
                ip_adapter_weight=DEFAULT_IP_ADAPTER_WEIGHT,
                ip_adapter_image_encoder=DEFAULT_IP_ADAPTER_IMAGE_ENCODER,
            )
            pipe.set_ip_adapter_scale(SMART_IP_SCALE)
            with torch.inference_mode():
                output = pipe(
                    prompt=plan.positive_prompt,
                    negative_prompt=plan.negative_prompt,
                    image=source_image,
                    control_image=control_image,
                    ip_adapter_image=plan.reference.image.convert("RGB"),
                    strength=SMART_IMG2IMG_STRENGTH,
                    guidance_scale=SMART_GUIDANCE,
                    controlnet_conditioning_scale=SMART_CONTROL_SCALE,
                    num_inference_steps=SMART_STEPS,
                    generator=generator,
                ).images[0]
        elif route == SmartRoute.INPAINT_IP_ADAPTER:
            if plan.mask is None or plan.mask.image is None:
                raise ValueError("Reference-guided inpainting requires a detected mask image.")
            if plan.reference is None or plan.reference.image is None:
                raise ValueError("Reference-guided inpainting requires a reference image.")
            mask_image, mask_diagnostics = normalize_inpaint_mask(plan.mask.image, source_image.size)
            mask_diagnostics.update(
                {"source_size": source_image.size, "route": route.value, "model": "SDXL inpaint + IP-Adapter"}
            )
            plan.inpaint_diagnostics = mask_diagnostics
            pipe = cache.get(
                "inpaint_ip_adapter",
                str(DEFAULT_IMG2IMG_MODEL),
                SMART_CPU_OFFLOAD,
                ip_adapter_path=DEFAULT_IP_ADAPTER_MODEL,
                ip_adapter_subfolder=DEFAULT_IP_ADAPTER_SUBFOLDER,
                ip_adapter_weight=DEFAULT_IP_ADAPTER_WEIGHT,
                ip_adapter_image_encoder=DEFAULT_IP_ADAPTER_IMAGE_ENCODER,
                inpaint_model_path=DEFAULT_INPAINT_MODEL,
            )
            pipe.set_ip_adapter_scale(SMART_IP_SCALE)
            output = call_inpaint_pipeline(
                pipe,
                image=source_image,
                mask_image=mask_image,
                prompt=plan.positive_prompt,
                negative_prompt=plan.negative_prompt,
                strength=SMART_INPAINT_STRENGTH,
                guidance_scale=SMART_INPAINT_GUIDANCE,
                steps=SMART_STEPS,
                generator=generator,
                ip_adapter_image=plan.reference.image,
            )
        elif route == SmartRoute.STUDIO_COMBO:
            control_image = smart_control_image(plan, source_image)
            if plan.reference is not None and plan.reference.image is not None:
                pipe = cache.get(
                    "controlnet_ip_adapter",
                    str(DEFAULT_IMG2IMG_MODEL),
                    SMART_CPU_OFFLOAD,
                    controlnet_path=DEFAULT_CONTROLNET_OPENPOSE_MODEL,
                    ip_adapter_path=DEFAULT_IP_ADAPTER_MODEL,
                    ip_adapter_subfolder=DEFAULT_IP_ADAPTER_SUBFOLDER,
                    ip_adapter_weight=DEFAULT_IP_ADAPTER_WEIGHT,
                    ip_adapter_image_encoder=DEFAULT_IP_ADAPTER_IMAGE_ENCODER,
                )
                pipe.set_ip_adapter_scale(SMART_IP_SCALE)
                with torch.inference_mode():
                    output = pipe(
                        prompt=plan.positive_prompt,
                        negative_prompt=plan.negative_prompt,
                        image=source_image,
                        control_image=control_image,
                        ip_adapter_image=plan.reference.image.convert("RGB"),
                        strength=SMART_IMG2IMG_STRENGTH,
                        guidance_scale=SMART_GUIDANCE,
                        controlnet_conditioning_scale=SMART_CONTROL_SCALE,
                        num_inference_steps=SMART_STEPS,
                        generator=generator,
                    ).images[0]
            else:
                pipe = cache.get(
                    "openpose",
                    str(DEFAULT_IMG2IMG_MODEL),
                    SMART_CPU_OFFLOAD,
                    controlnet_path=DEFAULT_CONTROLNET_OPENPOSE_MODEL,
                )
                with torch.inference_mode():
                    output = pipe(
                        prompt=plan.positive_prompt,
                        negative_prompt=plan.negative_prompt,
                        image=source_image,
                        control_image=control_image,
                        strength=SMART_IMG2IMG_STRENGTH,
                        guidance_scale=SMART_GUIDANCE,
                        controlnet_conditioning_scale=SMART_CONTROL_SCALE,
                        num_inference_steps=SMART_STEPS,
                        generator=generator,
                    ).images[0]

            if plan.mask is not None and plan.mask.image is not None:
                mask_image, mask_diagnostics = normalize_inpaint_mask(plan.mask.image, output.size)
                mask_diagnostics.update(
                    {"source_size": output.size, "route": route.value, "model": "SDXL inpaint refinement"}
                )
                plan.inpaint_diagnostics = mask_diagnostics
                if plan.reference is not None and plan.reference.image is not None:
                    pipe = cache.get(
                        "inpaint_ip_adapter",
                        str(DEFAULT_IMG2IMG_MODEL),
                        SMART_CPU_OFFLOAD,
                        ip_adapter_path=DEFAULT_IP_ADAPTER_MODEL,
                        ip_adapter_subfolder=DEFAULT_IP_ADAPTER_SUBFOLDER,
                        ip_adapter_weight=DEFAULT_IP_ADAPTER_WEIGHT,
                        ip_adapter_image_encoder=DEFAULT_IP_ADAPTER_IMAGE_ENCODER,
                        inpaint_model_path=DEFAULT_INPAINT_MODEL,
                    )
                    pipe.set_ip_adapter_scale(SMART_IP_SCALE)
                    output = call_inpaint_pipeline(
                        pipe,
                        image=output.convert("RGB"),
                        mask_image=mask_image,
                        prompt=plan.positive_prompt,
                        negative_prompt=plan.negative_prompt,
                        strength=SMART_INPAINT_STRENGTH,
                        guidance_scale=SMART_INPAINT_GUIDANCE,
                        steps=SMART_STEPS,
                        generator=generator,
                        ip_adapter_image=plan.reference.image,
                    )
                else:
                    pipe = cache.get("inpaint", str(DEFAULT_INPAINT_MODEL), SMART_CPU_OFFLOAD)
                    output = call_inpaint_pipeline(
                        pipe,
                        image=output.convert("RGB"),
                        mask_image=mask_image,
                        prompt=plan.positive_prompt,
                        negative_prompt=plan.negative_prompt,
                        strength=SMART_INPAINT_STRENGTH,
                        guidance_scale=SMART_INPAINT_GUIDANCE,
                        steps=SMART_STEPS,
                        generator=generator,
                    )
        else:
            raise RuntimeError(f"Unsupported smart route: {route.value}")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output_path = save_image(output, DEFAULT_OUTPUT_DIR / f"smart_studio_{timestamp}.png")
    clear_gpu_memory()
    return output, output_path


def render_route_explanation(plan: SmartPlan) -> str:
    role_lines = [
        f"- Image {index + 1} `{item.path.name}`: **{item.role}** "
        f"({item.role_source}, confidence {item.confidence:.2f})"
        for index, item in enumerate(plan.image_inputs)
    ] or ["- No images uploaded"]
    explanation = "\n".join(f"- {line}" for line in plan.explanation)
    sections = [
            "### Detected plan",
            f"- Task: **`{plan.route.value}`**",
            f"- Models: {', '.join(plan.models_used)}",
            f"- Controls: {', '.join(plan.controls_used)}",
            f"- Ollama used: {', '.join(plan.ollama_used) if plan.ollama_used else 'No; deterministic local fallback'}",
            f"- Fallback used: {'Yes' if plan.fallback_used else 'No'}",
            "",
            "### Image roles",
            *role_lines,
            "",
            "### Why this route",
            explanation or "- Deterministic routing rules were sufficient.",
        ]
    if plan.inpaint_diagnostics:
        sections.extend(["", format_inpaint_diagnostics(plan.inpaint_diagnostics)])
    return "\n".join(sections)


def friendly_generation_error(exc: Exception) -> str:
    message = str(exc).strip() or exc.__class__.__name__
    lowered = message.lower()
    if "out of memory" in lowered or isinstance(exc, torch.cuda.OutOfMemoryError):
        return (
            "CUDA ran out of memory. The smart defaults already use 768px and CPU offload. Stop other GPU apps, "
            "confirm Ollama released its model, restart this app if memory is fragmented, and try again."
        )
    if "libiomp5md" in lowered or "openmp" in lowered:
        return (
            "An OpenMP runtime conflict was detected. Do not set KMP_DUPLICATE_LIB_OK and do not delete DLLs. "
            "Diagnose the Conda environment so only one compatible OpenMP runtime is loaded."
        )
    if "cuda" in lowered and ("not available" in lowered or "cpu-only" in lowered):
        return "CUDA is unavailable or CPU-only PyTorch is installed. Verify the NVIDIA driver and CUDA-enabled PyTorch build."
    if "ip-adapter" in lowered or "image encoder" in lowered:
        return f"IP-Adapter could not load. Verify the exact SDXL adapter/image-encoder pairing in the status panel. Details: {message}"
    if "openpose" in lowered or "controlnet" in lowered:
        return f"OpenPose control could not load. Verify ControlNet and all annotator files. Details: {message}"
    if "model folder" in lowered or "model_index.json" in lowered:
        return f"A required local model is missing or incomplete. Use the status panel for the exact path. Details: {message}"
    return message


def run_ui(args: argparse.Namespace) -> None:
    try:
        import gradio as gr
    except ImportError as exc:
        raise RuntimeError("Gradio is not installed. Run the README install commands first.") from exc

    cache = PipelineCache()
    initial_status, initial_diagnostics = render_system_status(deep=False)

    def generate_smart(
        user_prompt: str,
        uploaded_files: Any,
        progress: Any = gr.Progress(),
    ) -> tuple[Image.Image | None, str, str, str, str, str]:
        if not str(user_prompt or "").strip() and not uploaded_files:
            return None, "", "", "", DEFAULT_NEGATIVE_PROMPT, "- Enter a request or attach at least one image."
        try:
            progress(0.05, desc="Inspecting images and local models")
            plan, ollama_status = build_smart_plan(str(user_prompt or ""), uploaded_files)
            progress(0.35, desc=f"Planned {plan.route.value}")
            output, output_path = dispatch_smart_generation(plan, cache)
            progress(1.0, desc="Saved locally")
            diagnostics = [f"Generation completed and saved to `{output_path}`."]
            if plan.inpaint_diagnostics:
                diagnostics.append(
                    "Inpaint mask: "
                    f"{plan.inpaint_diagnostics.get('mask_edit_coverage_percent')}% white/edit pixels, "
                    f"mode {plan.inpaint_diagnostics.get('mask_mode_after')}, "
                    f"thresholded={'yes' if plan.inpaint_diagnostics.get('mask_thresholded') else 'no'}, "
                    "inverted=no."
                )
            if not ollama_status.get("running"):
                diagnostics.append("Ollama was unavailable; deterministic local routing was used.")
            elif not plan.ollama_used:
                diagnostics.append("Ollama returned no valid usable JSON; deterministic local routing was used.")
            return (
                output,
                str(output_path),
                render_route_explanation(plan),
                plan.positive_prompt,
                plan.negative_prompt,
                "\n\n".join(f"- {item}" for item in diagnostics),
            )
        except Exception as exc:
            clear_gpu_memory()
            return None, "", "### Generation failed", "", DEFAULT_NEGATIVE_PROMPT, f"- {friendly_generation_error(exc)}"

    def refresh_status(deep: bool = False) -> tuple[str, str]:
        try:
            return render_system_status(deep=deep)
        except Exception as exc:
            return initial_status, f"- Status check failed: {friendly_generation_error(exc)}"

    css = """
    .gradio-container { max-width: 1380px !important; margin: 0 auto !important; }
    #smart-title { margin-bottom: 0.25rem; }
    #smart-prompt textarea { min-height: 118px; }
    #smart-output { min-height: 460px; }
    #generate-button { min-height: 48px; }
    """
    with gr.Blocks(title="Offline SDXL Smart Studio", css=css) as demo:
        gr.Markdown("# Offline SDXL Smart Studio", elem_id="smart-title")
        gr.Markdown(
            "Describe what you want. Optionally attach source, mask, pose, or reference images. "
            "The app will choose the best local workflow automatically."
        )
        user_prompt = gr.Textbox(
            label="What do you want to create or change?",
            lines=4,
            max_lines=8,
            autofocus=True,
            elem_id="smart-prompt",
            placeholder=(
                "Generate a cinematic futuristic city at sunset\n"
                "Edit this image into a fantasy warrior poster but keep the pose\n"
                "Change only the masked area into a yellow jacket\n"
                "Use the second image as reference and preserve the first image pose"
            ),
        )
        uploads = gr.File(
            label="Optional images",
            file_count="multiple",
            file_types=["image"],
            type="filepath",
            height=180,
        )
        generate_button = gr.Button("Generate", variant="primary", elem_id="generate-button")

        with gr.Row():
            output_image = gr.Image(
                type="pil",
                label="Generated image",
                elem_id="smart-output",
                buttons=["download", "fullscreen"],
            )
            with gr.Column():
                saved_path = gr.Textbox(label="Saved output path", interactive=False)
                route_explanation = gr.Markdown("Plan details appear here after generation.")

        with gr.Row():
            enhanced_prompt = gr.Textbox(label="Enhanced SDXL prompt", lines=5, interactive=False)
            negative_prompt = gr.Textbox(
                label="Negative prompt",
                value=DEFAULT_NEGATIVE_PROMPT,
                lines=5,
                interactive=False,
            )

        gr.Markdown("## Diagnostics")
        diagnostics = gr.Markdown(initial_diagnostics)
        gr.Markdown("## Model and system status")
        with gr.Row():
            refresh_button = gr.Button("Refresh status", size="sm")
            deep_button = gr.Button("Run deep validation", size="sm")
        status_panel = gr.Markdown(initial_status)

        generation_outputs = [
            output_image,
            saved_path,
            route_explanation,
            enhanced_prompt,
            negative_prompt,
            diagnostics,
        ]
        generate_event = generate_button.click(
            generate_smart,
            inputs=[user_prompt, uploads],
            outputs=generation_outputs,
            concurrency_limit=1,
        )
        user_prompt.submit(
            generate_smart,
            inputs=[user_prompt, uploads],
            outputs=generation_outputs,
            concurrency_limit=1,
        )
        refresh_button.click(lambda: refresh_status(False), outputs=[status_panel, diagnostics])
        deep_button.click(lambda: refresh_status(True), outputs=[status_panel, diagnostics])

    demo.queue(default_concurrency_limit=1)
    demo.launch(
        server_name=args.host,
        server_port=args.port,
        inbrowser=not args.no_browser,
        share=False,
    )


def run_legacy_ui(args: argparse.Namespace) -> None:
    try:
        import gradio as gr
    except ImportError as exc:
        raise RuntimeError("Gradio is not installed. Run the README install commands first.") from exc

    cache = PipelineCache()

    def get_cached_pipeline(
        task: str,
        model_path: str,
        cpu_offload: str,
        lora_enabled: bool,
        lora_path: str | Path | None,
        lora_scale: float,
        controlnet_path: str | Path | None = None,
        ip_adapter_path: str | Path | None = None,
        ip_adapter_subfolder: str = DEFAULT_IP_ADAPTER_SUBFOLDER,
        ip_adapter_weight: str = DEFAULT_IP_ADAPTER_WEIGHT,
        ip_adapter_image_encoder: str = DEFAULT_IP_ADAPTER_IMAGE_ENCODER,
        inpaint_model_path: str | Path | None = None,
    ) -> Any:
        try:
            return cache.get(
                task=task,
                model_path=model_path,
                cpu_offload=cpu_offload,
                lora_path=lora_path_from_ui(lora_enabled, lora_path),
                lora_scale=lora_scale,
                controlnet_path=controlnet_path,
                ip_adapter_path=ip_adapter_path,
                ip_adapter_subfolder=ip_adapter_subfolder,
                ip_adapter_weight=ip_adapter_weight,
                ip_adapter_image_encoder=ip_adapter_image_encoder,
                inpaint_model_path=inpaint_model_path,
            )
        except (FileNotFoundError, RuntimeError, ValueError) as exc:
            raise gr.Error(str(exc)) from exc

    def ui_text2img(
        prompt: str,
        negative_prompt: str,
        guidance_scale: float,
        steps: int,
        seed: int,
        width: int,
        height: int,
        model_path: str,
        cpu_offload: str,
        lora_enabled: bool,
        lora_path: str,
        lora_scale: float,
    ) -> Image.Image:
        pipe = get_cached_pipeline("text2img", model_path, cpu_offload, lora_enabled, lora_path, lora_scale)
        with torch.inference_mode():
            return pipe(
                prompt=prompt,
                negative_prompt=negative_prompt or None,
                width=round_to_multiple(int(width or 1024)),
                height=round_to_multiple(int(height or 1024)),
                guidance_scale=guidance_scale,
                num_inference_steps=steps,
                generator=make_generator(seed),
            ).images[0]

    def ui_img2img(
        input_image: Image.Image,
        prompt: str,
        negative_prompt: str,
        strength: float,
        guidance_scale: float,
        steps: int,
        seed: int,
        width: int,
        height: int,
        model_path: str,
        cpu_offload: str,
        lora_enabled: bool,
        lora_path: str,
        lora_scale: float,
    ) -> Image.Image:
        if input_image is None:
            raise gr.Error("Upload an input image.")
        pipe = get_cached_pipeline("img2img", model_path, cpu_offload, lora_enabled, lora_path, lora_scale)
        working_image = resize_for_sdxl(
            input_image.convert("RGB"),
            width or None,
            height or None,
            args.max_side,
        )
        with torch.inference_mode():
            return pipe(
                prompt=prompt,
                negative_prompt=negative_prompt or None,
                image=working_image,
                strength=strength,
                guidance_scale=guidance_scale,
                num_inference_steps=steps,
                generator=make_generator(seed),
            ).images[0]

    def ui_inpaint(
        editor_value: Any,
        uploaded_mask: Image.Image,
        prompt: str,
        negative_prompt: str,
        strength: float,
        guidance_scale: float,
        steps: int,
        seed: int,
        width: int,
        height: int,
        max_side: int,
        model_path: str,
        cpu_offload: str,
        lora_enabled: bool,
        lora_path: str,
        lora_scale: float,
    ) -> Image.Image:
        try:
            working_image, working_mask = resolve_inpaint_inputs(
                editor_value,
                uploaded_mask,
                width or None,
                height or None,
                int(max_side or 768),
            )
        except ValueError as exc:
            raise gr.Error(str(exc)) from exc
        pipe = get_cached_pipeline("inpaint", model_path, cpu_offload, lora_enabled, lora_path, lora_scale)
        return call_inpaint_pipeline(
            pipe,
            image=working_image.convert("RGB"),
            mask_image=working_mask,
            prompt=prompt,
            negative_prompt=negative_prompt,
            strength=strength,
            guidance_scale=guidance_scale,
            steps=steps,
            generator=make_generator(seed),
        )

    def ui_openpose(
        input_image: Image.Image,
        uploaded_control_image: Image.Image,
        prompt: str,
        negative_prompt: str,
        strength: float,
        guidance_scale: float,
        control_scale: float,
        steps: int,
        seed: int,
        width: int,
        height: int,
        max_side: int,
        auto_pose: bool,
        hand_face: bool,
        model_path: str,
        controlnet_path: str,
        annotators_path: str,
        cpu_offload: str,
        lora_enabled: bool,
        lora_path: str,
        lora_scale: float,
    ) -> tuple[Image.Image, Image.Image]:
        if input_image is None:
            raise gr.Error("Upload an input image.")

        working_image = resize_for_sdxl(
            input_image.convert("RGB"),
            width or None,
            height or None,
            int(max_side or 768),
        )
        if auto_pose:
            try:
                control_image = make_openpose_control_image(working_image, annotators_path, hand_face)
            except (FileNotFoundError, RuntimeError, ValueError) as exc:
                raise gr.Error(str(exc)) from exc
        elif uploaded_control_image is not None:
            control_image = uploaded_control_image.convert("RGB")
        else:
            raise gr.Error("Enable auto pose extraction or upload a precomputed OpenPose control image.")

        if control_image.size != working_image.size:
            control_image = control_image.resize(working_image.size, Image.Resampling.LANCZOS)

        pipe = get_cached_pipeline(
            "openpose",
            model_path,
            cpu_offload,
            lora_enabled,
            lora_path,
            lora_scale,
            controlnet_path,
        )
        with torch.inference_mode():
            output = pipe(
                prompt=prompt,
                negative_prompt=negative_prompt or None,
                image=working_image,
                control_image=control_image,
                strength=strength,
                guidance_scale=guidance_scale,
                controlnet_conditioning_scale=control_scale,
                num_inference_steps=steps,
                generator=make_generator(seed),
            ).images[0]
        return output, control_image

    def ui_ip_adapter(
        input_image: Image.Image,
        reference_image: Image.Image,
        prompt: str,
        negative_prompt: str,
        strength: float,
        guidance_scale: float,
        ip_scale: float,
        steps: int,
        seed: int,
        width: int,
        height: int,
        max_side: int,
        model_path: str,
        ip_adapter_path: str,
        ip_adapter_subfolder: str,
        ip_adapter_weight: str,
        ip_adapter_image_encoder: str,
        cpu_offload: str,
        lora_enabled: bool,
        lora_path: str,
        lora_scale: float,
    ) -> Image.Image:
        if input_image is None:
            raise gr.Error("Upload an input image.")
        if reference_image is None:
            raise gr.Error("Upload an IP-Adapter reference image.")

        working_image = resize_for_sdxl(
            input_image.convert("RGB"),
            width or None,
            height or None,
            int(max_side or 768),
        )
        pipe = get_cached_pipeline(
            "ip_adapter",
            model_path,
            cpu_offload,
            lora_enabled,
            lora_path,
            lora_scale,
            ip_adapter_path=ip_adapter_path,
            ip_adapter_subfolder=ip_adapter_subfolder,
            ip_adapter_weight=ip_adapter_weight,
            ip_adapter_image_encoder=ip_adapter_image_encoder,
        )
        pipe.set_ip_adapter_scale(float(ip_scale))
        with torch.inference_mode():
            return pipe(
                prompt=prompt,
                negative_prompt=negative_prompt or None,
                image=working_image,
                ip_adapter_image=reference_image.convert("RGB"),
                strength=strength,
                guidance_scale=guidance_scale,
                num_inference_steps=steps,
                generator=make_generator(seed),
            ).images[0]

    def ui_studio(
        editor_value: Any,
        uploaded_mask: Image.Image,
        reference_image: Image.Image,
        instruction: str,
        source_description: str,
        reference_description: str,
        negative_prompt: str,
        use_openpose: bool,
        use_reference: bool,
        refine_mask: bool,
        hand_face: bool,
        strength: float,
        guidance_scale: float,
        ip_scale: float,
        control_scale: float,
        inpaint_strength: float,
        steps: int,
        seed: int,
        width: int,
        height: int,
        max_side: int,
        model_path: str,
        inpaint_model_path: str,
        controlnet_path: str,
        annotators_path: str,
        ip_adapter_path: str,
        ip_adapter_subfolder: str,
        ip_adapter_weight: str,
        ip_adapter_image_encoder: str,
        cpu_offload: str,
        lora_enabled: bool,
        lora_path: str,
        lora_scale: float,
    ) -> tuple[Image.Image, Image.Image | None, str]:
        input_image = image_from_editor(editor_value)
        if input_image is None:
            raise gr.Error("Upload an input image.")

        prompt = compose_studio_prompt(instruction, source_description, reference_description)
        working_image = resize_for_sdxl(
            input_image.convert("RGB"),
            width or None,
            height or None,
            int(max_side or 768),
        )
        active_reference = reference_image.convert("RGB") if use_reference and reference_image is not None else None
        control_image = None

        if use_reference and active_reference is None:
            raise gr.Error("Upload a reference image or turn off Use reference.")

        if use_openpose:
            try:
                control_image = make_openpose_control_image(working_image, annotators_path, hand_face)
            except (FileNotFoundError, RuntimeError, ValueError) as exc:
                raise gr.Error(str(exc)) from exc
            if control_image.size != working_image.size:
                control_image = control_image.resize(working_image.size, Image.Resampling.LANCZOS)

        if use_openpose and active_reference is not None:
            pipe = get_cached_pipeline(
                "controlnet_ip_adapter",
                model_path,
                cpu_offload,
                lora_enabled,
                lora_path,
                lora_scale,
                controlnet_path=controlnet_path,
                ip_adapter_path=ip_adapter_path,
                ip_adapter_subfolder=ip_adapter_subfolder,
                ip_adapter_weight=ip_adapter_weight,
                ip_adapter_image_encoder=ip_adapter_image_encoder,
            )
            pipe.set_ip_adapter_scale(float(ip_scale))
            with torch.inference_mode():
                output = pipe(
                    prompt=prompt,
                    negative_prompt=negative_prompt or None,
                    image=working_image,
                    control_image=control_image,
                    ip_adapter_image=active_reference,
                    strength=strength,
                    guidance_scale=guidance_scale,
                    controlnet_conditioning_scale=control_scale,
                    num_inference_steps=steps,
                    generator=make_generator(seed),
                ).images[0]
        elif use_openpose:
            pipe = get_cached_pipeline(
                "openpose",
                model_path,
                cpu_offload,
                lora_enabled,
                lora_path,
                lora_scale,
                controlnet_path,
            )
            with torch.inference_mode():
                output = pipe(
                    prompt=prompt,
                    negative_prompt=negative_prompt or None,
                    image=working_image,
                    control_image=control_image,
                    strength=strength,
                    guidance_scale=guidance_scale,
                    controlnet_conditioning_scale=control_scale,
                    num_inference_steps=steps,
                    generator=make_generator(seed),
                ).images[0]
        elif active_reference is not None:
            pipe = get_cached_pipeline(
                "ip_adapter",
                model_path,
                cpu_offload,
                lora_enabled,
                lora_path,
                lora_scale,
                ip_adapter_path=ip_adapter_path,
                ip_adapter_subfolder=ip_adapter_subfolder,
                ip_adapter_weight=ip_adapter_weight,
                ip_adapter_image_encoder=ip_adapter_image_encoder,
            )
            pipe.set_ip_adapter_scale(float(ip_scale))
            with torch.inference_mode():
                output = pipe(
                    prompt=prompt,
                    negative_prompt=negative_prompt or None,
                    image=working_image,
                    ip_adapter_image=active_reference,
                    strength=strength,
                    guidance_scale=guidance_scale,
                    num_inference_steps=steps,
                    generator=make_generator(seed),
                ).images[0]
        else:
            pipe = get_cached_pipeline("img2img", model_path, cpu_offload, lora_enabled, lora_path, lora_scale)
            with torch.inference_mode():
                output = pipe(
                    prompt=prompt,
                    negative_prompt=negative_prompt or None,
                    image=working_image,
                    strength=strength,
                    guidance_scale=guidance_scale,
                    num_inference_steps=steps,
                    generator=make_generator(seed),
                ).images[0]

        mask_image = uploaded_mask if uploaded_mask is not None else mask_from_editor(editor_value)
        if refine_mask and mask_image is not None:
            working_mask, _ = normalize_inpaint_mask(mask_image, output.size)
            if active_reference is not None:
                refine_pipe = get_cached_pipeline(
                    "inpaint_ip_adapter",
                    model_path,
                    cpu_offload,
                    lora_enabled,
                    lora_path,
                    lora_scale,
                    ip_adapter_path=ip_adapter_path,
                    ip_adapter_subfolder=ip_adapter_subfolder,
                    ip_adapter_weight=ip_adapter_weight,
                    ip_adapter_image_encoder=ip_adapter_image_encoder,
                    inpaint_model_path=inpaint_model_path,
                )
                refine_pipe.set_ip_adapter_scale(float(ip_scale))
                output = call_inpaint_pipeline(
                    refine_pipe,
                    image=output.convert("RGB"),
                    mask_image=working_mask,
                    prompt=prompt,
                    negative_prompt=negative_prompt,
                    strength=inpaint_strength,
                    guidance_scale=guidance_scale,
                    steps=steps,
                    generator=make_generator(seed),
                    ip_adapter_image=active_reference,
                )
            else:
                refine_pipe = get_cached_pipeline(
                    "inpaint",
                    inpaint_model_path,
                    cpu_offload,
                    lora_enabled,
                    lora_path,
                    lora_scale,
                )
                output = call_inpaint_pipeline(
                    refine_pipe,
                    image=output.convert("RGB"),
                    mask_image=working_mask,
                    prompt=prompt,
                    negative_prompt=negative_prompt,
                    strength=inpaint_strength,
                    guidance_scale=guidance_scale,
                    steps=steps,
                    generator=make_generator(seed),
                )

        return output, control_image, prompt

    def common_controls(default_model: Path) -> list[Any]:
        return [
            gr.Textbox(value=str(default_model), label="Local model folder"),
            gr.Radio(
                choices=["auto", "always", "never"],
                value=args.cpu_offload,
                label="CPU offload",
            ),
        ]

    def lora_controls() -> list[Any]:
        return [
            gr.Checkbox(value=False, label="Enable LoRA"),
            gr.Textbox(value=default_existing_lora_dir(), label="Local LoRA file/folder"),
            gr.Slider(0.0, 2.0, value=0.8, step=0.05, label="LoRA strength"),
        ]

    with gr.Blocks(title="Offline SDXL Text2Img + Img2Img + Inpainting + ControlNet + IP-Adapter") as demo:
        gr.Markdown("# Offline SDXL Text2Img + Img2Img + Inpainting + ControlNet + IP-Adapter")
        with gr.Tab("Studio"):
            with gr.Row():
                studio_editor = gr.ImageEditor(
                    type="pil",
                    image_mode="RGBA",
                    label="Input image + optional mask",
                    brush=gr.Brush(colors=["#ffffff"], default_color="#ffffff", color_mode="fixed"),
                )
                studio_reference = gr.Image(type="pil", label="Reference image")
            with gr.Row():
                studio_output = gr.Image(type="pil", label="Output")
                studio_pose_preview = gr.Image(type="pil", label="Pose preview")
            studio_instruction = gr.Textbox(label="What you want", lines=3)
            with gr.Row():
                studio_source_description = gr.Textbox(label="Input image description", lines=2)
                studio_reference_description = gr.Textbox(label="Reference image description", lines=2)
            studio_negative = gr.Textbox(label="Negative prompt", lines=2)
            studio_prompt_preview = gr.Textbox(label="Composed prompt", lines=3, interactive=False)
            with gr.Row():
                studio_openpose = gr.Checkbox(value=True, label="Use OpenPose")
                studio_use_reference = gr.Checkbox(value=True, label="Use reference")
                studio_refine_mask = gr.Checkbox(value=True, label="Refine mask")
                studio_hand_face = gr.Checkbox(value=True, label="Include hands/face")
            with gr.Row():
                studio_strength = gr.Slider(0.05, 1.0, value=0.6, step=0.01, label="Image strength")
                studio_guidance = gr.Slider(1.0, 15.0, value=6.5, step=0.1, label="Guidance")
                studio_ip_scale = gr.Slider(0.0, 1.5, value=0.55, step=0.05, label="Reference strength")
                studio_control_scale = gr.Slider(0.0, 2.0, value=0.75, step=0.05, label="Pose strength")
            with gr.Row():
                studio_inpaint_strength = gr.Slider(0.05, 1.0, value=0.85, step=0.01, label="Mask strength")
                studio_steps = gr.Slider(1, 80, value=35, step=1, label="Steps")
                studio_seed = gr.Number(value=-1, precision=0, label="Seed (-1 random)")
            with gr.Row():
                studio_width = gr.Number(value=0, precision=0, label="Width (0 auto)")
                studio_height = gr.Number(value=0, precision=0, label="Height (0 auto)")
                studio_max_side = gr.Number(value=768, precision=0, label="Max side")
            studio_mask = gr.Image(type="pil", image_mode="L", label="Optional mask upload")
            studio_model, studio_offload = common_controls(DEFAULT_IMG2IMG_MODEL)
            studio_inpaint_model = gr.Textbox(value=str(DEFAULT_INPAINT_MODEL), label="Local inpaint model folder")
            studio_controlnet_model = gr.Textbox(
                value=str(DEFAULT_CONTROLNET_OPENPOSE_MODEL),
                label="Local ControlNet OpenPose folder",
            )
            studio_annotators = gr.Textbox(value=str(DEFAULT_ANNOTATORS_DIR), label="Local OpenPose annotators folder")
            studio_ip_adapter_model = gr.Textbox(value=str(DEFAULT_IP_ADAPTER_MODEL), label="Local IP-Adapter folder")
            with gr.Row():
                studio_ip_adapter_subfolder = gr.Textbox(
                    value=DEFAULT_IP_ADAPTER_SUBFOLDER,
                    label="IP-Adapter subfolder",
                )
                studio_ip_adapter_weight = gr.Textbox(
                    value=DEFAULT_IP_ADAPTER_WEIGHT,
                    label="IP-Adapter weight",
                )
                studio_ip_adapter_image_encoder = gr.Textbox(
                    value=DEFAULT_IP_ADAPTER_IMAGE_ENCODER,
                    label="Image encoder folder",
                )
            studio_lora_enabled, studio_lora, studio_lora_scale = lora_controls()
            studio_button = gr.Button("Generate", variant="primary")
            studio_button.click(
                ui_studio,
                inputs=[
                    studio_editor,
                    studio_mask,
                    studio_reference,
                    studio_instruction,
                    studio_source_description,
                    studio_reference_description,
                    studio_negative,
                    studio_openpose,
                    studio_use_reference,
                    studio_refine_mask,
                    studio_hand_face,
                    studio_strength,
                    studio_guidance,
                    studio_ip_scale,
                    studio_control_scale,
                    studio_inpaint_strength,
                    studio_steps,
                    studio_seed,
                    studio_width,
                    studio_height,
                    studio_max_side,
                    studio_model,
                    studio_inpaint_model,
                    studio_controlnet_model,
                    studio_annotators,
                    studio_ip_adapter_model,
                    studio_ip_adapter_subfolder,
                    studio_ip_adapter_weight,
                    studio_ip_adapter_image_encoder,
                    studio_offload,
                    studio_lora_enabled,
                    studio_lora,
                    studio_lora_scale,
                ],
                outputs=[studio_output, studio_pose_preview, studio_prompt_preview],
            )

        with gr.Tab("Text2Img"):
            text_output = gr.Image(type="pil", label="Output")
            text_prompt = gr.Textbox(label="Prompt", lines=3)
            text_negative = gr.Textbox(label="Negative prompt", lines=2)
            with gr.Row():
                text_guidance = gr.Slider(1.0, 15.0, value=7.0, step=0.1, label="Guidance")
                text_steps = gr.Slider(1, 80, value=35, step=1, label="Steps")
                text_seed = gr.Number(value=-1, precision=0, label="Seed (-1 random)")
            with gr.Row():
                text_width = gr.Number(value=1024, precision=0, label="Width")
                text_height = gr.Number(value=1024, precision=0, label="Height")
            text_model, text_offload = common_controls(DEFAULT_TEXT2IMG_MODEL)
            text_lora_enabled, text_lora, text_lora_scale = lora_controls()
            text_button = gr.Button("Generate", variant="primary")
            text_button.click(
                ui_text2img,
                inputs=[
                    text_prompt,
                    text_negative,
                    text_guidance,
                    text_steps,
                    text_seed,
                    text_width,
                    text_height,
                    text_model,
                    text_offload,
                    text_lora_enabled,
                    text_lora,
                    text_lora_scale,
                ],
                outputs=text_output,
            )

        with gr.Tab("Img2Img"):
            with gr.Row():
                img_input = gr.Image(type="pil", label="Input image")
                img_output = gr.Image(type="pil", label="Output")
            img_prompt = gr.Textbox(label="Prompt", lines=3)
            img_negative = gr.Textbox(label="Negative prompt", lines=2)
            with gr.Row():
                img_strength = gr.Slider(0.05, 1.0, value=0.45, step=0.01, label="Strength")
                img_guidance = gr.Slider(1.0, 15.0, value=7.0, step=0.1, label="Guidance")
                img_steps = gr.Slider(1, 80, value=30, step=1, label="Steps")
                img_seed = gr.Number(value=-1, precision=0, label="Seed (-1 random)")
            with gr.Row():
                img_width = gr.Number(value=0, precision=0, label="Width (0 auto)")
                img_height = gr.Number(value=0, precision=0, label="Height (0 auto)")
            img_model, img_offload = common_controls(DEFAULT_IMG2IMG_MODEL)
            img_lora_enabled, img_lora, img_lora_scale = lora_controls()
            img_button = gr.Button("Generate", variant="primary")
            img_button.click(
                ui_img2img,
                inputs=[
                    img_input,
                    img_prompt,
                    img_negative,
                    img_strength,
                    img_guidance,
                    img_steps,
                    img_seed,
                    img_width,
                    img_height,
                    img_model,
                    img_offload,
                    img_lora_enabled,
                    img_lora,
                    img_lora_scale,
                ],
                outputs=img_output,
            )

        with gr.Tab("Inpaint"):
            with gr.Row():
                paint_editor = gr.ImageEditor(
                    type="pil",
                    image_mode="RGBA",
                    label="Input image + drawn mask",
                    brush=gr.Brush(colors=["#ffffff"], default_color="#ffffff", color_mode="fixed"),
                )
                paint_mask = gr.Image(type="pil", image_mode="L", label="Optional mask upload")
                paint_output = gr.Image(type="pil", label="Output")
            paint_prompt = gr.Textbox(label="Prompt", lines=3)
            paint_negative = gr.Textbox(label="Negative prompt", lines=2)
            with gr.Row():
                paint_strength = gr.Slider(0.05, 1.0, value=0.85, step=0.01, label="Strength")
                paint_guidance = gr.Slider(1.0, 15.0, value=7.0, step=0.1, label="Guidance")
                paint_steps = gr.Slider(1, 80, value=35, step=1, label="Steps")
                paint_seed = gr.Number(value=-1, precision=0, label="Seed (-1 random)")
            with gr.Row():
                paint_width = gr.Number(value=0, precision=0, label="Width (0 auto)")
                paint_height = gr.Number(value=0, precision=0, label="Height (0 auto)")
                paint_max_side = gr.Number(value=768, precision=0, label="Max side")
            paint_model, paint_offload = common_controls(DEFAULT_INPAINT_MODEL)
            paint_lora_enabled, paint_lora, paint_lora_scale = lora_controls()
            paint_button = gr.Button("Generate", variant="primary")
            paint_button.click(
                ui_inpaint,
                inputs=[
                    paint_editor,
                    paint_mask,
                    paint_prompt,
                    paint_negative,
                    paint_strength,
                    paint_guidance,
                    paint_steps,
                    paint_seed,
                    paint_width,
                    paint_height,
                    paint_max_side,
                    paint_model,
                    paint_offload,
                    paint_lora_enabled,
                    paint_lora,
                    paint_lora_scale,
                ],
                outputs=paint_output,
            )

        with gr.Tab("OpenPose"):
            with gr.Row():
                pose_input = gr.Image(type="pil", label="Input image")
                pose_control_upload = gr.Image(type="pil", label="Optional OpenPose control image")
            with gr.Row():
                pose_output = gr.Image(type="pil", label="Output")
                pose_preview = gr.Image(type="pil", label="Pose preview")
            pose_prompt = gr.Textbox(label="Prompt", lines=3)
            pose_negative = gr.Textbox(label="Negative prompt", lines=2)
            with gr.Row():
                pose_strength = gr.Slider(0.05, 1.0, value=0.65, step=0.01, label="Strength")
                pose_guidance = gr.Slider(1.0, 15.0, value=6.5, step=0.1, label="Guidance")
                pose_control_scale = gr.Slider(0.0, 2.0, value=0.75, step=0.05, label="Pose strength")
                pose_steps = gr.Slider(1, 80, value=35, step=1, label="Steps")
                pose_seed = gr.Number(value=-1, precision=0, label="Seed (-1 random)")
            with gr.Row():
                pose_width = gr.Number(value=0, precision=0, label="Width (0 auto)")
                pose_height = gr.Number(value=0, precision=0, label="Height (0 auto)")
                pose_max_side = gr.Number(value=768, precision=0, label="Max side")
            with gr.Row():
                pose_auto = gr.Checkbox(value=True, label="Auto extract OpenPose")
                pose_hand_face = gr.Checkbox(value=True, label="Include hands/face")
            pose_model, pose_offload = common_controls(DEFAULT_IMG2IMG_MODEL)
            pose_controlnet_model = gr.Textbox(
                value=str(DEFAULT_CONTROLNET_OPENPOSE_MODEL),
                label="Local ControlNet OpenPose folder",
            )
            pose_annotators = gr.Textbox(value=str(DEFAULT_ANNOTATORS_DIR), label="Local OpenPose annotators folder")
            pose_lora_enabled, pose_lora, pose_lora_scale = lora_controls()
            pose_button = gr.Button("Generate", variant="primary")
            pose_button.click(
                ui_openpose,
                inputs=[
                    pose_input,
                    pose_control_upload,
                    pose_prompt,
                    pose_negative,
                    pose_strength,
                    pose_guidance,
                    pose_control_scale,
                    pose_steps,
                    pose_seed,
                    pose_width,
                    pose_height,
                    pose_max_side,
                    pose_auto,
                    pose_hand_face,
                    pose_model,
                    pose_controlnet_model,
                    pose_annotators,
                    pose_offload,
                    pose_lora_enabled,
                    pose_lora,
                    pose_lora_scale,
                ],
                outputs=[pose_output, pose_preview],
            )

        with gr.Tab("IP-Adapter"):
            with gr.Row():
                ip_input = gr.Image(type="pil", label="Input image")
                ip_reference = gr.Image(type="pil", label="Reference image")
                ip_output = gr.Image(type="pil", label="Output")
            ip_prompt = gr.Textbox(label="Prompt", lines=3)
            ip_negative = gr.Textbox(label="Negative prompt", lines=2)
            with gr.Row():
                ip_strength = gr.Slider(0.05, 1.0, value=0.55, step=0.01, label="Strength")
                ip_guidance = gr.Slider(1.0, 15.0, value=6.5, step=0.1, label="Guidance")
                ip_scale = gr.Slider(0.0, 1.5, value=0.55, step=0.05, label="Reference strength")
                ip_steps = gr.Slider(1, 80, value=35, step=1, label="Steps")
                ip_seed = gr.Number(value=-1, precision=0, label="Seed (-1 random)")
            with gr.Row():
                ip_width = gr.Number(value=0, precision=0, label="Width (0 auto)")
                ip_height = gr.Number(value=0, precision=0, label="Height (0 auto)")
                ip_max_side = gr.Number(value=768, precision=0, label="Max side")
            ip_model, ip_offload = common_controls(DEFAULT_IMG2IMG_MODEL)
            ip_adapter_model = gr.Textbox(value=str(DEFAULT_IP_ADAPTER_MODEL), label="Local IP-Adapter folder")
            with gr.Row():
                ip_adapter_subfolder = gr.Textbox(value=DEFAULT_IP_ADAPTER_SUBFOLDER, label="IP-Adapter subfolder")
                ip_adapter_weight = gr.Textbox(value=DEFAULT_IP_ADAPTER_WEIGHT, label="IP-Adapter weight")
                ip_adapter_image_encoder = gr.Textbox(
                    value=DEFAULT_IP_ADAPTER_IMAGE_ENCODER,
                    label="Image encoder folder",
                )
            ip_lora_enabled, ip_lora, ip_lora_scale = lora_controls()
            ip_button = gr.Button("Generate", variant="primary")
            ip_button.click(
                ui_ip_adapter,
                inputs=[
                    ip_input,
                    ip_reference,
                    ip_prompt,
                    ip_negative,
                    ip_strength,
                    ip_guidance,
                    ip_scale,
                    ip_steps,
                    ip_seed,
                    ip_width,
                    ip_height,
                    ip_max_side,
                    ip_model,
                    ip_adapter_model,
                    ip_adapter_subfolder,
                    ip_adapter_weight,
                    ip_adapter_image_encoder,
                    ip_offload,
                    ip_lora_enabled,
                    ip_lora,
                    ip_lora_scale,
                ],
                outputs=ip_output,
            )

    demo.queue()
    demo.launch(
        server_name=args.host,
        server_port=args.port,
        inbrowser=not args.no_browser,
        share=False,
    )


def add_generation_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--prompt", required=True, help="Text prompt.")
    parser.add_argument("--negative-prompt", default="", help="Optional negative prompt.")
    parser.add_argument("--image", type=Path, required=True, help="Input image path.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_DIR / "result.png")
    parser.add_argument("--strength", type=float, default=0.45)
    parser.add_argument("--guidance-scale", type=float, default=7.0)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--seed", type=int, default=-1)
    parser.add_argument("--width", type=int, default=None)
    parser.add_argument("--height", type=int, default=None)
    parser.add_argument("--max-side", type=int, default=1024)
    parser.add_argument(
        "--cpu-offload",
        choices=["auto", "always", "never"],
        default="auto",
        help="auto enables CPU offload on GPUs with 10 GB VRAM or less.",
    )
    add_lora_args(parser)


def add_text2img_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--prompt", required=True, help="Text prompt.")
    parser.add_argument("--negative-prompt", default="", help="Optional negative prompt.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_DIR / "text2img.png")
    parser.add_argument("--guidance-scale", type=float, default=7.0)
    parser.add_argument("--steps", type=int, default=35)
    parser.add_argument("--seed", type=int, default=-1)
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--height", type=int, default=1024)
    parser.add_argument(
        "--cpu-offload",
        choices=["auto", "always", "never"],
        default="auto",
        help="auto enables CPU offload on GPUs with 10 GB VRAM or less.",
    )
    add_lora_args(parser)


def add_lora_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--lora-path",
        default="",
        help="Optional local LoRA .safetensors/.bin file or folder. Relative paths are resolved from this project folder.",
    )
    parser.add_argument("--lora-scale", type=float, default=0.8, help="LoRA strength. Use 0.0 to minimize effect.")


def add_openpose_args(parser: argparse.ArgumentParser) -> None:
    add_generation_args(parser)
    parser.add_argument("--model-path", type=Path, default=DEFAULT_IMG2IMG_MODEL)
    parser.add_argument("--controlnet-path", type=Path, default=DEFAULT_CONTROLNET_OPENPOSE_MODEL)
    parser.add_argument("--annotators-path", type=Path, default=DEFAULT_ANNOTATORS_DIR)
    parser.add_argument("--control-image", type=Path, default=None)
    parser.add_argument("--control-scale", type=float, default=0.75)
    parser.add_argument("--hand-face", action=argparse.BooleanOptionalAction, default=True)
    parser.set_defaults(
        func=run_openpose,
        output=DEFAULT_OUTPUT_DIR / "openpose.png",
        strength=0.65,
        guidance_scale=6.5,
        steps=35,
        max_side=768,
    )


def add_ip_adapter_args(parser: argparse.ArgumentParser) -> None:
    add_generation_args(parser)
    parser.add_argument("--model-path", type=Path, default=DEFAULT_IMG2IMG_MODEL)
    parser.add_argument("--reference-image", type=Path, required=True, help="Reference image for IP-Adapter guidance.")
    parser.add_argument("--ip-adapter-path", type=Path, default=DEFAULT_IP_ADAPTER_MODEL)
    parser.add_argument("--ip-adapter-subfolder", default=DEFAULT_IP_ADAPTER_SUBFOLDER)
    parser.add_argument("--ip-adapter-weight", default=DEFAULT_IP_ADAPTER_WEIGHT)
    parser.add_argument("--ip-adapter-image-encoder", default=DEFAULT_IP_ADAPTER_IMAGE_ENCODER)
    parser.add_argument("--ip-scale", type=float, default=0.55, help="Reference image conditioning strength.")
    parser.set_defaults(
        func=run_ip_adapter,
        output=DEFAULT_OUTPUT_DIR / "ip_adapter.png",
        strength=0.55,
        guidance_scale=6.5,
        steps=35,
        max_side=768,
    )


def add_studio_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--instruction", default="", help="Main edit/generation instruction.")
    parser.add_argument("--source-description", default="", help="Description of the input image.")
    parser.add_argument("--reference-description", default="", help="Description of the reference image.")
    parser.add_argument("--negative-prompt", default="", help="Optional negative prompt.")
    parser.add_argument("--image", type=Path, default=None, help="Input image path.")
    parser.add_argument("--reference-image", type=Path, default=None, help="Optional reference image path.")
    parser.add_argument("--mask", type=Path, default=None, help="Optional mask path. White pixels are refined.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_DIR / "studio.png")
    parser.add_argument("--model-path", type=Path, default=DEFAULT_IMG2IMG_MODEL)
    parser.add_argument("--inpaint-model-path", type=Path, default=DEFAULT_INPAINT_MODEL)
    parser.add_argument("--controlnet-path", type=Path, default=DEFAULT_CONTROLNET_OPENPOSE_MODEL)
    parser.add_argument("--annotators-path", type=Path, default=DEFAULT_ANNOTATORS_DIR)
    parser.add_argument("--control-image", type=Path, default=None)
    parser.add_argument("--ip-adapter-path", type=Path, default=DEFAULT_IP_ADAPTER_MODEL)
    parser.add_argument("--ip-adapter-subfolder", default=DEFAULT_IP_ADAPTER_SUBFOLDER)
    parser.add_argument("--ip-adapter-weight", default=DEFAULT_IP_ADAPTER_WEIGHT)
    parser.add_argument("--ip-adapter-image-encoder", default=DEFAULT_IP_ADAPTER_IMAGE_ENCODER)
    parser.add_argument("--strength", type=float, default=0.6)
    parser.add_argument("--inpaint-strength", type=float, default=0.85)
    parser.add_argument("--guidance-scale", type=float, default=6.5)
    parser.add_argument("--control-scale", type=float, default=0.75)
    parser.add_argument("--ip-scale", type=float, default=0.55)
    parser.add_argument("--steps", type=int, default=35)
    parser.add_argument("--seed", type=int, default=-1)
    parser.add_argument("--width", type=int, default=None)
    parser.add_argument("--height", type=int, default=None)
    parser.add_argument("--max-side", type=int, default=768)
    parser.add_argument(
        "--cpu-offload",
        choices=["auto", "always", "never"],
        default="auto",
        help="auto enables CPU offload on GPUs with 10 GB VRAM or less.",
    )
    parser.add_argument("--use-openpose", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--use-reference", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--refine-mask", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--hand-face", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--host", default="127.0.0.1", help="Browser UI host when no CLI image/instruction is passed.")
    parser.add_argument("--port", type=int, default=7860, help="Browser UI port when no CLI image/instruction is passed.")
    parser.add_argument("--no-browser", action="store_true", help="Do not auto-open browser UI.")
    add_lora_args(parser)
    parser.set_defaults(func=run_studio)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Offline SDXL text2img, img2img, inpainting, ControlNet, and IP-Adapter."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    text2img = subparsers.add_parser("text2img", help="Generate an image from a text prompt.")
    add_text2img_args(text2img)
    text2img.add_argument("--model-path", type=Path, default=DEFAULT_TEXT2IMG_MODEL)
    text2img.set_defaults(func=run_text2img)

    studio = subparsers.add_parser("studio", help="Generate with image, reference, prompt, OpenPose, and mask strategy.")
    add_studio_args(studio)

    img2img = subparsers.add_parser("img2img", help="Generate from an image and prompt.")
    add_generation_args(img2img)
    img2img.add_argument("--model-path", type=Path, default=DEFAULT_IMG2IMG_MODEL)
    img2img.set_defaults(func=run_img2img)

    inpaint = subparsers.add_parser("inpaint", help="Generate inside a mask from an image and prompt.")
    add_generation_args(inpaint)
    inpaint.add_argument("--mask", type=Path, required=True, help="Mask path. White pixels are regenerated.")
    inpaint.add_argument("--model-path", type=Path, default=DEFAULT_INPAINT_MODEL)
    inpaint.set_defaults(
        func=run_inpaint,
        output=DEFAULT_OUTPUT_DIR / "inpaint.png",
        strength=0.85,
        guidance_scale=7.0,
        steps=35,
        max_side=768,
    )

    diagnose_inpaint = subparsers.add_parser(
        "diagnose-inpaint",
        help="Normalize and inspect an inpaint mask, with optional local generation.",
    )
    diagnose_inpaint.add_argument("--image", type=Path, required=True, help="Source image path.")
    diagnose_inpaint.add_argument("--mask", type=Path, required=True, help="Mask path. White pixels are regenerated.")
    diagnose_inpaint.add_argument("--prompt", required=True, help="Inpaint prompt used when generation is enabled.")
    diagnose_inpaint.add_argument("--negative-prompt", default="")
    diagnose_inpaint.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_DIR / "inpaint diagnostics" / "inpaint_diagnostic.png",
    )
    diagnose_inpaint.add_argument("--debug-mask", type=Path, default=None)
    diagnose_inpaint.add_argument(
        "--validate-only",
        action="store_true",
        help="Only validate and save the normalized mask; do not load SDXL or generate an image.",
    )
    diagnose_inpaint.add_argument("--model-path", type=Path, default=DEFAULT_INPAINT_MODEL)
    diagnose_inpaint.add_argument("--strength", type=float, default=0.85)
    diagnose_inpaint.add_argument("--guidance-scale", type=float, default=7.0)
    diagnose_inpaint.add_argument("--steps", type=int, default=35)
    diagnose_inpaint.add_argument("--seed", type=int, default=-1)
    diagnose_inpaint.add_argument("--width", type=int, default=None)
    diagnose_inpaint.add_argument("--height", type=int, default=None)
    diagnose_inpaint.add_argument("--max-side", type=int, default=768)
    diagnose_inpaint.add_argument(
        "--cpu-offload",
        choices=["auto", "always", "never"],
        default="auto",
    )
    diagnose_inpaint.set_defaults(func=run_diagnose_inpaint)

    openpose = subparsers.add_parser("openpose", help="Generate from an image and OpenPose ControlNet guidance.")
    add_openpose_args(openpose)

    ip_adapter = subparsers.add_parser("ip-adapter", help="Generate from an image plus IP-Adapter reference guidance.")
    add_ip_adapter_args(ip_adapter)

    ui = subparsers.add_parser("ui", help="Start the single-page smart browser UI.")
    ui.add_argument("--host", default="127.0.0.1")
    ui.add_argument("--port", type=int, default=7860)
    ui.add_argument("--max-side", type=int, default=1024)
    ui.add_argument("--no-browser", action="store_true")
    ui.add_argument(
        "--cpu-offload",
        choices=["auto", "always", "never"],
        default="auto",
        help="auto enables CPU offload on GPUs with 10 GB VRAM or less.",
    )
    ui.set_defaults(func=run_ui)

    legacy_ui = subparsers.add_parser("legacy-ui", help="Start the original multi-tab advanced browser UI.")
    legacy_ui.add_argument("--host", default="127.0.0.1")
    legacy_ui.add_argument("--port", type=int, default=7860)
    legacy_ui.add_argument("--max-side", type=int, default=1024)
    legacy_ui.add_argument("--no-browser", action="store_true")
    legacy_ui.add_argument(
        "--cpu-offload",
        choices=["auto", "always", "never"],
        default="auto",
        help="auto enables CPU offload on GPUs with 10 GB VRAM or less.",
    )
    legacy_ui.set_defaults(func=run_legacy_ui)
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    output = args.func(args)
    if output is not None:
        print(f"Saved: {output}")


if __name__ == "__main__":
    main()
