from ..paths import (
    CONTROLNET_OPENPOSE_MODEL,
    IP_ADAPTER_MODEL,
    OPENPOSE_ANNOTATORS,
    SDXL_BASE_MODEL,
    SDXL_INPAINT_MODEL,
)


def component_availability() -> dict[str, bool]:
    return {
        "base": (SDXL_BASE_MODEL / "model_index.json").is_file(),
        "inpaint": (SDXL_INPAINT_MODEL / "model_index.json").is_file(),
        "controlnet": all(
            path.is_file()
            for path in (
                CONTROLNET_OPENPOSE_MODEL / "config.json",
                CONTROLNET_OPENPOSE_MODEL / "diffusion_pytorch_model.safetensors",
            )
        ),
        "annotators": all(
            (OPENPOSE_ANNOTATORS / name).is_file()
            for name in ("body_pose_model.pth", "hand_pose_model.pth", "facenet.pth")
        ),
        "ip_adapter": all(
            path.is_file()
            for path in (
                IP_ADAPTER_MODEL / "sdxl_models" / "ip-adapter_sdxl.bin",
                IP_ADAPTER_MODEL / "sdxl_models" / "image_encoder" / "config.json",
                IP_ADAPTER_MODEL / "sdxl_models" / "image_encoder" / "model.safetensors",
            )
        ),
    }
