from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
CACHE_DIR = PROJECT_ROOT / ".hf-cache"

SDXL_BASE_MODEL = MODELS_DIR / "sdxl-base-1.0"
SDXL_INPAINT_MODEL = MODELS_DIR / "sdxl-inpaint-1.0"
CONTROLNET_OPENPOSE_MODEL = MODELS_DIR / "controlnet-openpose-sdxl-1.0"
OPENPOSE_ANNOTATORS = MODELS_DIR / "annotators"
IP_ADAPTER_MODEL = MODELS_DIR / "ip-adapter"
LORA_DIRS = (MODELS_DIR / "loras", MODELS_DIR / "lora")
INPAINT_DIAGNOSTICS_DIR = OUTPUTS_DIR / "inpaint diagnostics"
