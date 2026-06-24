# Offline SDXL Smart Studio

This project is a local, offline-first image generation and editing application built with Python, PyTorch, Hugging Face Diffusers, and Gradio. It combines Stable Diffusion XL (SDXL) with optional inpainting, OpenPose ControlNet, IP-Adapter reference conditioning, and SDXL-compatible LoRA adapters.

The default browser experience is a single ChatGPT-like page: type a request, optionally attach images, and click Generate. The application detects image roles, plans the best available local workflow, improves the SDXL prompt, generates the image, saves it under `outputs/`, and explains what it used.

## Verified Smart Studio Outputs

The following examples show the current Smart Studio workflows working locally. All images are stored under the `outputs/` folder.

### Text to Image

| Web View                                                         | Output                                                        |
| ---------------------------------------------------------------- | ------------------------------------------------------------- |
| ![Text to Image Web View](outputs/text%20to%20image/webview.jpg) | ![Text to Image Output](outputs/text%20to%20image/output.png) |

---

### Image to Image

| Source                                                          | Web View                                                           | Output                                                          |
| --------------------------------------------------------------- | ------------------------------------------------------------------ | --------------------------------------------------------------- |
| ![Image to Image Source](outputs/image%20to%20image/source.jpg) | ![Image to Image Web View](outputs/image%20to%20image/webview.jpg) | ![Image to Image Output](outputs/image%20to%20image/output.png) |

---

### Source + Reference Image

| Source                                                               | Reference                                                                  | Web View                                                                               | Output                                                                              |
| -------------------------------------------------------------------- | -------------------------------------------------------------------------- | -------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------- |
| ![Source Image](outputs/source%20and%20reference%20image/source.jpg) | ![Reference Image](outputs/source%20and%20reference%20image/reference.jpg) | ![Source and Reference Web View](outputs/source%20and%20reference%20image/webview.jpg) | ![Source and Reference Output](outputs/source%20and%20reference%20image/output.png) |

---

### OpenPose / Pose Preservation

| Source                                          | Web View                                           | Output                                          |
| ----------------------------------------------- | -------------------------------------------------- | ----------------------------------------------- |
| ![OpenPose Source](outputs/openpose/source.jpg) | ![OpenPose Web View](outputs/openpose/webview.jpg) | ![OpenPose Output](outputs/openpose/output.png) |

---

### Inpainting

White mask areas are edited. Black mask areas are preserved.

| Source                                              | Mask                                            | Web View                                               | Output                                              |
| --------------------------------------------------- | ----------------------------------------------- | ------------------------------------------------------ | --------------------------------------------------- |
| ![Inpainting Source](outputs/inpainting/source.png) | ![Inpainting Mask](outputs/inpainting/mask.png) | ![Inpainting Web View](outputs/inpainting/webview.jpg) | ![Inpainting Output](outputs/inpainting/output.png) |

## Project status

Implemented:

- SDXL text-to-image
- SDXL image-to-image
- SDXL inpainting with normalized RGBA/grayscale masks, coverage diagnostics, and explicit source-sized output
- Optional local LoRA loading
- OpenPose extraction and SDXL ControlNet pose guidance
- SDXL IP-Adapter reference-image guidance
- A Studio workflow that strategically combines image-to-image, OpenPose, IP-Adapter, and optional masked refinement
- Browser UI and command-line interfaces
- Local model validation, pipeline caching, automatic image resizing, seed control, and low-VRAM CPU offload
- Offline-only Hugging Face, Transformers, and Diffusers configuration
- Single-page Smart Studio with automatic routing and timestamped output saving
- Deterministic image-role heuristics for source, reference, mask, and OpenPose control images
- Optional local Ollama integration using `llama3.1:8b` and `qwen3-vl:4b`
- Runtime/model status panel and optional deep structural validation
- Original advanced multi-tab UI preserved as `legacy-ui`

Not implemented:

- A dedicated instruction-edit model such as InstructPix2Pix
- Automatic semantic segmentation for selecting clothes, faces, or objects
- FaceID/InstantID-specific identity conditioning
- Model training or LoRA training
- Batch generation, project history, or an automatic output gallery

Ollama is optional. If it is unavailable, missing a model, times out, or returns invalid JSON, the same UI continues with deterministic local routing and prompt enhancement. The application remains an SDXL workflow planner rather than a native multimodal instruction-edit foundation model, so it is not behaviorally identical to hosted ChatGPT, DALL-E, Gemini, or Nano Banana image systems.

## Current folder contents

```text
image generator/
|-- README.md
|-- requirements.txt
|-- sdxl_offline.py
|-- src/
|   `-- offline_sdxl/
|       |-- __init__.py
|       |-- application.py
|       |-- cli.py
|       |-- config.py
|       |-- main.py
|       |-- offline_env.py
|       |-- paths.py
|       |-- models/
|       |   |-- loaders.py
|       |   |-- lora.py
|       |   `-- validation.py
|       |-- pipelines/
|       |   |-- base.py
|       |   |-- cache.py
|       |   |-- controlnet.py
|       |   |-- inpaint.py
|       |   `-- ip_adapter.py
|       |-- smart/
|       |   |-- image_roles.py
|       |   |-- ollama_client.py
|       |   |-- planner.py
|       |   |-- prompting.py
|       |   `-- router.py
|       |-- ui/
|       |   |-- legacy_ui.py
|       |   `-- smart_studio.py
|       |-- utils/
|       |   |-- diagnostics.py
|       |   |-- images.py
|       |   |-- masks.py
|       |   `-- outputs.py
|       `-- workflows/
|           |-- image_to_image.py
|           |-- inpaint.py
|           |-- ip_adapter.py
|           |-- openpose.py
|           |-- studio.py
|           `-- text_to_image.py
|-- models/
|   |-- annotators/
|   |-- controlnet-openpose-sdxl-1.0/
|   |-- ip-adapter/
|   |-- lora/
|   |-- sdxl-base-1.0/
|   `-- sdxl-inpaint-1.0/
|-- outputs/
|   `-- inpaint diagnostics/
`-- __pycache__/
```

### What each project file does

| Path | Purpose |
| --- | --- |
| `sdxl_offline.py` | Thin compatibility entrypoint. It adds `src/` to `sys.path` and calls `offline_sdxl.cli.main()`. |
| `src/offline_sdxl/application.py` | Compatibility orchestrator retaining the proven loaders, generation routes, parser, and Gradio UI implementations. |
| `src/offline_sdxl/config.py`, `paths.py`, `offline_env.py` | Project-root paths, internal defaults, and offline environment setup performed before Diffusers imports. |
| `src/offline_sdxl/utils/masks.py` | Canonical alpha/luminance mask extraction, nearest-neighbor resize, binary thresholding, coverage validation, and diagnostics. |
| `src/offline_sdxl/workflows/inpaint.py` | Canonical inpaint call contract. Enforces RGB source, `L` mask, matching dimensions, explicit output size, and returns the generated image. |
| `src/offline_sdxl/models/validation.py` | Local model component/path validation. |
| `src/offline_sdxl/{models,pipelines,workflows,smart,ui}/` | Stable module-level import surfaces grouped by responsibility while preserving existing behavior. |
| `requirements.txt` | Non-PyTorch Python dependencies. PyTorch is installed separately because its package must match the machine's CUDA/runtime requirements. |
| `README.md` | Project architecture, setup, model layout, operation, and troubleshooting documentation. |
| `models/` | All local model weights and configuration files used during offline inference. |
| `outputs/` | Destination for existing outputs, Smart Studio images, and inpaint diagnostic files. Existing files are never removed by the application. |
| `__pycache__/` | Python-generated bytecode cache. It is not part of the model and is not used as project data. |

### What each model directory does

| Path | Used for |
| --- | --- |
| `models/sdxl-base-1.0` | Base SDXL model used by text-to-image, image-to-image, OpenPose, IP-Adapter, and the first Studio pass. |
| `models/sdxl-inpaint-1.0` | SDXL inpainting model used by the Inpaint tab and Studio's optional masked refinement pass. |
| `models/controlnet-openpose-sdxl-1.0` | SDXL ControlNet that conditions generation on an OpenPose skeleton. The code selects `diffusion_pytorch_model.safetensors`; `diffusion_pytorch_model_twins.safetensors` is present but is not explicitly selected by this application. |
| `models/annotators` | Local OpenPose detector weights used to create a pose control image from the source image. |
| `models/ip-adapter` | Standard SDXL IP-Adapter weight plus its matching CLIP vision encoder. |
| `models/lora` | User-provided optional adapters. File presence does not prove SDXL/Diffusers compatibility. |

The two current LoRA files are optional. The application does not require either one to start. A usable file must be a standard SDXL LoRA supported by Diffusers; Flux, SD 1.5, Pony-only, full checkpoints, embeddings, and LyCORIS LoHa/LoKr files may fail or behave incorrectly.

## How the application works

### Startup and offline behavior

Before importing PyTorch and Diffusers, `offline_sdxl.cli` calls `offline_env.configure_offline_environment()` and sets:

```text
HF_HOME=<project>/.hf-cache
HF_HUB_CACHE=<project>/.hf-cache/hub
HF_HUB_OFFLINE=1
TRANSFORMERS_OFFLINE=1
DIFFUSERS_OFFLINE=1
```

All model loaders also use `local_files_only=True`. Once packages and model files are present, generation does not require an internet connection. The Gradio server binds to `127.0.0.1` by default and starts with public sharing disabled.

### Model loading

The script validates model paths before loading them. Full Diffusers model folders must contain `model_index.json`; components such as ControlNet must contain `config.json`. Models use FP16 on CUDA and FP32 on CPU.

For an RTX 4070 with 8 GB VRAM, `CPU offload = auto` enables model CPU offload because the GPU has 10 GB or less. VAE slicing and tiling are also enabled. Attention slicing is enabled for standard SDXL and ControlNet pipelines, but intentionally disabled for IP-Adapter pipelines because Diffusers must replace the normal UNet attention processors with IP-Adapter processors.

### Image preparation

- Explicit width and height values are rounded to a multiple of 64.
- With width/height set to `0` in the UI, the source aspect ratio is retained and the image is reduced to the selected maximum side.
- Images are resized with Lanczos resampling.
- Masks are resized with nearest-neighbor resampling so their edges are not blurred by resizing.
- RGBA masks use their alpha channel when it contains meaningful transparency; otherwise luminance is used.
- Inpaint masks are thresholded to binary `L` mode and validated to contain white/edit pixels.
- Inpaint calls pass explicit source width and height, preventing Diffusers from silently using its default 1024x1024 canvas.
- A seed of `-1` means no fixed generator is supplied, producing a new random result. A non-negative seed makes repeated runs more reproducible when all other settings are identical.

### Pipeline cache

The browser UI keeps one active pipeline in memory. It reuses that pipeline when the task, model paths, offload mode, LoRA, and adapter configuration remain unchanged. Switching to a different pipeline type or changing those settings unloads the cached pipeline, clears GPU memory, and loads the required pipeline. The first generation after such a change is therefore slower.

## Workflows

| Detected route | Required inputs | Pipeline and behavior |
| --- | --- | --- |
| `text_to_image` | Prompt only | SDXL base generates a new 896x896 image. |
| `image_to_image` | One source image | SDXL base transforms the source at internal strength `0.60`. |
| `inpaint` | Source + detected mask | SDXL inpaint changes white mask areas and retains black areas. |
| `openpose` | Source + pose request or control map | Local OpenPose extraction or the uploaded control map guides SDXL ControlNet. |
| `ip_adapter` | Source + reference | SDXL image-to-image uses source composition and reference conditioning. |
| `openpose_ip_adapter` | Source + reference + pose request/control | ControlNet and IP-Adapter run together in the first pass. |
| `inpaint_ip_adapter` | Source + mask + reference | SDXL inpaint and IP-Adapter edit the masked region with reference guidance. |
| `studio_combo` | Source + mask + pose request, optionally reference | A pose/reference first pass is followed by masked refinement. |
| `fallback_text_to_image` | Reference without a source | The local visual description is added to text-to-image because reference-only IP-Adapter text-to-image is not implemented. |
| `fallback_image_to_image` | Source but a requested optional component is missing | Whole-image SDXL editing continues and the removed control is reported. |

### Smart routing sequence

1. Local pixel, filename, prompt, transparency, and upload-order heuristics classify every image.
2. If available, `qwen3-vl:4b` describes all images in one local Ollama request and returns validated JSON.
3. Remaining natural images are assigned by order: first source, second reference.
4. Deterministic rules choose a route; `llama3.1:8b` can assist with intent and visual SDXL wording.
5. Missing optional components cause a documented fallback rather than a silent failure.
6. Ollama models use `keep_alive="0s"` so they release memory before SDXL inference.
7. The existing `PipelineCache` loads or reuses the required local Diffusers pipeline.
8. The result is saved as `outputs/smart_studio_YYYYMMDD_HHMMSS_microseconds.png`.

Ollama receives only prompt text and resized base64 image data through `http://127.0.0.1:11434`. It is never asked to execute commands and is not given direct filesystem access.

## Internal smart defaults

| Setting | Value |
| --- | --- |
| Text-to-image size | 896x896 |
| Image workflow maximum side | 768 pixels, aspect ratio preserved |
| Steps | 35 |
| Guidance | 6.5 |
| Image-to-image strength | 0.60 |
| Inpaint strength | 0.85 |
| Inpaint guidance | 7.0 |
| OpenPose scale | 0.75 |
| IP-Adapter scale | 0.55 |
| CPU offload | Auto; enabled on GPUs with 10 GB VRAM or less |
| LoRA | Disabled in Smart Studio; still available in CLI and legacy UI |

Technical sliders remain available only in `legacy-ui` and the existing CLI commands.

### Mask rules

- White pixels are regenerated.
- Black pixels are retained.
- Smart Studio never automatically inverts the mask.
- Upload the source and mask together. Recommended names are `source.png` and `mask.png`.
- A filename containing `mask`, `matte`, or `alpha` is the strongest role hint; grayscale ratio, black/white dominance, transparency, prompt hints, and upload order are also considered.
- RGBA masks can store the painted region in alpha. Smart Studio preserves that information instead of discarding it during `L` conversion.
- Soft/grayscale masks are thresholded into a clear binary mask. A low-range mask may use an adaptive midpoint threshold.
- The mask is resized to the prepared source size with nearest-neighbor resampling, and source/mask dimensions must match before inference.
- Empty/all-black masks are rejected with a diagnostic instead of silently returning an unchanged image.
- The legacy Inpaint/Studio editors still support drawing a mask directly over the source.
- If no mask is detected, Smart Studio selects a non-inpaint route.

## Quick start with the existing project

This project has been developed with a Conda environment named `genimg` and Python 3.11.

```powershell
cd "B:\image generator"
conda activate genimg
python .\sdxl_offline.py ui
```

Running `studio` without CLI image/instruction arguments also opens Smart Studio for backward compatibility.

The browser normally opens automatically at:

```text
http://127.0.0.1:7860
```

To open the original advanced multi-tab interface:

```powershell
python .\sdxl_offline.py legacy-ui
```

Useful server options:

```powershell
python .\sdxl_offline.py ui --port 7861 --no-browser
python .\sdxl_offline.py studio --port 7861 --no-browser
```

Binding to `0.0.0.0` exposes the unauthenticated Gradio interface to the local network. Do that only on a trusted network:

```powershell
python .\sdxl_offline.py ui --host 0.0.0.0
```

## Environment setup on another Windows machine

Use a clean environment to avoid mixing PyTorch, Intel MKL, and OpenMP runtimes from unrelated installations.

```powershell
conda create -n genimg python=3.11 -y
conda activate genimg
python -m pip install --upgrade pip
```

Install a PyTorch build compatible with the target NVIDIA system. This project was designed around an NVIDIA RTX 4070 and a CUDA 12.6 PyTorch build:

```powershell
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r .\requirements.txt
```

The locally installed NVIDIA driver must support the CUDA runtime bundled with PyTorch. A separate CUDA Toolkit installation is not normally required for Diffusers inference.

Verify the environment before starting the UI:

```powershell
python -c "import torch; print('torch:', torch.__version__); print('torch CUDA:', torch.version.cuda); print('CUDA available:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
python -c "import diffusers, transformers, gradio, accelerate, peft, controlnet_aux; print('imports ok')"
```

`requirements.txt` currently requests:

```text
accelerate>=1.0.0
controlnet-aux>=0.0.10
diffusers>=0.35.0
gradio>=5.0.0
hf-xet>=1.1.0
huggingface_hub[cli]>=0.27.0
opencv-python>=4.10.0
peft>=0.13.0
pillow>=10.4.0
safetensors>=0.4.5
transformers>=4.46.0
```

These are minimum versions, not a locked environment. For reproducible redistribution, create and test a pinned environment specification before treating this as a production package.

### Optional local Ollama reasoning

Smart Studio works without Ollama. When Ollama is running locally, it looks for:

```text
llama3.1:8b   - text intent, prompt enhancement, negative prompt, explanation
qwen3-vl:4b   - image descriptions and role suggestions
```

Check the local service and installed models:

```powershell
ollama --version
ollama list
```

If they are not already installed, the operator can download them once while online:

```powershell
ollama pull llama3.1:8b
ollama pull qwen3-vl:4b
```

The application uses only `http://127.0.0.1:11434`, strict JSON requests, short timeouts, and deterministic fallback. Invalid JSON is ignored. Vision analysis is batched before SDXL loads, and both Ollama models are requested with `keep_alive="0s"` for the 8 GB VRAM system.

## Model downloads for a new copy

These commands require internet only during setup. Run them from the project root. Some repositories may require accepting a license or logging in with `hf auth login`.

### SDXL base

```powershell
hf download stabilityai/stable-diffusion-xl-base-1.0 `
  --local-dir .\models\sdxl-base-1.0 `
  --include "model_index.json" "scheduler/*" "tokenizer/*" "tokenizer_2/*" "text_encoder/config.json" "text_encoder/model.fp16.safetensors" "text_encoder_2/config.json" "text_encoder_2/model.fp16.safetensors" "unet/config.json" "unet/diffusion_pytorch_model.fp16.safetensors" "vae/config.json" "vae/diffusion_pytorch_model.fp16.safetensors"
```

### SDXL inpainting

```powershell
hf download diffusers/stable-diffusion-xl-1.0-inpainting-0.1 `
  --local-dir .\models\sdxl-inpaint-1.0 `
  --include "model_index.json" "scheduler/*" "tokenizer/*" "tokenizer_2/*" "text_encoder/config.json" "text_encoder/model.fp16.safetensors" "text_encoder_2/config.json" "text_encoder_2/model.fp16.safetensors" "unet/config.json" "unet/diffusion_pytorch_model.fp16.safetensors" "vae/config.json" "vae/diffusion_pytorch_model.fp16.safetensors"
```

### OpenPose ControlNet

```powershell
hf download xinsir/controlnet-openpose-sdxl-1.0 `
  --local-dir .\models\controlnet-openpose-sdxl-1.0 `
  --include "config.json" "diffusion_pytorch_model.safetensors"
```

### Local OpenPose annotators

```powershell
hf download lllyasviel/Annotators `
  --local-dir .\models\annotators `
  --include "body_pose_model.pth" "hand_pose_model.pth" "facenet.pth"
```

### SDXL IP-Adapter and matching image encoder

```powershell
hf download h94/IP-Adapter `
  --local-dir .\models\ip-adapter `
  --include "sdxl_models/ip-adapter_sdxl.bin" "sdxl_models/image_encoder/config.json" "sdxl_models/image_encoder/model.safetensors"
```

The expected IP-Adapter fields are:

```text
Folder: models\ip-adapter
Subfolder: sdxl_models
Weight: ip-adapter_sdxl.bin
Image encoder folder: image_encoder
```

The image encoder must be the one under `sdxl_models/image_encoder`. Pairing the SDXL adapter with a different CLIP vision encoder can cause matrix multiplication errors such as `1024 and 1280` dimension mismatches.

### LoRA files

LoRA files are user-provided. Place standard SDXL Diffusers-compatible adapters in either:

```text
models\lora
models\loras
```

The application accepts a direct file path or a folder. When a folder contains multiple possible weights, selecting the exact file is safer.

The model repositories have their own licenses and usage terms. This folder does not contain a project `LICENSE` file, so possession of the files should not be interpreted as permission to redistribute the code or model weights under arbitrary terms.

## Browser workflow

1. Enter a natural-language request in `What do you want to create or change?`.
2. Optionally upload up to six images in one field. Clear filenames such as `source.png`, `mask.png`, `pose.png`, and `reference.png` improve deterministic role detection.
3. Click Generate or submit the prompt.
4. Smart Studio displays the generated image and its automatically saved local path.
5. Review the detected route, image roles, models, controls, Ollama usage, fallback status, enhanced positive prompt, and negative prompt.
6. Use the diagnostics and model/system status panels when a component is unavailable.

`Refresh status` performs lightweight path/runtime/Ollama checks. `Run deep validation` additionally parses key JSON files, opens safetensors headers, and inspects the local IP-Adapter state dictionary on CPU. It does not download a model or generate an image.

The original advanced interface remains available with `python .\sdxl_offline.py legacy-ui`. It contains the previous Studio, Text2Img, Img2Img, Inpaint, OpenPose, and IP-Adapter tabs and their technical controls.

## CLI examples

CLI commands save files automatically. Relative paths are resolved from the current shell directory, while the default model paths are resolved from the script's project directory.

### Text-to-image

```powershell
python .\sdxl_offline.py text2img `
  --prompt "cinematic photo of a futuristic city at sunset, sharp detail" `
  --negative-prompt "blurry, low quality, watermark" `
  --steps 35 `
  --guidance-scale 7 `
  --seed 1234 `
  --width 1024 `
  --height 1024 `
  --output .\outputs\text2img.png
```

### Image-to-image

```powershell
python .\sdxl_offline.py img2img `
  --image .\source.png `
  --prompt "cinematic character portrait, realistic lighting, sharp detail" `
  --strength 0.55 `
  --guidance-scale 6.5 `
  --steps 30 `
  --seed 1234 `
  --max-side 768 `
  --output .\outputs\img2img.png
```

### Inpainting

```powershell
python .\sdxl_offline.py inpaint `
  --image .\source.png `
  --mask .\mask.png `
  --prompt "replace the masked clothing with a yellow technical jacket" `
  --strength 0.85 `
  --guidance-scale 7.0 `
  --steps 35 `
  --max-side 768 `
  --seed 1234 `
  --output .\outputs\inpaint.png
```

Validate source/mask handling and save a normalized debug mask without loading SDXL:

```powershell
python .\sdxl_offline.py diagnose-inpaint `
  --image .\source.png `
  --mask .\mask.png `
  --prompt "replace the masked object with transparent glass filled with glowing blue liquid" `
  --validate-only
```

Remove `--validate-only` to explicitly run a local inpaint diagnostic. Diagnostic masks and the default generated image are saved under `outputs\inpaint diagnostics\`. The command prints source/mask sizes, modes, selected alpha/luminance channel, threshold, edit coverage, and inversion status.

### OpenPose

```powershell
python .\sdxl_offline.py openpose `
  --image .\source.png `
  --prompt "tactical game character, yellow jacket, green beanie, round glasses, clean digital art" `
  --negative-prompt "bad anatomy, distorted face, blurry, low quality" `
  --strength 0.65 `
  --control-scale 0.75 `
  --guidance-scale 6.5 `
  --steps 35 `
  --max-side 768 `
  --output .\outputs\openpose.png
```

Use `--control-image .\pose.png` to skip automatic pose extraction. Use `--no-hand-face` to omit hand and face landmark extraction.

### IP-Adapter

```powershell
python .\sdxl_offline.py ip-adapter `
  --image .\source.png `
  --reference-image .\reference.png `
  --prompt "tactical game character, use the reference clothing language and colors" `
  --strength 0.55 `
  --ip-scale 0.55 `
  --guidance-scale 6.5 `
  --steps 35 `
  --max-side 768 `
  --output .\outputs\ip_adapter.png
```

### Combined Studio CLI

```powershell
python .\sdxl_offline.py studio `
  --image .\source.png `
  --reference-image .\reference.png `
  --mask .\mask.png `
  --instruction "change the outfit while preserving the pose" `
  --source-description "full-body character in a crouched pose; retain composition" `
  --reference-description "borrow jacket design, colors, glasses, and styling" `
  --negative-prompt "bad anatomy, distorted face, blurry, low quality" `
  --strength 0.6 `
  --inpaint-strength 0.85 `
  --ip-scale 0.55 `
  --control-scale 0.75 `
  --steps 35 `
  --max-side 768 `
  --output .\outputs\studio.png
```

Useful Studio switches:

```text
--use-openpose / --no-use-openpose
--use-reference / --no-use-reference
--refine-mask / --no-refine-mask
--hand-face / --no-hand-face
```

### Optional LoRA on any generation workflow

```powershell
python .\sdxl_offline.py img2img `
  --image .\source.png `
  --prompt "detailed character portrait" `
  --lora-path ".\models\lora\skin texture style v4.safetensors" `
  --lora-scale 0.6 `
  --output .\outputs\img2img_lora.png
```

## Recommended RTX 4070 8 GB settings

Start with:

```text
CPU offload: auto
Max side: 768
Steps: 30-35
Guidance: 5.5-7.0
Image strength: 0.45-0.70
Pose strength: 0.65-0.85
Reference strength: 0.35-0.65
LoRA: disabled until the base workflow is verified
```

ControlNet + IP-Adapter + a second inpainting pass is the heaviest Studio path. CPU offload makes it slower but is appropriate for 8 GB VRAM.

## Guardrail and privacy behavior

At the application layer:

- There is no prompt filter.
- There is no prompt moderation service.
- There is no output image classifier.
- There is no NSFW checker.
- If a loaded Diffusers pipeline exposes a safety checker, the script sets it to `None` and disables the `requires_safety_checker` flag.
- Images, prompts, models, and outputs remain local unless the operator separately uploads or shares them. Optional reasoning is sent only to the local Ollama loopback service.

This does not remove limitations learned into the model and does not override model licenses, copyright, privacy, or applicable law. The absence of an application-level checker also means the operator is responsible for how the software is used and where the browser server is exposed.

## Model limitations

SDXL can generate images from text despite its published limitations. Those limitations mean results are probabilistic and imperfect, not that text-to-image is unsupported.

Expected weaknesses include:

- Exact text and typography
- Precise counting and complex spatial relationships
- Consistent identity across separate generations
- Fine facial details, hands, and anatomy
- Large crowds with individually coherent people
- Exact character conversion without a compatible character LoRA or strong reference conditioning
- Faithful instruction following when prompts are conversational rather than visual
- Perfect preservation through VAE encode/decode cycles

OpenPose improves structure, IP-Adapter improves reference influence, LoRA can add learned character/style concepts, and inpainting limits where an edit occurs. These tools improve control but do not eliminate SDXL's base limitations.

## Troubleshooting

### OpenMP Error #15: `libiomp5md.dll already initialized`

This means two Intel OpenMP runtime copies are being loaded, commonly one from PyTorch and another from Conda MKL. Do not treat `KMP_DUPLICATE_LIB_OK=TRUE` as a permanent fix because it can hide crashes or incorrect computation.

The clean resolution is to diagnose or recreate the Python 3.11 environment and avoid mixing unrelated Conda and pip numerical stacks. Install PyTorch and torchvision together from the same PyTorch index, then install the remaining requirements. Do not delete DLLs manually and do not set `KMP_DUPLICATE_LIB_OK=TRUE`.

### CUDA is unavailable

Run:

```powershell
nvidia-smi
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
```

If CUDA is false, confirm that the NVIDIA driver works and that PyTorch was installed from a CUDA wheel index rather than a CPU-only index.

### CUDA out of memory

- Set CPU offload to `always`.
- Reduce max side to `768` or `640`.
- Close other GPU applications.
- Disable LoRA while testing.
- Test one conditioning system before combining ControlNet, IP-Adapter, and inpainting.
- Restart the process after a failed allocation if memory remains fragmented.

### Generation is slow

The first run must load several gigabytes of model data. CPU offload also transfers modules between system memory and VRAM during inference. Repeated generation with the same pipeline configuration should avoid a full reload because of the pipeline cache.

### Inpainting shows no visible change

1. Name the uploads `source.png` and `mask.png` so the source cannot be confused with the mask.
2. Run `diagnose-inpaint --validate-only` and inspect white/edit coverage. Zero percent is rejected; extremely small coverage may be hard to notice.
3. Confirm white means edit and black means preserve. Smart Studio reports `Inverted: No` and does not guess polarity.
4. Confirm the printed source size and normalized mask size match. The canonical workflow enforces this before calling Diffusers.
5. For RGBA masks, confirm diagnostics say `Mask channel used: alpha` when the drawing is stored in transparency.
6. Smart Studio uses strength `0.85`, guidance `7.0`, and 35 steps. The legacy UI/CLI can override these for controlled testing.
7. Confirm the output path differs from the source. The canonical workflow returns `pipe(...).images[0]`, then saves and displays that generated image.
8. For CUDA OOM, close GPU applications, let Ollama unload, keep CPU offload enabled, and restart the app if memory is fragmented.

The 2026-06-24 diagnostic fixed two causes of ineffective inpainting: alpha-only RGBA masks were flattened with luminance and could become black, and the pipeline call omitted explicit width/height so Diffusers could use a 1024x1024 default canvas instead of the prepared source/mask size.

### Image barely changes

- Increase image strength gradually.
- Use a more visual, specific prompt.
- Reduce pose/reference strength if those controls overpower the prompt.
- Confirm that the mask is white over the intended region.
- Disable LoRA and test the base model first.

### Image becomes distorted or oversaturated

- Reduce guidance; values around `5.5-7.0` are a practical starting range.
- Reduce image strength.
- Reduce LoRA scale or disable the LoRA.
- Reduce reference strength.
- Use a fixed seed while changing one setting at a time.

### Invalid LoRA checkpoint

The file is not a standard Diffusers-compatible SDXL LoRA. LoKr/LoHa/LyCORIS, Flux, SD 1.5, full checkpoints, embeddings, and some trainer-specific formats cannot be loaded by this path. Use a confirmed SDXL LoRA and select the exact `.safetensors` file.

### IP-Adapter matrix shape error

Use this exact pairing:

```text
models\ip-adapter\sdxl_models\ip-adapter_sdxl.bin
models\ip-adapter\sdxl_models\image_encoder\config.json
models\ip-adapter\sdxl_models\image_encoder\model.safetensors
```

Do not pair `ip-adapter_sdxl.bin` with the repository's unrelated top-level `models/image_encoder` files. The script validates the loaded projection dimensions and reports an explicit compatibility error when possible.

### IP-Adapter `SlicedAttnProcessor` error

The application already avoids attention slicing for every IP-Adapter pipeline. If this error appears after code changes, do not call `enable_attention_slicing()` before loading IP-Adapter weights.

### OpenPose cannot start

Confirm that `controlnet-aux` is installed and all three annotator files exist in `models/annotators`. Alternatively, disable automatic extraction and upload a precomputed OpenPose control image.

### Ollama is unavailable or returns invalid JSON

Ollama is optional. Smart Studio reports the issue and continues with deterministic routing. Check `ollama list`, confirm `llama3.1:8b` and `qwen3-vl:4b` are present, and confirm `http://127.0.0.1:11434/api/tags` is reachable locally. The app ignores malformed JSON rather than trusting partial model output.

### Browser UI does not open

Use:

```powershell
python .\sdxl_offline.py ui --no-browser
```

Then open `http://127.0.0.1:7860` manually. If the port is occupied, pass another port such as `--port 7861`.

## Command reference

```powershell
python .\sdxl_offline.py --help
python .\sdxl_offline.py text2img --help
python .\sdxl_offline.py img2img --help
python .\sdxl_offline.py inpaint --help
python .\sdxl_offline.py diagnose-inpaint --help
python .\sdxl_offline.py openpose --help
python .\sdxl_offline.py ip-adapter --help
python .\sdxl_offline.py studio --help
python .\sdxl_offline.py ui --help
python .\sdxl_offline.py legacy-ui --help
```

For CLI modes, the script prints the final saved path after successful generation. Smart Studio also saves every successful browser generation automatically. The legacy UI continues to display results without automatic saving.

## Verified status

Verified locally on the RTX 4070 Laptop GPU system:

- Text-to-image: passed
- Image-to-image: passed
- Source + reference / IP-Adapter: passed
- OpenPose preservation: visually passed
- CLI inpaint: passed with a real local SDXL diagnostic
- Smart Studio inpaint dispatch: passed with source/mask role, normalized-mask, pipeline-contract, and generated-result tests
- Real inpaint diagnostic: source/mask/output all `320x256`, 26.35% edit coverage, strong change inside the mask, low change outside it
- CUDA: PyTorch `2.12.1+cu126`, CUDA 12.6, available
- Required local model paths: present

Models remain under `models/`; existing and new images remain under `outputs/`. Runtime model loading stays offline with `local_files_only=True`.

## Changelog

### 2026-06-24 - Inpaint fix and src migration

- Fixed RGBA mask handling by using meaningful alpha instead of discarding it during luminance conversion.
- Added binary thresholding, nearest-neighbor resize, edit-coverage validation, and mask diagnostics without automatic inversion.
- Fixed the SDXL inpaint call to pass explicit source width/height and enforce RGB/L matching inputs.
- Increased Smart Studio inpaint strength to `0.85` and inpaint guidance to `7.0`.
- Added `diagnose-inpaint` with validate-only and explicit real-generation modes.
- Added the `src/offline_sdxl` package and converted `sdxl_offline.py` to a thin compatibility entrypoint.
- Preserved every existing UI and CLI command, local model path, output folder, Ollama fallback, and offline setting.

### 2026-06-24 - Smart Studio UI

- Replaced the default six-tab browser UI with one prompt and optional multi-image upload workflow.
- Added route enums, image-role heuristics, prompt/filename/order hints, and graceful component-aware fallbacks.
- Added optional local `qwen3-vl:4b` image analysis and `llama3.1:8b` prompt planning through Ollama with strict JSON validation.
- Added automatic dispatch to existing text-to-image, image-to-image, inpaint, OpenPose, IP-Adapter, and combined pipelines.
- Added automatic timestamped browser output saving under `outputs/`.
- Added route, prompt, diagnostics, runtime, model, LoRA, CUDA, and Ollama status displays.
- Added optional deep structural validation without downloads or image generation.
- Preserved all CLI workflows and moved the original multi-tab UI to `legacy-ui`.

## Upstream references

- SDXL base model: https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0
- SDXL inpainting model: https://huggingface.co/diffusers/stable-diffusion-xl-1.0-inpainting-0.1
- SDXL OpenPose ControlNet: https://huggingface.co/xinsir/controlnet-openpose-sdxl-1.0
- IP-Adapter model repository: https://huggingface.co/h94/IP-Adapter
- Hugging Face CLI downloads: https://huggingface.co/docs/huggingface_hub/guides/cli
- Diffusers inpainting guide: https://huggingface.co/docs/diffusers/using-diffusers/inpaint
- Diffusers IP-Adapter guide: https://huggingface.co/docs/diffusers/using-diffusers/ip_adapter
