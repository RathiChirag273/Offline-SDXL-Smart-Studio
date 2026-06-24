"""Stable import surface for local LoRA validation and loading."""


def __getattr__(name: str):
    from .. import application

    if name in {"validate_lora_path", "apply_lora", "default_existing_lora_dir"}:
        return getattr(application, name)
    raise AttributeError(name)
