"""Prompt enhancement public import surface."""


def __getattr__(name: str):
    from .. import application

    if name in {"fallback_enhanced_prompt", "compose_studio_prompt"}:
        return getattr(application, name)
    raise AttributeError(name)
