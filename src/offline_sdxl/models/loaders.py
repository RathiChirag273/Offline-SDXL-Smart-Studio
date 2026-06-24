"""Stable import surface for local model and adapter loaders."""


def __getattr__(name: str):
    from .. import application

    supported = {
        "load_pipeline",
        "load_openpose_pipeline",
        "load_ip_adapter_pipeline",
        "load_controlnet_ip_adapter_pipeline",
        "load_inpaint_ip_adapter_pipeline",
    }
    if name in supported:
        return getattr(application, name)
    raise AttributeError(name)
