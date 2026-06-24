"""Smart plan construction and dispatch public import surface."""


def __getattr__(name: str):
    from .. import application

    if name in {"SmartPlan", "build_smart_plan", "dispatch_smart_generation"}:
        return getattr(application, name)
    raise AttributeError(name)
