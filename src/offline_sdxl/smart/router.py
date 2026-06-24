"""Smart route and deterministic route planner public import surface."""


def __getattr__(name: str):
    from .. import application

    if name in {"SmartRoute", "deterministic_route", "degrade_route"}:
        return getattr(application, name)
    raise AttributeError(name)
