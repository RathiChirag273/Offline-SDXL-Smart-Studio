"""Pipeline cache public import surface."""


def __getattr__(name: str):
    if name == "PipelineCache":
        from ..application import PipelineCache

        return PipelineCache
    raise AttributeError(name)
