"""Base SDXL pipeline loader public import surface."""


def load_pipeline(*args, **kwargs):
    from ..application import load_pipeline as implementation

    return implementation(*args, **kwargs)
