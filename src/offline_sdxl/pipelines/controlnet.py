"""OpenPose ControlNet pipeline loader public import surface."""


def load_openpose_pipeline(*args, **kwargs):
    from ..application import load_openpose_pipeline as implementation

    return implementation(*args, **kwargs)
