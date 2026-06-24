"""IP-Adapter pipeline loader public import surface."""


def load_ip_adapter_pipeline(*args, **kwargs):
    from ..application import load_ip_adapter_pipeline as implementation

    return implementation(*args, **kwargs)
