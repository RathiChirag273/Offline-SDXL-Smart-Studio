"""Image upload normalization and role detection public import surface."""


def __getattr__(name: str):
    from .. import application

    if name in {
        "SmartImageInput",
        "normalize_uploaded_items",
        "image_metrics",
        "heuristic_image_role",
        "load_smart_images",
        "assign_natural_image_roles",
    }:
        return getattr(application, name)
    raise AttributeError(name)
