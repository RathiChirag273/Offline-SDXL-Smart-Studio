"""Local-only Ollama client public import surface."""


def __getattr__(name: str):
    from .. import application

    if name in {"get_ollama_status", "ollama_json_request", "analyze_images_with_ollama", "analyze_text_with_ollama"}:
        return getattr(application, name)
    raise AttributeError(name)
