from pathlib import Path

from PIL import Image


def save_image(image: Image.Image, output_path: Path) -> Path:
    output_path = output_path.resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(output_path)
    return output_path
