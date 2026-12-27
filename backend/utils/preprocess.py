import io

import numpy as np
from PIL import Image, ImageOps

from backend.config import IMG_SIZE


class BadImageError(ValueError):
    pass


def load_image(file_bytes: bytes):
    """Decode one supported slice and use identical resizing for training and serving."""
    try:
        with Image.open(io.BytesIO(file_bytes), formats=["JPEG", "PNG"]) as image:
            if image.width * image.height > 16_000_000 or min(image.size) < 32:
                raise BadImageError("Use an image at least 32 px per side and up to 16 megapixels.")
            if getattr(image, "is_animated", False):
                raise BadImageError("Choose a single slice, not an animation.")
            image = ImageOps.exif_transpose(image).convert("RGB")
            rgb = np.asarray(image.resize((IMG_SIZE, IMG_SIZE)), dtype=np.uint8)
    except (OSError, Image.DecompressionBombError, SyntaxError) as exc:
        raise BadImageError("Cannot read this image. Choose a valid JPEG or PNG.") from exc
    if rgb.max() == rgb.min():
        raise BadImageError("The image is blank. Choose a brain MRI slice.")
    return rgb[None].astype("float32"), rgb
