"""Подготовка JPEG для предобученной MobileNetV3 Small."""

import base64
from io import BytesIO

import numpy as np
from PIL import Image

IMAGE_SIZE = 224
RESIZE_SHORT_EDGE = 256
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def prepare_image(encoded):
    """Декодирует base64 и возвращает нормализованный RGB-тензор [3, 224, 224]."""
    content = base64.b64decode(encoded, validate=True)
    with Image.open(BytesIO(content)) as original:
        if original.format != "JPEG":
            raise ValueError("Expected a JPEG image")
        width, height = original.size
        short_edge = min(width, height)
        size = (width * RESIZE_SHORT_EDGE // short_edge, height * RESIZE_SHORT_EDGE // short_edge)
        image = original.convert("RGB").resize(size, Image.Resampling.BICUBIC)
    left = round((image.width - IMAGE_SIZE) / 2)
    top = round((image.height - IMAGE_SIZE) / 2)
    cropped = image.crop((left, top, left + IMAGE_SIZE, top + IMAGE_SIZE))
    pixels = (np.asarray(cropped, dtype=np.float32) / 255 - MEAN) / STD
    return np.ascontiguousarray(pixels.transpose(2, 0, 1))
