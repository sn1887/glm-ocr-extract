from __future__ import annotations

import math
from io import BytesIO
from typing import Tuple

import fitz
from PIL import Image


def render_page_to_image(page: fitz.Page, dpi: int) -> Image.Image:
    matrix = fitz.Matrix(dpi / 72, dpi / 72)
    pix = page.get_pixmap(matrix=matrix, alpha=False)
    mode = "RGB" if pix.n < 5 else "CMYK"
    image = Image.frombytes(mode, (pix.width, pix.height), pix.samples)
    if mode != "RGB":
        image = image.convert("RGB")
    return image


def downscale_image_if_needed(
    image: Image.Image, max_pixels: int
) -> Tuple[Image.Image, bool]:
    width, height = image.size
    total_pixels = width * height
    if total_pixels <= max_pixels:
        return image, False
    scale = math.sqrt(max_pixels / total_pixels)
    new_size = (max(1, int(width * scale)), max(1, int(height * scale)))
    resized = image.resize(new_size, resample=Image.LANCZOS)
    return resized, True


def image_to_png_bytes(image: Image.Image) -> bytes:
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()
