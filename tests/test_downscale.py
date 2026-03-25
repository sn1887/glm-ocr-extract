from PIL import Image

from glm_extract.pdf_render import downscale_image_if_needed


def test_downscale_image():
    image = Image.new("RGB", (4000, 4000), color="white")
    max_pixels = 8_000_000
    resized, did_resize = downscale_image_if_needed(image, max_pixels)
    assert did_resize is True
    width, height = resized.size
    assert width * height <= max_pixels
