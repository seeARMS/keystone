"""Bounded decoding for inline media."""

import base64

IMAGE_LIMIT = 4 * 1024 * 1024
STILL_MAX_EDGE = 4096
STILL_MAX_PIXELS = 4096 * 2160


def decode_media(encoded, limit):
    if not isinstance(encoded, str) or not encoded or len(encoded) > 4 * ((limit + 2) // 3):
        raise ValueError("Invalid inline media")
    data = base64.b64decode(encoded, validate=True)
    if len(data) > limit:
        raise ValueError("Media too large")
    return data


def check_still_size(width, height):
    if max(width, height) > STILL_MAX_EDGE or width * height > STILL_MAX_PIXELS:
        raise ValueError("Still image exceeds raster limits")


def normalize_grayscale_depth(image):
    """Scale 16-bit grayscale samples before Pillow can clip them during conversion."""
    if image.mode in ("I", "I;16", "I;16B", "I;16L", "I;16N"):
        return image.convert("I").point(lambda sample: sample * (1 / 257) + 0.5).convert("L")
    return image
