import numpy as np
import pytest
from PIL import Image

from keystone.color import appearance_signature, classify_person_color, classify_vehicle_color

FULL = (0, 0, 1, 1)


@pytest.mark.parametrize(
    ("color", "rgb"),
    [
        ("black", (22, 22, 24)),
        ("white", (222, 230, 235)),
        ("gray", (130, 137, 135)),
        ("red", (235, 20, 26)),
        ("blue", (35, 90, 160)),
        ("green", (15, 103, 40)),
        ("yellow", (232, 210, 32)),
        ("orange", (250, 145, 15)),
        ("brown", (140, 80, 35)),
        ("purple", (140, 45, 180)),
        ("pink", (240, 135, 175)),
    ],
)
def test_native_colors(color, rgb):
    image = Image.new("RGB", (128, 96), rgb)
    assert classify_person_color(image, FULL) == (color, 100)
    assert classify_vehicle_color(np.asarray(image), FULL) == (color, 100)


@pytest.mark.parametrize(
    ("classify", "band"),
    [
        (classify_vehicle_color, (115, 80, 185, 128)),
        (classify_person_color, (122, 72, 178, 108)),
    ],
)
def test_samples_only_intended_body_region(classify, band):
    image = Image.new("RGB", (400, 200), "white")
    image.paste("blue", band)
    assert classify(image, (0.25, 0.25, 0.5, 0.75)) == ("blue", 100)


def test_ambiguous_or_unavailable_color():
    image = Image.new("RGB", (96, 96), "red")
    image.paste("blue", (48, 0, 96, 96))
    assert classify_vehicle_color(image, FULL) is None
    image.paste("blue", (28, 0, 96, 96))
    name, confidence = classify_vehicle_color(image, FULL)
    assert name == "blue" and 70 < confidence < 95

    ir = np.random.default_rng(123).integers(15, 210, size=(96, 96), dtype=np.uint8)
    assert classify_person_color(Image.fromarray(ir), FULL) is None
    assert appearance_signature(Image.fromarray(ir).convert("RGB"), FULL, "person") is None
    assert appearance_signature(Image.new("RGB", (96, 96), (120, 120, 120)), FULL, "person") is None
    assert classify_person_color(None, FULL) is None
    for box in [(0, 0, 0.23, 1), (-1, 0, 0.1, 1), (0.8, 0, 0.4, 1), (0, 0, float("nan"), 1)]:
        assert classify_vehicle_color(image, box) is None
