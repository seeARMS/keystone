import base64
import io

import pytest
from PIL import Image

from keystone_perception import select_quiet_frame


def frames(*levels, format=None):
    result = []
    for i, level in enumerate(levels):
        image = Image.new("L", (96, 96), level)
        frame = {"timestamp_ms": i * 100}
        if format:
            output = io.BytesIO()
            image.resize((192, 160)).save(output, format)
            frame["image_base64"] = base64.b64encode(output.getvalue()).decode()
        else:
            frame["luma_base64"] = base64.b64encode(image.tobytes()).decode()
        result.append(frame)
    return result


@pytest.mark.parametrize("format", [None, "JPEG", "PNG"])
def test_quiet_middle(format):
    assert select_quiet_frame(frames(80, 72, 80, format=format)) == {
        "quiet": True,
        "selected_index": 1,
        "selected_timestamp_ms": 100,
        "pair_block_changes": [[8.0] * 144] * 2,
        "max_excess": 0.0,
    }


@pytest.mark.parametrize("levels", [(9, 0, 0), (0, 0, 9), (0, 9)])
def test_motion_rejects(levels):
    result = select_quiet_frame(frames(*levels))
    assert result["quiet"] is False
    assert result["selected_index"] is result["selected_timestamp_ms"] is None
    assert result["max_excess"] == 1


def test_two_frames():
    pair = frames(0, 8)
    result = select_quiet_frame(pair)
    assert result["quiet"] and result["selected_index"] == result["selected_timestamp_ms"] == 0
    strict = select_quiet_frame(pair, require_bracketing=True)
    assert not strict["quiet"] and strict["selected_index"] is None


@pytest.mark.parametrize(
    "levels,index", [((0, 0, 0, 0), 2), ((0, 0, 0, 0, 0), 3), ((0, 0, 0, 9, 9), 1)]
)
def test_newest_bracket(levels, index):
    result = select_quiet_frame(frames(*levels))
    assert result["selected_index"] == index
    assert result["max_excess"] == (1 if 9 in levels else 0)


@pytest.mark.parametrize("noisy,calm,quiet", [(28, 8, True), (29, 8, False), (28, 9, False)])
def test_local_thresholds(noisy, calm, quiet):
    sequence = frames(0, 0, 0)
    middle = Image.new("L", (96, 96))
    # Half a block at twice the threshold exercises the mean and row-major ordering.
    middle.paste(noisy * 2, (16, 8, 20, 16))
    middle.paste(calm, (24, 8, 32, 16))
    sequence[1]["luma_base64"] = base64.b64encode(middle.tobytes()).decode()
    baseline = [0] * 144
    baseline[14] = 16
    result = select_quiet_frame(sequence, baseline)
    assert result["quiet"] is quiet
    assert result["pair_block_changes"][0][14:16] == [noisy, calm]


def test_16_bit_png_preserves_motion():
    sequence = []
    for i, level in enumerate((64, 192)):
        output = io.BytesIO()
        Image.new("I;16", (96, 96), level * 257).save(output, "PNG")
        sequence.append(
            {"timestamp_ms": i, "image_base64": base64.b64encode(output.getvalue()).decode()}
        )
    assert select_quiet_frame(sequence) == select_quiet_frame(frames(64, 192))
