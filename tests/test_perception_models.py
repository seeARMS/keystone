from importlib.metadata import entry_points

from keystone_perception.onnx_adapters import ClipOnnxEmbedder, YoloxOnnxDetector

from keystone.aiport_detector import YoloxDetector
from keystone.embedder import CLIP_DIM
from keystone.embedder import ClipOnnxEmbedder as KeystoneClip
from keystone.perception_models import local_models


def test_local_models_wrap_keystone_yolox_and_clip_without_loading_them(tmp_path):
    models = local_models(tmp_path)
    detector = models["detectors"]["yolox"]()
    embedder = models["embedders"]["clip"]()
    assert isinstance(detector, YoloxOnnxDetector) and isinstance(detector.detector, YoloxDetector)
    assert detector.detector.model_path == tmp_path / "yolox" / "yolox_m.onnx"
    assert isinstance(embedder, ClipOnnxEmbedder) and isinstance(embedder.model, KeystoneClip)
    assert embedder.dimensions == CLIP_DIM and embedder.model.quantization == "int8"
    assert not any(tmp_path.iterdir())  # weights download on first use, not here


def test_local_models_entry_point_is_registered():
    names = {ep.value for ep in entry_points(group="keystone_perception.local_models")}
    assert "keystone.perception_models:local_models" in names
