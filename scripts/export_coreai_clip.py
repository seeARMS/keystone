# /// script
# requires-python = "==3.13.*"
# dependencies = [
#   "coreai-torch==0.4.4",
#   "huggingface-hub>=1.5,<2",
#   "numpy>=2.3,<3",
#   "onnxruntime==1.32.0",
#   "torch==2.13.0",
#   "transformers==5.12.1",
# ]
# ///
"""Export and verify Keystone's CLIP ViT-L/14 image encoder for Apple Core AI."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import os
import platform
from pathlib import Path
from tempfile import TemporaryDirectory

# ONNX Runtime reads this setting at import time.
os.environ.setdefault("ORT_DISABLE_TELEMETRY", "1")

import numpy as np
import onnxruntime as ort
import torch
from huggingface_hub import hf_hub_download, snapshot_download
from transformers import CLIPVisionModelWithProjection

PYTORCH_REPO = "openai/clip-vit-large-patch14"
PYTORCH_REVISION = "32bd64288804d66eefd0ccbe215aa642df71cc41"
PYTORCH_SHA256 = {
    "config.json": "8a09b467700c58138c29d53c605b34ebc69beaadd13274a8a2af8ad2c2f4032a",
    "model.safetensors": "a2bf730a0c7debf160f7a6b50b3aaf3703e7e88ac73de7a314903141db026dcb",
}
ONNX_REPO = "Xenova/clip-vit-large-patch14"
ONNX_REVISION = "c307790166907339eed5a9a53a249af534102536"
ONNX_SHA256 = "ff49f8aa57c7abfd26e382eb083e4dbf988505223a9bd3767dbfd4e729206709"
IMAGE_SHAPE = (3, 224, 224)
EMBEDDING_DIM = 768
MAX_BATCH = 16
MIN_COSINE = 0.9999


class VisionEncoder(torch.nn.Module):
    def __init__(self, model: CLIPVisionModelWithProjection) -> None:
        super().__init__()
        self.model = model

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        return self.model(pixel_values=pixel_values.to(torch.float16)).image_embeds.float()


def verify_hash(path: Path, expected: str) -> None:
    with path.open("rb") as file:
        actual = hashlib.file_digest(file, "sha256").hexdigest()
    if actual != expected:
        raise ValueError(f"SHA-256 mismatch for {path}")


def export_encoder(checkpoint: Path, asset: Path) -> None:
    from coreai_torch import TorchConverter, get_decomp_table

    model, load_info = CLIPVisionModelWithProjection.from_pretrained(
        checkpoint, dtype=torch.float16, local_files_only=True, output_loading_info=True
    )
    if load_info["missing_keys"] or load_info["mismatched_keys"]:
        raise ValueError("The checkpoint did not supply all CLIP image encoder weights")
    encoder = VisionEncoder(model).eval()
    sample = torch.zeros((2, *IMAGE_SHAPE), dtype=torch.float32)
    batch = torch.export.Dim("batch", min=1, max=MAX_BATCH)
    with torch.no_grad():
        exported = torch.export.export(encoder, (sample,), dynamic_shapes=({0: batch},))
        exported = exported.run_decompositions(get_decomp_table())
    converter = TorchConverter(mode=TorchConverter.Mode.RELEASE)
    converter.add_exported_program(
        exported, input_names=["pixel_values"], output_names=["image_embeds"]
    )
    converter.to_coreai().save_asset(asset)


async def verify_encoder(asset: Path, reference_path: Path) -> None:
    from coreai.runtime import AIModel, ComputeUnitKind, NDArray, SpecializationOptions

    if not SpecializationOptions.is_supported():
        raise RuntimeError("The OS Core AI runtime is required to verify the export")
    options = SpecializationOptions.from_preferred_compute_unit_kind(ComputeUnitKind.gpu())
    model = await AIModel.load(asset, options)
    predict = model.load_function("main")
    session_options = ort.SessionOptions()
    session_options.intra_op_num_threads = 4
    reference = ort.InferenceSession(
        reference_path, sess_options=session_options, providers=["CPUExecutionProvider"]
    )
    inputs = np.random.default_rng(42).standard_normal((MAX_BATCH, *IMAGE_SHAPE), dtype=np.float32)
    for count in (1, 2, MAX_BATCH):
        batch = inputs[:count]
        result = await predict({"pixel_values": NDArray(batch)})
        vectors = result["image_embeds"].numpy()
        if vectors.shape != (count, EMBEDDING_DIM) or not np.isfinite(vectors).all():
            raise ValueError(f"Invalid Core AI embeddings for batch size {count}")
        expected = reference.run(["image_embeds"], {"pixel_values": batch})[0]
        cosine = np.einsum("ij,ij->i", vectors, expected) / (
            np.linalg.norm(vectors, axis=1) * np.linalg.norm(expected, axis=1)
        )
        if not np.isfinite(cosine).all() or cosine.min() < MIN_COSINE:
            raise ValueError(
                f"Core AI and ONNX embeddings diverged for batch size {count}: {cosine}"
            )
        print(f"Batch {count} minimum cosine with ONNX fp32: {cosine.min():.7f}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="path for the new .aimodel package")
    parser.add_argument(
        "--checkpoint", type=Path, help="reuse the pinned PyTorch checkpoint directory"
    )
    parser.add_argument(
        "--onnx-model", type=Path, help="reuse Keystone's pinned fp32 vision_model.onnx"
    )
    args = parser.parse_args()
    if (
        platform.system() != "Darwin"
        or platform.machine() != "arm64"
        or int(platform.mac_ver()[0].split(".")[0]) < 27
    ):
        parser.error("Apple Silicon and macOS 27 or later are required")
    output = args.output.expanduser().resolve()
    if output.suffix != ".aimodel" or output.exists():
        parser.error("output must be a new path ending in .aimodel")

    checkpoint = args.checkpoint or Path(
        snapshot_download(
            PYTORCH_REPO, revision=PYTORCH_REVISION, allow_patterns=list(PYTORCH_SHA256)
        )
    )
    for filename, digest in PYTORCH_SHA256.items():
        verify_hash(checkpoint / filename, digest)
    reference = args.onnx_model or Path(
        hf_hub_download(ONNX_REPO, "onnx/vision_model.onnx", revision=ONNX_REVISION)
    )
    verify_hash(reference, ONNX_SHA256)

    # coreai-core 1.0.0 can misidentify its own wheel as a development install.
    os.environ["USE_OS_COREAI"] = "1"
    os.environ.pop("USE_LOCAL_COREAI", None)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temporary:
        asset = Path(temporary) / output.name
        export_encoder(checkpoint, asset)
        asyncio.run(verify_encoder(asset, reference))
        asset.rename(output)
    print(f"Verified Core AI encoder saved to {output}")


if __name__ == "__main__":
    main()
