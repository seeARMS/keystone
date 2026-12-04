"""Shared hardware diagnostics for the daemon and doctor."""

from __future__ import annotations

import os
import sys
from typing import TYPE_CHECKING, Any

from .hw_probe import (
    probe_gpu_device_files,
    probe_render_nodes,
    probe_vaapi_device,
    probe_video_decode,
    vaapi_candidates,
)
from .ort_runtime import (
    OPENVINO_EP,
    available_providers,
    openvino_targets_gpu,
    probe_openvino_status,
)

if TYPE_CHECKING:
    from .config import AccelerationConfig


def acceleration_diagnostics(accel: AccelerationConfig, ffmpeg_path: str) -> dict[str, Any]:
    nodes = probe_render_nodes()
    gpu_nodes = probe_gpu_device_files()
    providers = available_providers()
    hints = []
    devices: tuple[tuple[str, str], ...] | None = None
    if not accel.enabled:
        backend, device = None, None
    else:
        mode = accel.ffmpeg_hwaccel
        backend, device = probe_video_decode(ffmpeg_path, mode, accel.ffmpeg_device)

        spec = accel.openvino_device.upper()
        wants_openvino = accel.provider == "openvino" or (accel.provider == "auto" and OPENVINO_EP in providers)
        wants_openvino_gpu = wants_openvino and (spec == "AUTO" or openvino_targets_gpu(spec))
        if accel.provider == "openvino" and OPENVINO_EP not in providers:
            hints.append("Install Keystone's OpenVINO extra in the runtime environment to enable the ONNX Runtime provider.")
        elif wants_openvino:
            probe = probe_openvino_status()
            devices = probe.devices
            if probe.crashed:
                hints.append(
                    f"{probe.error}. Falling back to CPU. On older Intel GPUs (Gen 9/9.5 such as UHD 630) "
                    "or incompatible runtimes, use CPU mode (KEYSTONE_ACCEL=cpu or acceleration.enabled: false)."
                )
            elif devices is None:
                hints.append(
                    "Keystone could not enumerate OpenVINO devices. Check that the OpenVINO Python package "
                    "can load in the runtime environment."
                )

        if sys.platform == "linux":
            needs_dri = mode == "vaapi" or (accel.provider == "openvino" and wants_openvino_gpu)
            if needs_dri and not nodes and not probe_vaapi_device(accel.ffmpeg_device):
                hints.append("No /dev/dri render nodes found. Check the host GPU driver and pass the render device through to the container or VM.")

            candidates = vaapi_candidates(mode, accel.ffmpeg_device)
            for node in nodes:
                decode_needs_node = not backend and (node.path in candidates or (mode == "auto" and not candidates))
                if not node.accessible and (wants_openvino_gpu or decode_needs_node):
                    hints.append(
                        f"{node.path} requires read/write access. Give the Keystone process access via "
                        f"the render node's owning group (GID {node.gid})."
                    )

            if (
                wants_openvino_gpu and devices and all(device_id == "CPU" for device_id, _ in devices)
                and any(node.accessible and node.vendor == "Intel" for node in nodes)
            ):
                hints.append(
                    "OpenVINO sees only CPU despite an accessible Intel render node. "
                    "Check for intel-opencl-icd or libze-intel-gpu1 in Keystone's runtime environment."
                )

            if not backend:
                if any(probe_vaapi_device(path) for path in candidates):
                    hints.append(
                        "FFmpeg could not initialize VA-API on an accessible render node. "
                        "Check FFmpeg's VA-API support and install the matching userspace driver "
                        "(intel-media-va-driver for recent Intel GPUs or mesa-va-drivers for AMD)."
                    )
                elif candidates and nodes and not os.path.exists(accel.ffmpeg_device):
                    hints.append(f"{accel.ffmpeg_device} is missing. Set acceleration.ffmpeg_device to an accessible render node.")
        elif mode == "vaapi":
            hints.append("Keystone's VA-API decode requires Linux. Set acceleration.ffmpeg_hwaccel to auto to select the platform backend.")

        if (mode == "videotoolbox" or (mode == "auto" and sys.platform == "darwin")) and not backend:
            hints.append("VideoToolbox requires macOS and an FFmpeg build that lists videotoolbox in ffmpeg -hwaccels.")

    return {
        "openvinoDevices": [{"id": device_id, "name": name} for device_id, name in devices or ()],
        "hardware": {
            "renderNodes": [
                {
                    "path": node.path, "accessible": node.accessible, "gid": node.gid,
                    "vendor": node.vendor, "vendorId": node.vendor_id, "deviceId": node.device_id,
                }
                for node in nodes
            ],
            "gpuDeviceFiles": list(gpu_nodes),
            "videoDecode": {"ready": backend is not None, "backend": backend or "software", "device": device},
        },
        "diagnostics": hints,
    }
