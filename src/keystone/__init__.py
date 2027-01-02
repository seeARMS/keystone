"""Keystone — Local AI Key for UniFi Protect."""

import os

# ONNX Runtime reads this setting at import time.
os.environ.setdefault("ORT_DISABLE_TELEMETRY", "1")

from .brand import APP_NAME, APP_SLUG, APP_VERSION

__all__ = ["APP_NAME", "APP_SLUG", "APP_VERSION", "__version__"]
__version__ = APP_VERSION
