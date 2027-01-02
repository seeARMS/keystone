import os
import subprocess
import sys

import pytest


@pytest.mark.parametrize("package", ["keystone", "keystone_perception"])
@pytest.mark.parametrize("initial", [None, "1", "0"])
def test_telemetry_on_package_import(package: str, initial: str | None) -> None:
    env = os.environ.copy()
    if initial is None:
        env.pop("ORT_DISABLE_TELEMETRY", None)
    else:
        env["ORT_DISABLE_TELEMETRY"] = initial

    script = """
import importlib
import os
import sys

# Block the real runtime even when it is installed.
sys.modules["onnxruntime"] = None
importlib.import_module(sys.argv[1])
assert os.environ["ORT_DISABLE_TELEMETRY"] == sys.argv[2]
"""
    subprocess.run(
        [sys.executable, "-c", script, package, initial or "1"],
        env=env,
        check=True,
        timeout=60,
    )
