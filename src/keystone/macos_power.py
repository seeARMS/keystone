"""Keep macOS awake while the daemon is running."""

import ctypes
import logging
import os
import sys
from contextlib import contextmanager

from .brand import APP_NAME, env_var

LOG = logging.getLogger(__name__)
FRAMEWORKS = "/System/Library/Frameworks"


@contextmanager
def prevent_idle_sleep():
    if sys.platform != "darwin" or os.environ.get(
        env_var("MACOS_PREVENT_SLEEP"), "true"
    ).strip().lower() in {"0", "false", "no", "off"}:
        yield
        return

    assertion = ctypes.c_uint32()
    try:
        cf = ctypes.CDLL(f"{FRAMEWORKS}/CoreFoundation.framework/CoreFoundation")
        iokit = ctypes.CDLL(f"{FRAMEWORKS}/IOKit.framework/IOKit")
        cf.CFStringCreateWithCString.argtypes = (ctypes.c_void_p, ctypes.c_char_p, ctypes.c_uint32)
        cf.CFStringCreateWithCString.restype = ctypes.c_void_p
        cf.CFRelease.argtypes = (ctypes.c_void_p,)
        cf.CFRelease.restype = None
        iokit.IOPMAssertionCreateWithName.argtypes = (
            ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32)
        )
        iokit.IOPMAssertionRelease.argtypes = (ctypes.c_uint32,)

        strings = []
        try:
            for value in (b"PreventUserIdleSystemSleep", f"{APP_NAME} Protect connections".encode()):
                ref = cf.CFStringCreateWithCString(None, value, 0x08000100)  # UTF-8
                if not ref:
                    raise OSError("Could not allocate power assertion string")
                strings.append(ref)
            result = iokit.IOPMAssertionCreateWithName(
                strings[0], 255, strings[1], ctypes.byref(assertion)
            )
            if result:
                assertion.value = 0
                raise OSError(f"IOPMAssertionCreateWithName returned {result:#x}")
        finally:
            for ref in strings:
                cf.CFRelease(ref)
    except (AttributeError, OSError) as exc:
        LOG.warning("Could not prevent macOS idle sleep: %s", exc)

    try:
        yield
    finally:
        if assertion.value:
            iokit.IOPMAssertionRelease(assertion)
