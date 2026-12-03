"""Read Darwin host memory counters without spawning vm_stat."""

import ctypes as ct
import os
from functools import cache

from .launchd import LIBSYSTEM


class _VMStatistics(ct.Structure):
    # Prefix of vm_statistics64 through HOST_VM_INFO64_REV1.
    _fields_ = [
        ("free", ct.c_uint32),
        ("active", ct.c_uint32),
        ("inactive", ct.c_uint32),
        ("wired", ct.c_uint32),
        ("counters", ct.c_uint64 * 9),
        ("purgeable", ct.c_uint32),
        ("speculative", ct.c_uint32),
        ("compression_counters", ct.c_uint64 * 4),
        ("compressed", ct.c_uint32),
        ("throttled", ct.c_uint32),
        ("external", ct.c_uint32),
        ("internal", ct.c_uint32),
        ("uncompressed", ct.c_uint64),
    ]


@cache
def _host_memory_api():
    libc = ct.CDLL(LIBSYSTEM, use_errno=True)
    libc.sysctlbyname.argtypes = (
        ct.c_char_p, ct.c_void_p, ct.POINTER(ct.c_size_t), ct.c_void_p, ct.c_size_t,
    )
    libc.mach_host_self.restype = ct.c_uint32
    libc.host_statistics64.argtypes = (
        ct.c_uint32, ct.c_int, ct.c_void_p, ct.POINTER(ct.c_uint32),
    )
    libc.mach_port_deallocate.argtypes = (ct.c_uint32, ct.c_uint32)

    total = ct.c_uint64()
    size = ct.c_size_t(ct.sizeof(total))
    if libc.sysctlbyname(b"hw.memsize", ct.byref(total), ct.byref(size), None, 0) or not total.value:
        raise OSError("Could not read hw.memsize")
    return libc, total.value, os.sysconf("SC_PAGE_SIZE")


def memory_percent() -> float:
    libc, total, page_size = _host_memory_api()
    vm = _VMStatistics()
    count = ct.c_uint32(ct.sizeof(vm) // ct.sizeof(ct.c_int))
    host = libc.mach_host_self()
    try:
        if libc.host_statistics64(host, 4, ct.byref(vm), ct.byref(count)):
            raise OSError("Could not read HOST_VM_INFO64")
    finally:
        libc.mach_port_deallocate(ct.c_uint32.in_dll(libc, "mach_task_self_"), host)
    used = (vm.active + vm.wired + vm.compressed) * page_size
    return round(min(100.0, 100.0 * used / total), 1)
