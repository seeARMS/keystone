"""Retrieve listening sockets owned by launchd."""

import ctypes
import errno
import os
import socket
import sys

AIPORT_SOCKET = "aiport-https"
LIBSYSTEM = "/usr/lib/libSystem.B.dylib"


def activated_sockets(name: str) -> list[socket.socket]:
    if sys.platform != "darwin":
        return []

    libc = ctypes.CDLL(LIBSYSTEM)
    activate = libc.launch_activate_socket
    activate.argtypes = (
        ctypes.c_char_p,
        ctypes.POINTER(ctypes.POINTER(ctypes.c_int)),
        ctypes.POINTER(ctypes.c_size_t),
    )
    activate.restype = ctypes.c_int
    libc.free.argtypes = (ctypes.c_void_p,)
    libc.free.restype = None
    descriptors = ctypes.POINTER(ctypes.c_int)()
    count = ctypes.c_size_t()
    error = activate(name.encode(), ctypes.byref(descriptors), ctypes.byref(count))
    if error in (errno.ENOENT, errno.ESRCH):
        return []
    if error:
        raise OSError(error, f"launchd socket {name}: {os.strerror(error)}")
    try:
        remaining = list(reversed(descriptors[:count.value]))
    finally:
        libc.free(descriptors)

    sockets = []
    try:
        while remaining:
            fd = remaining[-1]
            os.set_inheritable(fd, False)
            sockets.append(socket.socket(fileno=fd))
            remaining.pop()
        return sockets
    except BaseException:
        for sock in sockets:
            sock.close()
        for fd in remaining:
            os.close(fd)
        raise
