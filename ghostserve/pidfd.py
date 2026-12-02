"""Linux pidfd bindings for Python builds compiled against older kernel headers."""

import ctypes
import os
import platform
import signal


def _syscall(number, *args):
    if platform.system() != "Linux" or platform.machine() not in ("x86_64", "aarch64"):
        raise OSError("pidfd syscall ABI unavailable")
    libc = ctypes.CDLL(None, use_errno=True)
    result = libc.syscall(number, *args)
    if result == -1:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error))
    return result


def open_pid(pid):
    if hasattr(os, "pidfd_open"):
        return os.pidfd_open(pid)
    return _syscall(434, pid, 0)


def send(fd, sig):
    if hasattr(signal, "pidfd_send_signal"):
        return signal.pidfd_send_signal(fd, sig)
    return _syscall(424, fd, sig, ctypes.c_void_p(), 0)
