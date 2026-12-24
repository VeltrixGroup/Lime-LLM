"""Leave a trace when the process dies inside native code.

A crash in a C library (OpenCV, FFmpeg, TensorRT, torch, ...) kills the
process with SIGSEGV and Python prints nothing: the service log only shows
``code=dumped, status=11/SEGV`` and a restart. With :mod:`faulthandler` on,
the dying process first writes every Python thread's stack to stderr, which
systemd keeps in the journal (``journalctl -u storeguard``): it names the
Python line each thread was on, and the one marked "Current thread" is the
one that crashed. If no thread is marked, the crash was in a thread that
runs no Python at all, such as an FFmpeg decoder thread. The process still
dies afterwards, so systemd restarts it as before.
"""

from __future__ import annotations

import faulthandler


def enable_crash_traces() -> bool:
    """Print all threads' Python stacks to stderr on a fatal signal.

    Kept as it is if already on (``PYTHONFAULTHANDLER=1``, ``-X faulthandler``
    or pytest). ``False`` when stderr has no file descriptor to write to
    (e.g. captured by a test runner, or ``None`` under ``pythonw``).
    """
    if faulthandler.is_enabled():
        return True
    try:
        faulthandler.enable(all_threads=True)
    except (AttributeError, OSError, RuntimeError, ValueError):
        return False
    return True
