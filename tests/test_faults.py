"""A native crash leaves every thread's Python stack in the log (storeguard.faults)."""

from __future__ import annotations

import faulthandler
import io
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

import storeguard
from storeguard import cli, faults

SRC = str(Path(storeguard.__file__).resolve().parent.parent)


def _no_core_dump() -> None:
    import resource

    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX signals")
def test_segfault_prints_every_threads_stack() -> None:
    script = textwrap.dedent(
        """
        import faulthandler, threading, time
        from storeguard.faults import enable_crash_traces

        def camera_reader():
            time.sleep(60)

        assert enable_crash_traces()
        threading.Thread(target=camera_reader, daemon=True).start()
        time.sleep(0.2)
        faulthandler._sigsegv()
        """
    )
    env = {k: v for k, v in os.environ.items() if k != "PYTHONFAULTHANDLER"}
    env["PYTHONPATH"] = SRC
    out = subprocess.run(
        [sys.executable, "-c", script], env=env, capture_output=True, text=True,
        timeout=60, preexec_fn=_no_core_dump,
    )
    assert out.returncode == -11  # still dies of SIGSEGV: systemd restarts it as before
    assert "Segmentation fault" in out.stderr
    assert "Current thread" in out.stderr  # the crashing thread is marked...
    assert "camera_reader" in out.stderr  # ...and the others are listed too


def test_cli_turns_crash_traces_on_first(monkeypatch) -> None:
    calls = []
    monkeypatch.setattr(faults, "enable_crash_traces", lambda: calls.append(1) or True)
    with pytest.raises(SystemExit):
        cli.main(["--version"])
    assert calls == [1]


def test_detector_helper_turns_crash_traces_on(monkeypatch) -> None:
    from storeguard import detector

    calls = []
    monkeypatch.setattr(detector, "enable_crash_traces", lambda: calls.append(1) or True)

    class Pipe:
        sent: list = []

        def send(self, msg) -> None:
            self.sent.append(msg)

    rep = Pipe()
    # No such shared memory: the helper reports the failure and returns.
    detector._model_process_main(None, rep, "storeguard-test-no-such-shm", 3, "x.pt", "cpu", 32, "off")
    assert calls == [1]
    assert rep.sent and rep.sent[0][0] == "failed"


def test_keeps_an_existing_setting(monkeypatch) -> None:
    monkeypatch.setattr(faulthandler, "is_enabled", lambda: True)
    monkeypatch.setattr(faulthandler, "enable", lambda **k: pytest.fail("re-enabled"))
    assert faults.enable_crash_traces() is True


def test_stderr_without_a_file_descriptor_is_not_an_error(monkeypatch) -> None:
    monkeypatch.setattr(faulthandler, "is_enabled", lambda: False)
    monkeypatch.setattr(sys, "stderr", io.StringIO())
    assert faults.enable_crash_traces() is False
