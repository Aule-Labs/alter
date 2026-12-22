"""Run local runtime probes in child processes with bounded cleanup."""

from __future__ import annotations

import subprocess
import time
from collections.abc import Sequence
from dataclasses import dataclass

WORKER_TERMINATE_GRACE_SECONDS = 0.1
WORKER_KILL_GRACE_SECONDS = 0.1
WORKER_CLEANUP_BUDGET_SECONDS = WORKER_TERMINATE_GRACE_SECONDS + WORKER_KILL_GRACE_SECONDS


@dataclass(frozen=True)
class SubprocessOutcome:
    timed_out: bool
    stdout: str | None = None
    return_code: int | None = None
    worker_stopped: bool = True
    termination_attempted: bool = False
    error: str | None = None


def _stop_subprocess(process: subprocess.Popen[str]) -> bool:
    """Terminate a worker, then kill it if it does not exit promptly."""
    if process.poll() is not None:
        return True
    try:
        process.terminate()
    except OSError:
        pass
    try:
        process.communicate(timeout=WORKER_TERMINATE_GRACE_SECONDS)
        return process.poll() is not None
    except subprocess.TimeoutExpired:
        pass
    try:
        process.kill()
    except OSError:
        pass
    try:
        process.communicate(timeout=WORKER_KILL_GRACE_SECONDS)
    except subprocess.TimeoutExpired:
        return False
    return process.poll() is not None


def run_bounded_subprocess(
    command: Sequence[str],
    *,
    input_text: str,
    deadline: float,
) -> SubprocessOutcome:
    """Run a worker until a monotonic deadline, then terminate and kill it."""
    try:
        process = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
        )
    except (OSError, ValueError) as error:
        return SubprocessOutcome(False, error=f"Could not start worker: {type(error).__name__}.")

    try:
        remaining = max(0.0, deadline - time.perf_counter())
        stdout, _ = process.communicate(input=input_text, timeout=remaining)
    except subprocess.TimeoutExpired:
        stopped = _stop_subprocess(process)
        return SubprocessOutcome(True, worker_stopped=stopped, termination_attempted=True)
    except (OSError, ValueError) as error:
        stopped = _stop_subprocess(process)
        return SubprocessOutcome(False, worker_stopped=stopped, error=f"Worker communication failed: {type(error).__name__}.")

    if time.perf_counter() > deadline:
        return SubprocessOutcome(True, stdout=stdout, return_code=process.returncode)
    return SubprocessOutcome(False, stdout=stdout, return_code=process.returncode)
