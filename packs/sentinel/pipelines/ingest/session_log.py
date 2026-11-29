# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tee process stdout/stderr (and therefore library logging) into one shareable file."""

from __future__ import annotations

import os
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import TextIO

SESSION_LOG_ENV = "CUGEO_PIPELINE_SESSION_LOG"
_ATTACHED: Path | None = None
_LOG_HANDLE: TextIO | None = None
_ORIGINAL_OUT: TextIO | None = None
_ORIGINAL_ERR: TextIO | None = None
_PREV_ENV: tuple[bool, str] | None = None

_DISABLE = frozenset({"0", "false", "off", "none", "no"})


class _Tee:
    """Write to the original stream and the session log."""

    def __init__(self, primary: TextIO, log: TextIO) -> None:
        self._primary = primary
        self._log = log

    def write(self, data: str) -> int:
        # Click probes streams with b"" to distinguish binary from text streams.
        if not isinstance(data, str):
            raise TypeError("write() argument must be str")
        if not data:
            return 0
        self._primary.write(data)
        self._log.write(data)
        return len(data)

    def flush(self) -> None:
        self._primary.flush()
        self._log.flush()

    def isatty(self) -> bool:
        return self._primary.isatty()

    def fileno(self) -> int:
        return self._primary.fileno()

    @property
    def encoding(self) -> str:
        return getattr(self._primary, "encoding", None) or "utf-8"

    @property
    def errors(self) -> str | None:
        return getattr(self._primary, "errors", None)

    def reconfigure(self, **kwargs: object) -> None:
        reconfigure = getattr(self._primary, "reconfigure", None)
        if callable(reconfigure):
            reconfigure(**kwargs)

    def __getattr__(self, name: str) -> object:
        return getattr(self._primary, name)


def session_logging_disabled() -> bool:
    value = os.environ.get(SESSION_LOG_ENV, "").strip().lower()
    return value in _DISABLE


def default_session_log_path() -> Path:
    """``CUGEO_PIPELINE_SESSION_LOG`` if set, otherwise ``outputs/logs/cugeo-pipeline-<utc>.log``."""
    env = os.environ.get(SESSION_LOG_ENV, "").strip()
    if env and env.lower() not in _DISABLE:
        return Path(env).expanduser()
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    return Path("outputs/logs") / f"cugeo-pipeline-{stamp}.log"


def resolve_session_log_path(explicit: str | Path | None = None) -> Path | None:
    """Return the log path to use, or ``None`` when capture is disabled."""
    if session_logging_disabled() and explicit is None:
        return None
    if explicit is not None:
        return Path(explicit).expanduser()
    env = os.environ.get(SESSION_LOG_ENV, "").strip()
    if env and env.lower() not in _DISABLE:
        return Path(env).expanduser()
    if os.environ.get("PYTEST_CURRENT_TEST"):
        return None
    return default_session_log_path()


def attach_session_log(path: str | Path | None = None) -> Path | None:
    """Duplicate stdout and stderr to *path* (created if needed). Idempotent per path."""
    resolved = resolve_session_log_path(path)
    if resolved is None:
        return None
    global _ATTACHED, _LOG_HANDLE, _ORIGINAL_OUT, _ORIGINAL_ERR, _PREV_ENV
    target = resolved.expanduser().resolve()
    if _ATTACHED == target and _LOG_HANDLE is not None:
        return _ATTACHED
    target.parent.mkdir(parents=True, exist_ok=True)
    handle = target.open("a", encoding="utf-8", buffering=1)
    handle.write(f"\n===== session {datetime.now(UTC).isoformat()} pid={os.getpid()} =====\n")
    handle.flush()
    if _ORIGINAL_OUT is None:
        _ORIGINAL_OUT = sys.stdout
        _ORIGINAL_ERR = sys.stderr
    if _PREV_ENV is None:
        _PREV_ENV = (SESSION_LOG_ENV in os.environ, os.environ.get(SESSION_LOG_ENV, ""))
    sys.stdout = _Tee(_ORIGINAL_OUT, handle)
    sys.stderr = _Tee(_ORIGINAL_ERR, handle)
    os.environ[SESSION_LOG_ENV] = str(target)
    if _LOG_HANDLE is not None:
        _LOG_HANDLE.close()
    _LOG_HANDLE = handle
    _ATTACHED = target
    return target


def detach_session_log() -> None:
    """Restore stdout/stderr. Used by tests; production processes leave the tee in place."""
    global _ATTACHED, _LOG_HANDLE, _ORIGINAL_OUT, _ORIGINAL_ERR, _PREV_ENV
    if _ORIGINAL_OUT is not None:
        sys.stdout = _ORIGINAL_OUT
    if _ORIGINAL_ERR is not None:
        sys.stderr = _ORIGINAL_ERR
    if _LOG_HANDLE is not None:
        _LOG_HANDLE.close()
    if _PREV_ENV is not None:
        present, value = _PREV_ENV
        if present:
            os.environ[SESSION_LOG_ENV] = value
        else:
            os.environ.pop(SESSION_LOG_ENV, None)
    _LOG_HANDLE = None
    _ATTACHED = None
    _ORIGINAL_OUT = None
    _ORIGINAL_ERR = None
    _PREV_ENV = None


__all__ = [
    "SESSION_LOG_ENV",
    "attach_session_log",
    "detach_session_log",
    "default_session_log_path",
    "resolve_session_log_path",
    "session_logging_disabled",
]
