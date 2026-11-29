# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Report completed Docker cleanup lookups as real reconciler progress."""

from __future__ import annotations

import inspect
from contextvars import ContextVar
from functools import wraps

_progress = ContextVar("geonemo_reconciliation_progress", default=None)
_MARKER = "_geonemo_cleanup_progress"


def install_reconciler(reconciler_type):
    """Patch an already imported class without initializing Platform config."""
    step = reconciler_type.step
    if getattr(step, _MARKER, False):
        return
    if list(inspect.signature(step).parameters) != ["self"] or not callable(
        getattr(reconciler_type, "emit_heartbeat", None)
    ):
        raise RuntimeError("locked Platform cleanup progress contract changed")

    @wraps(step)
    def reconcile(self):
        token = _progress.set(self.emit_heartbeat)
        try:
            return step(self)
        finally:
            _progress.reset(token)

    setattr(reconcile, _MARKER, True)
    reconciler_type.step = reconcile


def install_backend(backend_type):
    """Report a completed lookup only when its calling reconciler is active."""
    terminal = backend_type.check_step_is_terminal
    if getattr(terminal, _MARKER, False):
        return
    if list(inspect.signature(terminal).parameters) != ["self", "job", "step_name", "workspace"]:
        raise RuntimeError("locked Platform cleanup progress contract changed")

    @wraps(terminal)
    def check_terminal(self, job, step_name, workspace):
        result = terminal(self, job, step_name, workspace)
        callback = _progress.get()
        if callback is not None:
            # A completed lookup is progress even when the step is not terminal.
            # A blocked or failed lookup emits nothing and keeps the health limit.
            callback()
        return result

    setattr(check_terminal, _MARKER, True)
    backend_type.check_step_is_terminal = check_terminal


def install(reconciler_type, backend_type):
    """Install on supplied classes, without importing the private framework."""
    install_reconciler(reconciler_type)
    install_backend(backend_type)
