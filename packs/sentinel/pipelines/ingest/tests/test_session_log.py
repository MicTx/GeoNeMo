# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import logging
import sys

from cugeo.pipeline.session_log import SESSION_LOG_ENV, attach_session_log, detach_session_log


def test_attach_session_log_captures_stdout_stderr_and_logging(tmp_path, monkeypatch) -> None:
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    log_path = tmp_path / "session.log"
    logger = logging.getLogger("cugeo.pipeline.session-test")
    handler = None
    try:
        attached = attach_session_log(log_path)
        handler = logging.StreamHandler(sys.stderr)
        logger.addHandler(handler)
        assert attached == log_path.resolve()
        print("hello-stdout")
        print("hello-stderr", file=sys.stderr)
        logger.warning("hello-log")
        sys.stdout.flush()
        sys.stderr.flush()
    finally:
        if handler is not None:
            logger.removeHandler(handler)
        detach_session_log()

    text = log_path.read_text(encoding="utf-8")
    assert "hello-stdout" in text
    assert "hello-stderr" in text
    assert "hello-log" in text


def test_env_off_skips_default_attach(monkeypatch, tmp_path) -> None:
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv(SESSION_LOG_ENV, "off")
    assert attach_session_log() is None
    assert not (tmp_path / "outputs" / "logs").exists()


def test_click_help_output_with_session_logging(tmp_path, monkeypatch):
    """Click must identify the tee as text even when its binary probe is empty."""
    import click

    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    path = tmp_path / "click.log"
    try:
        attach_session_log(path)
        click.echo("Usage: cugeo-pipeline [OPTIONS] COMMAND [ARGS]...")
        sys.stdout.flush()
    finally:
        detach_session_log()
    assert "Usage: cugeo-pipeline" in path.read_text()
