# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared fixtures for the server's tests, which live in each part's tests/ folder.

The root pyproject.toml configures pytest for the server and its parts, so these fixtures
apply to every test folder it lists. Existing functional fixtures run in explicit isolated
mode; security fixtures opt in. Pytest runs from the repository root that are not the
server's, such as the maritime pack's skill tests, load this file too, in an environment
without the server: each fixture then does nothing it cannot.
"""

import pytest


def pytest_collect_directory(path, parent):
    """Collect each server folder as a plain folder, not as a test package.

    The server's folders are import packages under other names: core/ is geonemo.core and
    reference/orchestration/agent-service/ is geonemo.reference.orchestration.agent_service.
    Pytest would import such a folder's __init__.py again under the folder's own name, which
    fails on a relative import and puts the folder's parent on sys.path. The tests below
    these folders are plain folders that import the installed packages.
    """
    if (path / "__init__.py").is_file() and not (path.parent / "__init__.py").is_file():
        return pytest.Dir.from_parent(parent, path=path)
    return None


@pytest.fixture(autouse=True)
def isolated_functional_access(monkeypatch, request):
    if request.module.__name__ != "test_private_access":
        monkeypatch.setenv("GEONEMO_AUTH_ENABLED", "0")


@pytest.fixture(autouse=True)
def api_diagnostics_stay_offline(monkeypatch):
    """API lifespans must not install a process-wide exporter to the host's Phoenix.

    Trace contract tests use explicit in-memory exporters or a local collector;
    initialization tests can explicitly enable this existing setting themselves.
    """
    monkeypatch.setenv("GEONEMO_TRACING_ENABLED", "0")


@pytest.fixture(autouse=True)
def hosted_agent_exports_stay_offline(monkeypatch):
    """Exercise real root creation without contacting any configured OTLP service."""
    try:
        from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
            InMemorySpanExporter,
        )

        from geonemo.reference.orchestration.agent_service.trace_export import (
            AgentTraceExporter,
        )
    except ImportError:
        # No agent service here (a skills environment, or a deployment without the part).
        yield
        return

    exporters = []

    def exporter(endpoint, project):
        result = AgentTraceExporter(endpoint, project, exporter=InMemorySpanExporter())
        exporters.append(result)
        return result

    monkeypatch.setattr(
        "geonemo.reference.orchestration.agent_service.platform.AgentTraceExporter", exporter
    )
    yield
    for result in exporters:
        result.close()
