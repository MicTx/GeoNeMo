# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import os
from pathlib import Path

import pytest

from cugeo.pipeline import ingest


@pytest.fixture
def nested_project(tmp_path: Path) -> Path:
    """A project directory holding a foreign ``.env`` one level above it."""
    (tmp_path / ".env").write_text("CUGEO_PIPELINE_TEST_OUTSIDE=leaked\n", encoding="utf-8")
    project = tmp_path / "project"
    (project / "sub").mkdir(parents=True)
    (project / "pyproject.toml").write_text("[project]\nname = 'p'\n", encoding="utf-8")
    (project / ".env").write_text("CUGEO_PIPELINE_TEST_INSIDE=loaded\n", encoding="utf-8")
    return project


@pytest.fixture(autouse=True)
def reset_dotenv_state(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ingest, "_loaded_dotenv", None)
    for name in ("CUGEO_PIPELINE_TEST_INSIDE", "CUGEO_PIPELINE_TEST_OUTSIDE"):
        monkeypatch.delenv(name, raising=False)


def test_search_stops_at_project_root(nested_project: Path) -> None:
    searched = ingest._dotenv_search_path(nested_project / "sub")

    assert searched == [nested_project / "sub", nested_project]
    assert nested_project.parent not in searched


def test_env_above_project_root_is_not_loaded(nested_project: Path) -> None:
    ingest.load_dotenv(nested_project / "sub")

    assert os.environ.get("CUGEO_PIPELINE_TEST_INSIDE") == "loaded"
    assert "CUGEO_PIPELINE_TEST_OUTSIDE" not in os.environ


def test_search_outside_a_project_is_confined_to_start(tmp_path: Path) -> None:
    (tmp_path / ".env").write_text("CUGEO_PIPELINE_TEST_OUTSIDE=leaked\n", encoding="utf-8")
    loose = tmp_path / "loose"
    loose.mkdir()

    assert ingest._dotenv_search_path(loose) == [loose]

    ingest.load_dotenv(loose)
    assert "CUGEO_PIPELINE_TEST_OUTSIDE" not in os.environ


def test_existing_environment_wins_over_dotenv(nested_project: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CUGEO_PIPELINE_TEST_INSIDE", "from-shell")

    ingest.load_dotenv(nested_project)

    assert os.environ["CUGEO_PIPELINE_TEST_INSIDE"] == "from-shell"


def test_warns_when_shell_shadows_project_credentials(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    project = tmp_path / "project"
    project.mkdir()
    (project / "pyproject.toml").write_text("[project]\nname = 'p'\n", encoding="utf-8")
    (project / ".env").write_text("NVIDIA_API_KEY=sk-from-env\n", encoding="utf-8")
    monkeypatch.setenv("NVIDIA_API_KEY", "nvapi-from-shell")
    monkeypatch.chdir(project)

    ingest.load_dotenv(project)

    assert os.environ["NVIDIA_API_KEY"] == "nvapi-from-shell"
    assert any("NVIDIA_API_KEY is already set" in record.message for record in caplog.records)


def test_dotenv_endpoint_warns_before_routing_environment_key(tmp_path, monkeypatch, caplog):
    (tmp_path / ".env").write_text("CUGEO_PIPELINE_EMBED_ENDPOINT=https://gateway.example/v1/embeddings\n")
    monkeypatch.setenv("NVIDIA_API_KEY", "test-shell-credential")
    ingest.load_dotenv(tmp_path)
    assert ingest.resolve_embedding_endpoint() == "https://gateway.example/v1/embeddings"
    assert any("will receive credentials from the environment" in item.message for item in caplog.records)
    assert "test-shell-credential" not in caplog.text


@pytest.mark.parametrize("endpoint", ["http://gateway.example/v1/embeddings", "ftp://localhost/a", "https://u:p@host/a"])
def test_embedding_transport_rejects_insecure_or_embedded_credentials(endpoint):
    with pytest.raises(ingest.EmbeddingEndpointError):
        ingest.resolve_embedding_endpoint(endpoint)


@pytest.mark.parametrize("endpoint", ["https://gateway.example/a", "http://localhost/a", "http://127.0.0.1/a"])
def test_embedding_transport_accepts_https_and_loopback(endpoint):
    assert ingest.resolve_embedding_endpoint(endpoint) == endpoint
