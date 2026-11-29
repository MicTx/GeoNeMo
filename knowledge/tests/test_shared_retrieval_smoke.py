# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CI's shared API/SDK smoke uses an approved disposable registry only."""

import importlib.util
import json
import os
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import httpx
import pytest

from geonemo.core.access.security import AccessService
from geonemo.core.config import Settings
from geonemo.knowledge.embedding_retrieval.registry import PostgresRegistry
from geonemo.knowledge.embedding_service import EmbeddingService
from test_embedding_profiles import embedding_adapters, profile
from test_embedding_profiles import system as system_fixture

system = system_fixture
spec = importlib.util.spec_from_file_location(
    "shared_smoke",
    Path(__file__).resolve().parents[2] / "knowledge/scripts/smoke-shared-retrieval.py",
)
smoke = importlib.util.module_from_spec(spec)
spec.loader.exec_module(smoke)


def test_smoke_rejects_production_before_runtime_access(monkeypatch):
    monkeypatch.setenv("GEONEMO_ENVIRONMENT_IDENTITY", "production")
    monkeypatch.setattr("sys.argv", ["smoke"])
    with pytest.raises(AssertionError):
        smoke.main()


def test_postgres_api_sdk_transport_interruption_and_restart(system, tmp_path, monkeypatch, capsys):
    url = os.environ.get("GEONEMO_SHARED_SMOKE_TEST_DATABASE_URL")
    if not url:
        pytest.skip("approved disposable shared retrieval smoke database not configured")
    from psycopg.conninfo import conninfo_to_dict

    assert conninfo_to_dict(url)["dbname"].startswith("issue36_smoke_")
    # Reusing a disposable database must not collide with a previous run whose
    # temporary original-vector directory has already been removed.
    monkeypatch.setattr(smoke, "CORPUS", "ci-shared-" + uuid4().hex)
    registry = PostgresRegistry(url)
    registry.migrate()
    settings = Settings(
        _env_file=None, tools_database_url=url, state_root=tmp_path, auth_enabled=False
    )
    requests = []

    def response(request):
        body = json.loads(request.content)
        requests.append(body)
        return httpx.Response(
            200,
            json={
                "data": [
                    {"index": index, "embedding": [float(index + 1)] * 8}
                    for index in range(len(body["input"]))
                ]
            },
        )

    embedding = EmbeddingService(
        system.inference,
        [
            profile(
                id="local-fixture",
                model_identity="geonemo/synthetic-embedding-fixture",
                dimension=8,
                gateway_id="local",
            )
        ],
        client=httpx.Client(transport=httpx.MockTransport(response)),
        adapters=embedding_adapters(),
    )
    runtime = SimpleNamespace(
        settings=settings,
        access=AccessService(settings, system.store),
        embedding_service=embedding,
        close=lambda: None,
    )
    monkeypatch.setattr(smoke.ServiceRuntime, "from_environment", lambda: runtime)
    monkeypatch.setenv("GEONEMO_ENVIRONMENT_IDENTITY", "isolated-development")
    monkeypatch.setattr("sys.argv", ["smoke"])
    smoke.main()
    first = json.loads(capsys.readouterr().out)
    assert first["status"] == "passed" and first["postgres_recovery"]
    assert first["backend"] == "exact-offline-oracle" and not first["gpu_index_qualified"]
    count = len(requests)
    assert count > 0
    import io

    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(first)))
    monkeypatch.setattr("sys.argv", ["smoke", "--verify-existing"])
    smoke.main()
    second = json.loads(capsys.readouterr().out)
    assert first == second
    assert len(requests) == count
