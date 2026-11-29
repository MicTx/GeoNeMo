# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Core health: liveness, readiness probes and the probe registry.

Status history, incidents and monitor cycles are tested in test_status_history.py,
test_status_store.py and test_monitor.py.
"""

from __future__ import annotations

from datetime import UTC, datetime
from types import SimpleNamespace

from geonemo.client.status import (
    HealthResponse,
)
from geonemo.core.api.health import (
    create_health_router,
    runtime_service_probes,
)
from geonemo.core.health import (
    ProbeState,
    probe_gkb_maintenance,
    probe_gkb_projection,
    probe_gkb_writer_set,
    probe_http_endpoint,
)
from geonemo.core.parts import load_parts

NOW = datetime(2026, 8, 15, tzinfo=UTC)


def _endpoint(router, path: str, method: str):
    return next(
        route for route in router.routes if route.path == path and method.upper() in route.methods
    )


def test_liveness_does_not_construct_or_run_probes() -> None:
    called = False

    def forbidden_provider(runtime):
        nonlocal called
        called = True
        raise AssertionError("liveness invoked readiness probes")

    runtime = SimpleNamespace(status_store=None)
    router = create_health_router(probe_provider=forbidden_provider)

    response = _endpoint(router, "/v1/health/live", "GET").endpoint(runtime)

    assert called is False
    parsed = HealthResponse.model_validate(response)
    assert parsed.live is True
    assert parsed.checks == ()


def test_default_runtime_probe_registry_is_declarative_and_complete() -> None:
    touched: list[str] = []

    class Component:
        def ping(self):
            touched.append("ping")
            return True

    runtime = SimpleNamespace(
        settings=SimpleNamespace(
            gkb_projection_enabled=True,
            services_api_endpoint="http://services-api:8000",
            mcp_endpoint="http://services-mcp:8200",
            phoenix_endpoint="http://phoenix:6006",
            status_stale_after_seconds=180,
        ),
        status_store=Component(),
        artifact_catalog=Component(),
        writer_lease=SimpleNamespace(),
        spatial_catalog=Component(),
        vector_store=Component(),
        repository=SimpleNamespace(catalog_orphan_count=lambda: 0),
        # The toolkit's own probes; deploy/tests/test_default_parts_composition.py checks the
        # registry with the parts that ship.
        parts=load_parts(()),
    )

    probes = runtime_service_probes(runtime)

    assert touched == []
    assert {probe.service_id for probe in probes} == {
        "geonemo-services-api",
        "services-mcp",
        "telemetry-postgres",
        "gkb-postgres",
        "gkb-writer-set",
        "catalog-postgres",
        "embedding-retrieval",
        "retrieval-worker",
        "gkb-projection-worker",
        "gkb-maintenance",
        "health-monitor",
        "phoenix",
    }


def test_disabled_gkb_disables_all_gkb_readiness_probes() -> None:
    runtime = SimpleNamespace(
        settings=SimpleNamespace(
            gkb_enabled=False,
            gkb_projection_enabled=True,
            services_api_endpoint="http://services-api:8000",
            mcp_endpoint="http://services-mcp:8200",
            phoenix_endpoint="http://phoenix:6006",
            status_stale_after_seconds=180,
        ),
        status_store=None,
        artifact_catalog=None,
        writer_lease=None,
        spatial_catalog=None,
        vector_store=None,
        repository=None,
    )

    probes = {probe.service_id: probe for probe in runtime_service_probes(runtime)}

    assert probes["gkb-postgres"].enabled is False
    assert probes["gkb-writer-set"].enabled is False
    assert probes["gkb-projection-worker"].enabled is False
    assert probes["gkb-maintenance"].enabled is False


def test_projection_and_maintenance_helpers_return_only_bounded_summaries() -> None:
    class Catalog:
        def projection_health(self):
            return {
                "dead_letters": [],
                "pending_holes": [{"payload": "must not escape"}],
                "workers": [{"heartbeat_at": NOW.isoformat(), "secret": "hidden"}],
            }

    state, detail = probe_gkb_projection(Catalog(), now=NOW)
    assert state is ProbeState.READY
    assert detail == "1 pending item(s) with current worker activity"
    assert "payload" not in detail

    degraded, maintenance_detail = probe_gkb_maintenance(
        SimpleNamespace(catalog_orphan_count=lambda: 4)
    )
    assert degraded is ProbeState.DEGRADED
    assert maintenance_detail == "4 catalog orphan(s) require maintenance"


def test_writer_set_probe_fails_for_competing_owner_without_mutation(tmp_path) -> None:
    from geonemo.knowledge.gkb.writer_lease import FilesystemWriterSetLease

    root = tmp_path / "gkb"
    owner = FilesystemWriterSetLease(
        root,
        writer_set_id="deployment-a",
        ttl_seconds=30,
        refresh_seconds=10,
        clock=lambda: NOW,
    )
    configured = FilesystemWriterSetLease(
        root,
        writer_set_id="deployment-b",
        ttl_seconds=30,
        refresh_seconds=10,
        clock=lambda: NOW,
    )
    owner.ensure_active()
    before = owner.state_path.read_bytes()

    state, detail = probe_gkb_writer_set(configured, now=NOW)

    assert state is ProbeState.FAILED
    assert detail == "canonical root is owned by another active writer set"
    assert owner.state_path.read_bytes() == before
    assert probe_gkb_writer_set(owner, now=NOW) == (
        ProbeState.READY,
        "configured writer set owns the canonical root",
    )


def test_http_probe_streams_without_reading_response_body(monkeypatch) -> None:
    events: list[str] = []

    class Response:
        status_code = 204

        def __enter__(self):
            events.append("response-enter")
            return self

        def __exit__(self, *_):
            events.append("response-exit")

    class Client:
        def __init__(self, **kwargs):
            assert kwargs["follow_redirects"] is False

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return None

        def stream(self, method, url):
            assert method == "GET"
            assert url == "https://user:secret@example.test/health"
            events.append("stream")
            return Response()

    monkeypatch.setattr("geonemo.core.health.httpx.Client", Client)

    state, detail = probe_http_endpoint("https://user:secret@example.test/health")

    assert state is ProbeState.READY
    assert detail == "HTTP 204"
    assert events == ["stream", "response-enter", "response-exit"]
