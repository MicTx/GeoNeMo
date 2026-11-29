# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Probe-free liveness, injected readiness, and bounded status history routes."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from datetime import UTC, datetime, timedelta
from typing import Annotated, Any, Literal

from fastapi import APIRouter, HTTPException, Path, Query
from fastapi.responses import JSONResponse

from geonemo.client.operational_records import MAX_QUERY_OFFSET, normalize_time_range, parse_utc
from geonemo.client.status import (
    HealthResponse,
    IncidentPage,
    ServiceHistory,
    ServiceHistoryDetail,
    StatusSummary,
)

from ..health import (
    MAX_INCIDENT_RANGE_DAYS,
    ProbeState,
    ServiceObservation,
    ServiceProbe,
    StatusStore,
    probe_component,
    probe_gkb_maintenance,
    probe_gkb_projection,
    probe_gkb_writer_set,
    probe_http_endpoint,
    readiness_payload,
    rollup_status,
    run_probes,
)
from ..heartbeats import probe_process
from ..parts import runtime_parts
from .deps import RuntimeDep

StoreResolver = Callable[[Any], StatusStore | None]
ProbeProvider = Callable[[Any], Sequence[ServiceProbe]]
Clock = Callable[[], datetime]
_WINDOWS = {
    "24h": timedelta(hours=24),
    "7d": timedelta(days=7),
    "30d": timedelta(days=30),
}
# Retained observations remain queryable, but retired services are not live status.
_RETIRED_SERVICE_IDS = frozenset({"litellm"})


def _store(runtime: Any, resolver: StoreResolver | None) -> StatusStore | None:
    try:
        return resolver(runtime) if resolver is not None else runtime.status_store
    except Exception:  # noqa: BLE001 - status recording is best effort
        return None


def _required_store(runtime: Any, resolver: StoreResolver | None) -> StatusStore:
    store = _store(runtime, resolver)
    if store is None:
        raise HTTPException(status_code=503, detail="status store is unavailable")
    return store


def _report(runtime: Any, exc: BaseException, operation: str) -> None:
    reporter = getattr(runtime, "error_reporter", None)
    if reporter is not None:
        reporter.capture(exc, component="status-api", operation=operation)


def _retrieval_probe(runtime):
    if getattr(runtime, "retrieval_host", None) is None:
        return ProbeState.FAILED, "retrieval runtime unavailable"
    client = getattr(runtime, "_retrieval_client", None)
    if client is None:
        return ProbeState.FAILED, "retrieval backend probe unavailable"
    client.list_collections(timeout=5)
    return ProbeState.READY, "retrieval backend query succeeded"


_API_PROCESS_NAMES = {"agent-service": "Agent Service API", "monitoring": "Monitoring API"}


def runtime_service_probes(runtime: Any) -> tuple[ServiceProbe, ...]:
    """Build the default declarative registry without executing a dependency probe.

    Parts add their services' probes (``PartRegistry.add_service_probes``) by order.
    """

    gkb_enabled = bool(getattr(getattr(runtime, "settings", None), "gkb_enabled", True))
    projection_enabled = gkb_enabled and bool(
        getattr(getattr(runtime, "settings", None), "gkb_projection_enabled", True)
    )
    settings = runtime.settings
    probes = [
        (
            10,
            ServiceProbe(
                service_id="geonemo-services-api",
                display_name="GeoNeMo Services API",
                required=True,
                probe=lambda: probe_http_endpoint(
                    f"{settings.services_api_endpoint.rstrip('/')}/v1/health/live"
                ),
            ),
        ),
        # The agent service's and monitoring's own API processes, where the toolkit API
        # forwards to them (phase 7, #94).
        *(
            (
                10 + index,
                ServiceProbe(
                    service_id=f"{name}-api",
                    display_name=_API_PROCESS_NAMES.get(name, name),
                    required=True,
                    probe=lambda url=f"{endpoint}/v1/health/live": probe_http_endpoint(url),
                ),
            )
            for index, (name, endpoint) in enumerate(
                sorted(getattr(settings, "api_service_endpoints", {}).items()), start=1
            )
        ),
        (
            20,
            ServiceProbe(
                service_id="services-mcp",
                display_name="MCP Skills & Tools",
                required=True,
                probe=lambda: probe_http_endpoint(f"{settings.mcp_endpoint.rstrip('/')}/readyz"),
            ),
        ),
        (
            30,
            ServiceProbe(
                service_id="telemetry-postgres",
                display_name="Telemetry Postgres",
                required=True,
                # Core's status store, in the telemetry database (#92).
                probe=lambda: probe_component(runtime.status_store),
            ),
        ),
        (
            40,
            ServiceProbe(
                service_id="gkb-postgres",
                display_name="GKB Postgres",
                required=True,
                enabled=projection_enabled,
                probe=lambda: probe_component(runtime.artifact_catalog),
            ),
        ),
        (
            50,
            ServiceProbe(
                service_id="gkb-writer-set",
                display_name="GKB Writer Set",
                required=True,
                enabled=gkb_enabled,
                probe=lambda: probe_gkb_writer_set(runtime.writer_lease),
            ),
        ),
        (
            60,
            ServiceProbe(
                service_id="catalog-postgres",
                display_name="Catalog Postgres",
                required=True,
                probe=lambda: probe_component(runtime.spatial_catalog),
            ),
        ),
        (
            70,
            ServiceProbe(
                service_id="embedding-retrieval",
                display_name="Embedding Retrieval",
                required=True,
                enabled=bool(
                    getattr(runtime, "retrieval_host", None)
                    or getattr(settings, "retrieval_config_file", None)
                ),
                probe=lambda: _retrieval_probe(runtime),
            ),
        ),
        (
            80,
            ServiceProbe(
                service_id="retrieval-worker",
                display_name="Retrieval Worker",
                required=True,
                enabled=bool(getattr(settings, "retrieval_worker_required", False)),
                probe=lambda: probe_process(runtime, "retrieval-worker"),
            ),
        ),
        (
            90,
            ServiceProbe(
                service_id="gkb-projection-worker",
                display_name="GKB Projection Worker",
                required=True,
                enabled=projection_enabled,
                probe=lambda: probe_process(
                    runtime,
                    "gkb-projection-worker",
                    lambda: probe_gkb_projection(runtime.artifact_catalog),
                ),
            ),
        ),
        (
            100,
            ServiceProbe(
                service_id="gkb-maintenance",
                display_name="GKB Maintenance",
                required=False,
                enabled=projection_enabled,
                probe=lambda: probe_process(
                    runtime,
                    "gkb-maintenance",
                    lambda: probe_gkb_maintenance(runtime.repository),
                ),
            ),
        ),
        (
            110,
            ServiceProbe(
                service_id="health-monitor",
                display_name="Health Monitor",
                required=True,
                probe=lambda: probe_process(runtime, "health-monitor"),
            ),
        ),
        (
            200,
            ServiceProbe(
                service_id="phoenix",
                display_name="Phoenix",
                required=False,
                probe=lambda: probe_http_endpoint(settings.phoenix_endpoint),
            ),
        ),
    ]
    for order, provider in runtime_parts(runtime).service_probes:
        probes.extend((order, probe) for probe in provider(runtime))
    return tuple(probe for _, probe in sorted(probes, key=lambda item: item[0]))


def _health_checks(payload: dict[str, object]) -> list[dict[str, object]]:
    services = payload.get("services")
    if not isinstance(services, list):
        return []
    return [
        {
            "name": item["service_id"],
            "state": item["state"],
            "detail": item["detail"],
            "latency_ms": item["latency_ms"],
        }
        for item in services
        if isinstance(item, dict)
    ]


def create_health_router(
    *,
    probe_provider: ProbeProvider = runtime_service_probes,
    store_resolver: StoreResolver | None = None,
    service_id: str = "geonemo-services",
) -> APIRouter:
    """Create health routes; only readiness invokes the injected probe provider."""

    api = APIRouter(prefix="/v1/health", tags=["health"])

    @api.get(
        "/live", operation_id="getLiveness", response_model=HealthResponse, summary="Check liveness"
    )
    def liveness(runtime: RuntimeDep) -> dict[str, object]:
        """Reports that the process is up without probing any dependency. Needs no credentials."""
        del runtime  # Resolving app state is not a dependency probe.
        return {
            "status": ProbeState.READY.value,
            "service_id": service_id,
            "observed_at": datetime.now(UTC).isoformat(),
            "live": True,
            "checks": [],
        }

    @api.get(
        "/ready",
        operation_id="getReadiness",
        response_model=HealthResponse,
        summary="Check readiness",
    )
    def readiness(runtime: RuntimeDep) -> JSONResponse:
        """Runs the dependency probes. Returns 200 when the service is ready and 503 when it is not,
        with one entry per check. Needs no credentials.
        """
        results = run_probes(tuple(probe_provider(runtime)))
        payload = readiness_payload(results)
        body = {
            "status": payload["status"],
            "service_id": service_id,
            "observed_at": payload["observed_at"],
            "ready": payload["ready"],
            "checks": _health_checks(payload),
        }
        return JSONResponse(body, status_code=200 if payload["ready"] else 503)

    return api


def _status_item(
    latest: ServiceObservation | None,
    *,
    state: ProbeState,
    coverage: float,
    availability: float | None,
    proportions: dict[str, float],
    service_id: str,
) -> dict[str, object]:
    return {
        "service_id": service_id,
        "display_name": latest.display_name if latest else service_id,
        "state": state.value,
        "required": latest.required if latest else True,
        "enabled": state is not ProbeState.DISABLED,
        "observed_at": latest.observed_at if latest else None,
        "latency_ms": latest.latency_ms if latest else None,
        "detail": latest.detail if latest else "not yet observed",
        "coverage": coverage,
        "availability": availability,
        "proportions": proportions,
        "logs_service_id": service_id,
    }


def create_status_router(
    *,
    store_resolver: StoreResolver | None = None,
    clock: Clock = lambda: datetime.now(UTC),
    stale_after_seconds: float = 180,
) -> APIRouter:
    """Create read-only status APIs over host-collected observations."""

    api = APIRouter(prefix="/v1/status", tags=["status"])

    @api.get(
        "",
        operation_id="getStatusSummary",
        response_model=StatusSummary,
        summary="Get status summary",
    )
    def summary(
        runtime: RuntimeDep,
        window: Literal["24h", "7d", "30d"] = "24h",
    ) -> dict[str, object]:
        """Returns the overall status and each monitored service's state over a 24h, 7d or 30d
        window, and flags the result stale when the monitor has not completed a recent cycle. Fails
        with 503 when the status store is unavailable.
        """
        store = _required_store(runtime, store_resolver)
        generated = parse_utc(clock())
        start = generated - _WINDOWS[window]
        effective_stale_after = max(
            1.0,
            float(getattr(store, "stale_after_seconds", stale_after_seconds)),
        )
        try:
            snapshot = store.summary_snapshot(start=start, end=generated)
            last_cycle = snapshot.last_cycle_at
            monitor_stale = (
                last_cycle is None
                or (generated - parse_utc(last_cycle)).total_seconds() > effective_stale_after
            )
            services: list[dict[str, object]] = []
            for selected_id, service_snapshot in snapshot.services.items():
                if selected_id in _RETIRED_SERVICE_IDS:
                    continue
                latest = service_snapshot.latest
                stats = service_snapshot.stats
                fresh = (
                    latest is not None
                    and (generated - parse_utc(latest.observed_at)).total_seconds()
                    <= effective_stale_after
                )
                if latest is not None and latest.state is ProbeState.DISABLED:
                    state = ProbeState.DISABLED
                elif latest is not None and fresh and not monitor_stale:
                    state = latest.state
                else:
                    state = ProbeState.UNKNOWN
                services.append(
                    _status_item(
                        latest,
                        state=state,
                        coverage=stats.coverage,
                        availability=stats.availability,
                        proportions=stats.proportions,
                        service_id=selected_id,
                    )
                )
        except Exception as exc:  # noqa: BLE001 - keep backend details private
            _report(runtime, exc, "status-summary")
            raise HTTPException(status_code=503, detail="status store is unavailable") from exc
        status = ProbeState.UNKNOWN if monitor_stale else rollup_status(services)
        return {
            "status": status.value,
            "generated_at": generated.isoformat(),
            "window": window,
            "services": services,
            "monitor_stale": monitor_stale,
            "last_cycle_at": last_cycle.isoformat() if last_cycle else None,
        }

    def _history_payload(
        service_id: str,
        runtime: RuntimeDep,
        from_time: datetime | None,
        to_time: datetime | None,
        limit: int,
        offset: int,
    ) -> dict[str, object]:
        try:
            end = parse_utc(to_time) if to_time is not None else parse_utc(clock())
            start = parse_utc(from_time) if from_time is not None else end - _WINDOWS["24h"]
            normalize_time_range(start, end)
            store = _required_store(runtime, store_resolver)
            page = store.list_observations(
                service_id,
                from_time=start,
                to_time=end,
                limit=limit,
                offset=offset,
            )
            if page.total == 0 and store.latest_observation(service_id) is None:
                raise HTTPException(status_code=404, detail="service not found")
            stats = store.window_stats(service_id, start=start, end=end)
        except ValueError as exc:
            _report(runtime, exc, "status-history-validation")
            raise HTTPException(status_code=422, detail="invalid status history query") from exc
        except HTTPException:
            raise
        except Exception as exc:  # noqa: BLE001
            _report(runtime, exc, "status-history")
            raise HTTPException(status_code=503, detail="status store is unavailable") from exc
        return {
            "service_id": service_id,
            "window_start": start.isoformat(),
            "window_end": end.isoformat(),
            "coverage": stats.coverage,
            "availability": stats.availability,
            "proportions": stats.proportions,
            "timeline": stats.timeline,
            "items": [
                {
                    "service_id": item.service_id,
                    "state": item.state.value,
                    "observed_at": item.observed_at,
                    "latency_ms": item.latency_ms,
                    "detail": item.detail,
                }
                for item in page.items
            ],
            "limit": page.limit,
            "offset": page.offset,
            "total": page.total,
        }

    @api.get(
        "/services/{service_id}/history-detail",
        operation_id="getDetailedServiceStatusHistory",
        response_model=ServiceHistoryDetail,
        summary="Get detailed service status history",
    )
    def history_detail(
        service_id: Annotated[
            str,
            Path(
                pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$",
                max_length=128,
            ),
        ],
        runtime: RuntimeDep,
        from_time: datetime | None = Query(default=None, alias="from"),
        to_time: datetime | None = Query(default=None, alias="to"),
        limit: int = Query(default=100, ge=1, le=500),
        offset: int = Query(default=0, ge=0, le=MAX_QUERY_OFFSET),
    ) -> dict[str, object]:
        """Returns a service's recorded probe observations in a time range together with coverage,
        availability, state proportions and a timeline. Paged by `limit` (at most 500) and `offset`.
        Returns 404 for an unknown service and 422 for an invalid range.
        """
        return _history_payload(service_id, runtime, from_time, to_time, limit, offset)

    @api.get(
        "/services/{service_id}/history",
        operation_id="getServiceStatusHistory",
        response_model=ServiceHistory,
        summary="Get service status history",
    )
    def history(
        service_id: Annotated[
            str,
            Path(
                pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$",
                max_length=128,
            ),
        ],
        runtime: RuntimeDep,
        from_time: datetime | None = Query(default=None, alias="from"),
        to_time: datetime | None = Query(default=None, alias="to"),
        limit: int = Query(default=100, ge=1, le=500),
        offset: int = Query(default=0, ge=0, le=MAX_QUERY_OFFSET),
    ) -> dict[str, object]:
        """Returns a page of a service's recorded probe observations in a time range, without the
        coverage and timeline summary of the detailed form. Paged by `limit` (at most 500) and
        `offset`. Returns 404 for an unknown service and 422 for an invalid range.
        """
        detail = _history_payload(service_id, runtime, from_time, to_time, limit, offset)
        return {field: detail[field] for field in ServiceHistory.model_fields}

    @api.get(
        "/incidents",
        operation_id="queryStatusIncidents",
        response_model=IncidentPage,
        summary="List status incidents",
    )
    def incidents(
        runtime: RuntimeDep,
        service_id: str | None = Query(default=None, max_length=128),
        from_time: datetime | None = Query(default=None, alias="from"),
        to_time: datetime | None = Query(default=None, alias="to"),
        status: Literal["open", "closed"] | None = None,
        limit: int = Query(default=100, ge=1, le=500),
        offset: int = Query(default=0, ge=0, le=MAX_QUERY_OFFSET),
    ) -> dict[str, object]:
        """Lists incidents, optionally for one service, one state (open or closed) and a time range,
        paged by `limit` (at most 500) and `offset`. Returns 422 when the range is invalid or too
        long.
        """
        end = parse_utc(to_time) if to_time is not None else parse_utc(clock())
        start = (
            parse_utc(from_time)
            if from_time is not None
            else end - timedelta(days=MAX_INCIDENT_RANGE_DAYS)
        )
        try:
            normalize_time_range(start, end, max_days=MAX_INCIDENT_RANGE_DAYS)
            page = _required_store(runtime, store_resolver).list_incidents(
                service_id=service_id,
                start=start,
                end=end,
                state=status,
                limit=limit,
                offset=offset,
            )
        except ValueError as exc:
            _report(runtime, exc, "status-incidents-validation")
            raise HTTPException(status_code=422, detail="invalid incident query") from exc
        except HTTPException:
            raise
        except Exception as exc:  # noqa: BLE001
            _report(runtime, exc, "status-incidents")
            raise HTTPException(status_code=503, detail="status store is unavailable") from exc
        return {
            "items": [item.to_dict() for item in page.items],
            "limit": page.limit,
            "offset": page.offset,
            "total": page.total,
        }

    return api


router = APIRouter()
router.include_router(create_health_router())
router.include_router(create_status_router())

__all__ = [
    "create_health_router",
    "create_status_router",
    "router",
    "runtime_service_probes",
]
