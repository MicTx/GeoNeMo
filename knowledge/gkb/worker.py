# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Outbox worker primitives for horizontally replicable GKB projections."""

from __future__ import annotations

import socket
import threading
import uuid
from typing import Protocol

from .artifacts import KnowledgeArtifact
from .catalog import OutboxEvent, PostgresArtifactCatalog
from .repository import KnowledgeRepository


class ArtifactProjector(Protocol):
    name: str
    version: str

    def project(self, artifact: KnowledgeArtifact) -> None: ...


class ArtifactProjectionWorker:
    def __init__(
        self,
        catalog: PostgresArtifactCatalog,
        repository: KnowledgeRepository,
        projector: ArtifactProjector,
        *,
        owner: str | None = None,
        lease_seconds: int = 60,
    ) -> None:
        self.catalog = catalog
        self.repository = repository
        self.projector = projector
        self.owner = owner or f"{socket.gethostname()}:{uuid.uuid4().hex[:8]}"
        self.lease_seconds = lease_seconds

    def _renew_lease(
        self,
        event: OutboxEvent,
        stop: threading.Event,
        active_projection: list[str],
        errors: list[Exception],
    ) -> None:
        while not stop.wait(max(0.05, self.lease_seconds / 3)):
            try:
                self.catalog.heartbeat(
                    event,
                    self.owner,
                    projection=active_projection[0],
                    lease_seconds=self.lease_seconds,
                )
            except Exception as exc:  # noqa: BLE001 - reported at event boundary
                errors.append(exc)
                return

    def run_once(self, *, limit: int = 20) -> tuple[int, int]:
        completed = failed = 0
        try:
            events = self.catalog.claim(
                self.owner,
                limit=limit,
                lease_seconds=self.lease_seconds,
            )
        except TypeError:
            # Small test and third-party catalogs may implement the original
            # protocol without the optional lease duration.
            events = self.catalog.claim(self.owner, limit=limit)
        for event in events:
            stop_heartbeat = threading.Event()
            heartbeat_errors: list[Exception] = []
            active_projection = [self.projector.name]

            heartbeat = None
            if hasattr(self.catalog, "heartbeat"):
                heartbeat = threading.Thread(
                    target=self._renew_lease,
                    args=(
                        event,
                        stop_heartbeat,
                        active_projection,
                        heartbeat_errors,
                    ),
                    name=f"gkb-heartbeat-{event.event_id}",
                    daemon=True,
                )
                heartbeat.start()
            try:
                artifact = self.repository.get_uri(event.artifact_uri)
                # A verified compaction may replace a loose-file locator while an
                # older leased event is still in flight. Stable artifact identity is
                # the recovery path; canonical hash verification remains mandatory.
                if artifact is None:
                    artifact = self.repository.get(event.artifact_id)
                if artifact is None:
                    raise FileNotFoundError(f"canonical artifact {event.artifact_id} is missing")
                if artifact.content_hash != event.content_hash:
                    raise ValueError(f"content hash mismatch for {event.artifact_id}")
                projectors = getattr(self.projector, "projectors", (self.projector,))
                for projector in projectors:
                    active_projection[0] = projector.name
                    try:
                        if hasattr(self.catalog, "heartbeat"):
                            self.catalog.heartbeat(
                                event,
                                self.owner,
                                projection=projector.name,
                                lease_seconds=self.lease_seconds,
                            )
                        projector.project(artifact)
                        if hasattr(self.catalog, "record_projection"):
                            self.catalog.record_projection(
                                event,
                                projection=projector.name,
                                projection_version=projector.version,
                            )
                    except Exception as exc:
                        if getattr(projector, "required", True):
                            raise
                        if hasattr(self.catalog, "record_projection_failure"):
                            self.catalog.record_projection_failure(
                                event,
                                projection=projector.name,
                                projection_version=projector.version,
                                error=f"{type(exc).__name__}: {exc}",
                            )
                    if heartbeat_errors:
                        raise RuntimeError(
                            f"projection lease heartbeat failed: {heartbeat_errors[-1]}"
                        )
                stop_heartbeat.set()
                if heartbeat is not None:
                    heartbeat.join(timeout=2)
                if heartbeat_errors:
                    raise RuntimeError(
                        f"projection lease heartbeat failed: {heartbeat_errors[-1]}"
                    )
                if hasattr(self.catalog, "complete_event"):
                    self.catalog.complete_event(event)
                else:
                    self.catalog.complete(
                        event,
                        projection=self.projector.name,
                        projection_version=self.projector.version,
                    )
                update_state = getattr(self.repository, "update_state", None)
                if update_state is not None:
                    latest_completed = getattr(
                        self.catalog,
                        "latest_completed_sequence",
                        None,
                    )
                    contiguous_sequence = (
                        latest_completed() if latest_completed else event.event_id
                    )
                    update_state(latest_projected_sequence=contiguous_sequence)
                completed += 1
            except Exception as exc:  # noqa: BLE001 - durable retry boundary
                self.catalog.fail(event, f"{type(exc).__name__}: {exc}")
                failed += 1
            finally:
                stop_heartbeat.set()
                if heartbeat is not None:
                    heartbeat.join(timeout=2)
        return completed, failed
