# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Explicit service composition and lifecycle ownership.

Core builds the runtime from registrations (decision P131): knowledge, tools and the
optional parts attach their services at the stages in ``parts.RUNTIME_STAGES``, so this
module imports none of them.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from .config import AppConfig, Settings, config_from_settings, get_settings
from .error_reporting import ErrorReporter
from .idempotency import FilesystemIdempotencyStore
from .parts import PartRegistry, environment_parts, load_parts

# Opened catalogs kept for reuse. Callers name collections, so the cache drops the least
# recently used catalog past this size instead of growing or refusing new names.
CATALOG_CACHE_SIZE = 64


@dataclass
class ServiceRuntime:
    settings: Settings
    config: AppConfig
    # Knowledge's GKB services, attached at the "gkb" stage (knowledge/runtime.py).
    repository: Any | None = None
    knowledge_sink: Any | None = None
    knowledge_reader: Any | None = None
    extension_registry: Any | None = None
    error_reporter: ErrorReporter = field(default_factory=ErrorReporter)
    writer_lease: Any | None = None
    gkb_browser: Any | None = None
    artifact_catalog: Any | None = None
    spatial_catalog: Any | None = None
    # Parses a GKB artifact's Markdown (knowledge's KnowledgeArtifact.parse).
    artifact_parser: Callable[[str], Any] | None = None
    # Knowledge's spatial catalogs: validate(collection) and open(collection).
    catalogs: Any | None = None
    # Core's status history and process heartbeats (status_store.py, #92).
    status_store: Any | None = None
    # Monitoring's error records and operational events, where that part is loaded.
    telemetry_store: Any | None = None
    agent_monitoring_store: Any | None = None
    catalog_idempotency: FilesystemIdempotencyStore | None = None
    access: Any | None = None
    inference: Any | None = None
    inference_gateways: Any | None = None
    embedding_service: Any | None = None
    gpu_control: Any | None = None
    retrieval_service: Any | None = None
    layer_service: Any | None = None
    ontology_service: Any | None = None
    semantic_planner: Any | None = None
    retrieval_host: Any | None = None
    _retrieval_client: Any | None = field(default=None, repr=False)
    # The agent service's reads for monitoring (agent_service_reader.AgentServiceReader).
    agent_service_reader: Any | None = None
    # The agent orchestration that runs this toolkit's workloads (orchestration.py, P210):
    # the orchestration part's in-process port, or core's HTTP one.
    orchestration: Any | None = None
    # The read-only event feeds this process serves (events.feed.EventFeeds), on first use.
    event_feeds: Any | None = None
    # Opened catalogs by collection, least recently used first.
    _catalogs: dict[str, Any] = field(default_factory=dict, repr=False)
    # Collections remember_catalog kept, such as the configured default: never evicted.
    _remembered_catalogs: set[str] = field(default_factory=set, repr=False)
    _catalog_lock: Any = field(default_factory=threading.Lock, repr=False, compare=False)
    parts: PartRegistry | None = field(default=None, repr=False)

    @classmethod
    def from_environment(
        cls,
        *,
        settings: Settings | None = None,
        config: AppConfig | None = None,
        retrieval_host: Any | None = None,
    ) -> ServiceRuntime:
        settings = settings or get_settings()
        config = config or config_from_settings(settings)
        runtime = cls(
            settings=settings,
            config=config,
            retrieval_service=retrieval_host.service if retrieval_host is not None else None,
            retrieval_host=retrieval_host,
        )
        # Knowledge, tools and the optional parts attach at fixed points, in order: see
        # parts.RUNTIME_STAGES. Core's access service comes before the "access" stage.
        # A process serving one API service loads the parts its parts list gives it (P135).
        runtime.parts = load_parts(role=getattr(settings, "api_role", None))
        runtime._attach_status()
        for stage in ("gkb", "knowledge", "services"):
            runtime.parts.attach(runtime, stage)
        runtime._attach_access()
        # Where no part attached the orchestration in process, its HTTP port (P210).
        from .orchestration_http import attach as attach_orchestration

        attach_orchestration(runtime)
        for stage in ("access", "embeddings", "retrieval", "tools", "layers"):
            runtime.parts.attach(runtime, stage)
        runtime.catalog_idempotency = FilesystemIdempotencyStore(
            settings.state_root / "catalog-idempotency"
        )
        return runtime

    def __getattr__(self, name: str) -> Any:
        # A runtime slot that a loaded part owns reads as None until the part attaches its
        # service (decision P132), also in a runtime built without from_environment.
        if not name.startswith("__"):
            registry = self.__dict__.get("parts") or environment_parts()
            if name in registry.runtime_slots:
                return None
        raise AttributeError(f"{type(self).__name__!r} object has no attribute {name!r}")

    def _attach_status(self) -> None:
        # The store connects on use and never runs DDL, so this cannot fail on a database
        # that is down or not yet migrated; its calls do, and their callers report that.
        from .status_store import PostgresStatusStore

        try:
            self.status_store = PostgresStatusStore(
                self.settings.resolve_telemetry_database_url(),
                stale_after_seconds=self.settings.status_stale_after_seconds,
                observation_retention_days=self.settings.status_observation_retention_days,
                incident_retention_days=self.settings.status_incident_retention_days,
            )
        except Exception as exc:  # noqa: BLE001 - status history is best effort
            self.error_reporter.capture(exc, component="status", operation="runtime:store")

    def _attach_access(self) -> None:
        from .access.security import AccessService
        from .access.store import PostgresAccessStore

        self.access = AccessService(
            self.settings, PostgresAccessStore(self.settings.resolve_access_database_url())
        )

    def remember_catalog(self, collection: str, catalog: Any) -> None:
        """Keep ``catalog`` as ``collection``'s catalog, such as the configured default."""
        with self._catalog_lock:
            self._catalogs[collection] = catalog
            self._remembered_catalogs.add(collection)

    def catalog_collections(self) -> set[str]:
        """The collections whose catalogs are cached now, copied under the cache's lock."""
        with self._catalog_lock:
            return set(self._catalogs)

    def catalog_for_collection(self, collection: str) -> Any:
        catalogs = self.catalogs
        if catalogs is not None:
            catalogs.validate(collection)
        with self._catalog_lock:
            if collection in self._catalogs:
                # Move it to the most recently used end.
                catalog = self._catalogs[collection] = self._catalogs.pop(collection)
                return catalog
            if catalogs is None:
                raise RuntimeError("the spatial catalog is unavailable")
            catalog = catalogs.open(collection)
            self._catalogs[collection] = catalog
            self._evict_catalogs()
            return catalog

    def _evict_catalogs(self) -> None:
        # A catalog holds no connection (each call opens its own), so dropping one frees
        # only memory, and a caller still using it is unaffected. Not closed for that reason.
        evictable = [name for name in self._catalogs if name not in self._remembered_catalogs]
        for name in evictable[: max(0, len(self._catalogs) - CATALOG_CACHE_SIZE)]:
            del self._catalogs[name]

    def validate_artifact(self, markdown: str) -> Any:
        if self.artifact_parser is None or self.extension_registry is None:
            raise RuntimeError("the GKB is unavailable")
        artifact = self.artifact_parser(markdown)
        self.extension_registry.validate(artifact.metadata.get("extensions"))
        return artifact

    def close(self) -> None:
        # The parts name what they own; a runtime built without a parts registry still
        # closes the toolkit's own stores it was given (knowledge registers these, P132).
        closed = (
            self.parts.closed_slots
            if self.parts is not None
            else ("artifact_catalog", "embedding_service")
        )
        for component in (
            self._retrieval_client,
            *(getattr(self, name, None) for name in closed),
            self.status_store,
            self.telemetry_store,
            self.agent_monitoring_store,
            self.orchestration,
        ):
            close = getattr(component, "close", None)
            if close is not None:
                try:
                    close()
                except Exception:  # noqa: BLE001 - shutdown is best effort
                    pass
