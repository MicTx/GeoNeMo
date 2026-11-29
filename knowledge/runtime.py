# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Knowledge's runtime services, attached at core's runtime stages (decision P131).

Core's ``ServiceRuntime.from_environment`` calls these through the part registry
(``knowledge/part.py``), in the order the runtime set them up before core stopped
importing knowledge.
"""

from __future__ import annotations

from typing import Any


def _disabled_gkb() -> None:
    raise RuntimeError("GKB is disabled by configuration")


class SpatialCatalogs:
    """Opens a collection's spatial catalog for ``ServiceRuntime.catalog_for_collection``."""

    def __init__(self, settings: Any) -> None:
        self.settings = settings

    def validate(self, collection: str) -> None:
        from .collection_metadata import validate_public_collection

        validate_public_collection(collection)

    def open(self, collection: str) -> Any:
        from .spatial_catalog.postgres import PostgresSpatialCatalog

        return PostgresSpatialCatalog(
            self.settings.resolve_catalog_database_url(), collection=collection
        )


def attach_gkb(runtime: Any) -> None:
    """The canonical GKB, its projection, the extension registry and the spatial catalog."""
    from .gkb.artifacts import KnowledgeArtifact
    from .gkb.extensions import ExtensionSchemaRegistry
    from .gkb.query import CanonicalKnowledgeReader
    from .gkb.repository import FilesystemKnowledgeRepository
    from .gkb.sink import RepositoryKnowledgeSink
    from .gkb.writer_lease import FilesystemWriterSetLease

    settings = runtime.settings
    reporter = runtime.error_reporter
    writer_lease = None
    if settings.gkb_enabled:
        writer_lease = FilesystemWriterSetLease(
            settings.gkb_root,
            writer_set_id=settings.gkb_writer_set_id,
            ttl_seconds=settings.gkb_writer_lease_ttl_seconds,
            refresh_seconds=settings.gkb_writer_lease_refresh_seconds,
        )
        # Root discovery documents and operational indexes are managed state too.
        # Establish writer-set ownership before their constructors can create or
        # upgrade anything on the shared canonical filesystem.
        with writer_lease.write_access():
            repository = FilesystemKnowledgeRepository(
                settings.gkb_root,
                writer_access=writer_lease.write_access,
            )
    else:
        repository = FilesystemKnowledgeRepository(
            settings.gkb_root,
            initialize=False,
        )
    extensions = ExtensionSchemaRegistry.from_directory(settings.extension_registry_root)
    extensions.part_validators = tuple(runtime.parts.extension_validators)
    # Each part's GKB extension schemas, from its own manifest (P68).
    extensions.load_manifests(runtime.parts.gkb_extensions)

    artifact_catalog = None
    if settings.gkb_enabled and settings.gkb_projection_enabled:
        try:
            from .gkb.catalog import PostgresArtifactCatalog

            artifact_catalog = PostgresArtifactCatalog(settings.resolve_gkb_database_url())
        except Exception as exc:  # noqa: BLE001 - canonical filesystem remains usable
            reporter.capture(
                exc,
                component="gkb",
                operation="runtime:artifact_catalog",
            )

    sink = RepositoryKnowledgeSink(
        repository,
        catalog=artifact_catalog,
        error_reporter=reporter,
        extension_validators=extensions,
        writer_guard=(writer_lease.ensure_active if writer_lease is not None else _disabled_gkb),
        writer_access=writer_lease.write_access if writer_lease else None,
        idempotency_enabled=settings.gkb_enabled,
    )
    # No process-wide provider client: resolve private user bindings per call.
    reader = CanonicalKnowledgeReader(
        repository,
        catalog=artifact_catalog,
        error_reporter=reporter,
    )

    spatial_catalog = None
    try:
        from .spatial_catalog.postgres import PostgresSpatialCatalog

        spatial_catalog = PostgresSpatialCatalog(
            settings.resolve_catalog_database_url(),
            collection=settings.catalog_collection,
        )
    except Exception as exc:  # noqa: BLE001 - reported by readiness, not liveness
        reporter.capture(
            exc,
            component="catalog",
            operation="runtime:spatial_catalog",
        )
    runtime.repository = repository
    runtime.knowledge_sink = sink
    runtime.knowledge_reader = reader
    runtime.extension_registry = extensions
    runtime.writer_lease = writer_lease
    runtime.artifact_catalog = artifact_catalog
    runtime.spatial_catalog = spatial_catalog
    runtime.artifact_parser = KnowledgeArtifact.parse
    runtime.catalogs = SpatialCatalogs(settings)
    if spatial_catalog is not None:
        runtime.remember_catalog(settings.catalog_collection, spatial_catalog)

    from .gkb.browse import GkbBrowser

    runtime.gkb_browser = GkbBrowser(repository, artifact_catalog, reporter)


def attach_inference_gateways(runtime: Any) -> None:
    """The operator's registered gateways; the agent part adds user-owned connections."""
    from .inference_gateways import InferenceGateways

    runtime.inference_gateways = InferenceGateways.from_file(
        runtime.access, runtime.settings.inference_gateways_file
    )


def attach_embeddings(runtime: Any) -> None:
    from geonemo.core.workload_bindings import OrchestrationWorkloadBindings, workload_agent

    from .embedding_service import EmbeddingService

    profiles = runtime.settings.embedding_models_file
    service = runtime.embedding_service = (
        EmbeddingService.from_file(runtime.inference_gateways, profiles)
        if profiles is not None
        else EmbeddingService(runtime.inference_gateways, [])
    )
    # A workload's embedding binding and agent come from the orchestration that runs it,
    # in process or over HTTP (decisions P139, P214).
    service.workload_bindings = OrchestrationWorkloadBindings(runtime)
    service.workload_origin = lambda deployment_id: workload_agent(runtime, deployment_id)


def attach_orchestration_connections(runtime: Any) -> None:
    """Users' connections through the orchestration port, where its part runs elsewhere.

    Where the agent service part is loaded, it attached its own connection service at the
    tools stage, before this one (decision P215).
    """
    gateways = runtime.inference_gateways
    if gateways is None or gateways.connections is not None or runtime.orchestration is None:
        return
    from .inference_gateways import OrchestrationConnections

    gateways.connections = OrchestrationConnections(gateways, lambda: runtime.orchestration)


def attach_retrieval(runtime: Any) -> None:
    """Shared retrieval from the configuration file, when one is set."""
    settings = runtime.settings
    if settings.retrieval_config_file is None:
        return
    try:
        if runtime.retrieval_host is not None:
            raise ValueError("select either configured retrieval or an explicit host")
        from .embedding_retrieval.deployment import create_configured_host, load_config

        runtime.retrieval_host, runtime._retrieval_client = create_configured_host(
            runtime, load_config(settings.retrieval_config_file, runtime.parts)
        )
        runtime.retrieval_service = runtime.retrieval_host.service
    except BaseException:
        runtime.close()
        raise


def attach_inventory(runtime: Any) -> None:
    """The inventory the agent service checks a launch against (``inventory.py``)."""
    from .inventory import ToolkitInventory

    runtime.toolkit_inventory = ToolkitInventory(runtime)


def attach_collection_layers(runtime: Any) -> None:
    if runtime.settings.collection_layers_enabled:
        from .collection_layers.composition import attach

        attach(runtime)
