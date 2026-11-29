# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Normal Services composition for durable layers; no implicit memory fallback."""

from __future__ import annotations

from .adapters import LayerService
from .contracts import LayerError
from .ontology import OntologyService
from .planning import SemanticPlanner
from .registry import PostgresLayerRegistry
from .sources import CatalogLayerAdapter, GkbLayerAdapter
from .storage import LayerStorage, RegistryLayerAdapter


def catalog_collection(runtime, collection_id):
    """Whether a name already belongs to an existing catalog collection.

    The lookup uses a fresh catalog handle, never the runtime's bounded cache,
    so checking a name cannot add it to the installation's collection list.
    """
    if collection_id == runtime.settings.catalog_collection:
        return True
    catalog = getattr(runtime, "spatial_catalog", None)
    dsn = getattr(catalog, "dsn", None)
    if dsn is None:
        return False
    try:
        return type(catalog)(dsn, collection=collection_id).count() > 0
    except Exception as exc:  # noqa: BLE001 - fail closed at the store boundary
        raise LayerError("SOURCE_UNAVAILABLE", "catalog collection lookup failed") from exc


def attach(runtime):
    registry = PostgresLayerRegistry(runtime.settings.resolve_catalog_database_url())
    storage = LayerStorage(registry, reserved=lambda name: catalog_collection(runtime, name))
    adapters = {
        "collection-import": RegistryLayerAdapter(storage),
        "catalog": CatalogLayerAdapter(runtime),
        "gkb": GkbLayerAdapter(runtime),
    }
    layers = LayerService(
        registry,
        adapters,
        collection_exists=lambda collection: storage.collection(collection) is not None,
        authorize=storage.authorize,
    )
    layers.storage = storage
    from .bindings import LayerRetrievalBridge

    layers.retrieval_bridge = LayerRetrievalBridge(layers, runtime.retrieval_service)
    from .dependencies import DerivedOutputs
    from .snapshots import LayerSnapshots

    layers.snapshots = LayerSnapshots(layers)
    layers.derived_outputs = DerivedOutputs(layers)
    from .assets import LayerAssets

    layers.assets = LayerAssets(layers, runtime.settings.collection_assets_root)

    def authorize_ontology(principal, operation):
        if principal.deployment_id and operation != "read":
            raise LayerError("FORBIDDEN", "workloads cannot publish ontology mappings")
        principal.require(
            "ontology:publish"
            if operation == "publish"
            else "services:read"
            if operation == "read"
            else "tools:execute"
        )

    host = getattr(runtime, "retrieval_host", None)
    if host is not None:
        from geonemo.core.access.security import Principal

        def resolve_principal(job):
            request = job["request"]
            row = runtime.embedding_service.store.get("retrieval_execution", request["grant_id"])
            # Persistent grant admission establishes identity; Pipeline still
            # rechecks provider, workload, source and GPU admission at every stage.
            if (
                not row
                or not row["enabled"]
                or row.get("deployment_id")
                or row["owner_id"] != request["owner_id"]
                or row["space_id"] != request["space_id"]
            ):
                raise LayerError("FORBIDDEN", "layer execution grant is unavailable")
            return Principal(row["owner_id"], frozenset({"services:read", "tools:execute"}))

        host.worker.pipeline = layers.retrieval_bridge.worker_pipeline(
            host.worker.pipeline, resolve_principal=resolve_principal
        )

    runtime.layer_service = layers
    runtime.ontology_service = OntologyService(registry, layers, authorize=authorize_ontology)
    runtime.semantic_planner = SemanticPlanner(layers, runtime.ontology_service)
