# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Immutable manifests pin nonembedded source revisions across collection layers."""

from geonemo.client.layers import LayerSnapshot, LayerSnapshotView, SnapshotLayer

from .adapters import read_pins
from .contracts import LayerError
from .provenance import pin_record


class LayerSnapshots:
    scope = "collection-layer-snapshots"

    def __init__(self, layers):
        self.layers, self.registry = layers, layers.registry

    def publish(self, principal, request):
        if not isinstance(principal, str):
            principal.require("tools:execute")
        selections, pins = [], []
        for selected in sorted(request.layers, key=lambda x: (x.collection_id, x.layer_id)):
            layer = self.layers.descriptor(principal, selected.collection_id, selected.layer_id)
            adapter = self.layers.adapter(layer, "enumerate")
            watermark = self.layers.watermark(principal, layer, adapter=adapter)
            retained = bool(getattr(adapter, "retains_revisions", False))
            if watermark is None or (request.require_retained_history and not retained):
                raise LayerError(
                    "DISABLED_CAPABILITY", "source cannot satisfy retained snapshot requirements"
                )
            selections.append(
                SnapshotLayer(
                    collection_id=layer.collection_id,
                    layer_id=layer.id,
                    layer_version=layer.version_id,
                    watermark=watermark,
                    retains_revisions=retained,
                )
            )
            after = ""
            while True:
                # With the budget spent, a one-record probe still runs: an empty
                # remainder (or an empty next layer) fits; any further member does not.
                remaining = request.max_records - len(pins)
                page = self.layers.page(
                    principal,
                    layer.collection_id,
                    layer.id,
                    after=after,
                    limit=min(100, max(remaining, 1)),
                )
                if page.source_watermark != watermark or page.layer_version != layer.version_id:
                    raise LayerError("CONFLICT", "source changed while capturing snapshot")
                if len(page.items) > remaining:
                    raise LayerError("BUDGET_EXHAUSTED", "snapshot membership exceeds bounds")
                pins.extend(pin_record(row) for row in page.items)
                if page.next_cursor is None:
                    break
                after = page.next_cursor
        records = read_pins(self.layers, principal, pins, historical=False)
        asset_bytes = (
            self.verify_assets(principal, records, request.max_asset_bytes)
            if request.require_retained_history
            else 0
        )
        for selected in selections:
            layer = self.layers.descriptor(principal, selected.collection_id, selected.layer_id)
            if (
                layer.version_id != selected.layer_version
                or self.layers.watermark(principal, layer) != selected.watermark
            ):
                raise LayerError("CONFLICT", "source changed before snapshot publication")
        derived = self.declarations_for(records)
        self.verify_declarations(records, derived)
        manifest = LayerSnapshot(
            layers=selections,
            sources=pins,
            retained_history=request.require_retained_history
            and all(x.retains_revisions for x in selections),
            asset_bytes=asset_bytes,
            derived_outputs=derived,
        )
        with self.registry.transaction(self.scope) as tx:
            tx.put(self.scope, "snapshot", manifest.id, manifest.model_dump(mode="json"))
        return LayerSnapshotView(id=manifest.id, manifest=manifest)

    def get(self, principal, snapshot_id, *, require_current=False):
        with self.registry.transaction(self.scope) as tx:
            raw = tx.get(self.scope, "snapshot", snapshot_id)
        if raw is None:
            raise LayerError("NOT_FOUND", "source snapshot does not exist")
        manifest = LayerSnapshot.model_validate(raw)
        if manifest.id != snapshot_id:
            raise LayerError("INVALID_SNAPSHOT", "source snapshot integrity check failed")
        current_layers = []
        for selected in manifest.layers:
            current = self.layers.descriptor(principal, selected.collection_id, selected.layer_id)
            if require_current and current.version_id != selected.layer_version:
                raise LayerError("INCOMPLETE_SNAPSHOT", "snapshot has superseded layer schemas")
            current_layers.append((selected, current))
        try:
            records = read_pins(
                self.layers, principal, manifest.sources, historical=not require_current
            )
        except LayerError as exc:
            if exc.code not in {"NOT_FOUND", "STALE_SOURCE"}:
                raise
            raise LayerError(
                "INCOMPLETE_SNAPSHOT", "required source revisions are unavailable or revoked"
            ) from None
        if require_current:
            # Pinned revisions only prove captured members are unchanged; the source
            # watermark also covers added or revoked members since capture.
            for selected, current in current_layers:
                if self.layers.watermark(principal, current) != selected.watermark:
                    raise LayerError(
                        "INCOMPLETE_SNAPSHOT", "snapshot membership is no longer current"
                    )
        self.verify_declarations(records, manifest.derived_outputs)
        if manifest.retained_history:
            try:
                self.verify_assets(principal, records, manifest.asset_bytes)
            except LayerError as exc:
                if exc.code == "FORBIDDEN":
                    raise
                raise LayerError(
                    "INCOMPLETE_SNAPSHOT", "required source assets are unavailable"
                ) from None
        return LayerSnapshotView(id=snapshot_id, manifest=manifest), records

    def verify_assets(self, principal, records, max_bytes):
        total = 0
        for row in records:
            for asset in row.assets:
                total += asset.byte_length
                if total > max_bytes:
                    raise LayerError("BUDGET_EXHAUSTED", "snapshot asset bytes exceed bounds")
                store = getattr(self.layers, "assets", None)
                if store is None:
                    raise LayerError("DISABLED_CAPABILITY", "retained asset reads are unavailable")
                _, verified, _ = store.read(
                    principal,
                    row.collection_id,
                    row.layer_id,
                    row.id,
                    asset.id,
                    record_revision=row.revision_id,
                    layer_version=row.layer_version,
                )
                if verified != asset:
                    raise LayerError("INVALID_ASSET", "snapshot asset revision does not match")
        return total

    def declarations_for(self, records):
        service = getattr(self.layers, "derived_outputs", None)
        if service is None:
            return []
        keys = sorted({key for row in records for key in service.ids_for_record(row.revision_id)})
        if len(keys) > 1024:
            raise LayerError("BUDGET_EXHAUSTED", "snapshot dependency declarations exceed bounds")
        return keys

    def verify_declarations(self, records, keys):
        service = getattr(self.layers, "derived_outputs", None)
        if not keys:
            return
        if service is None:
            raise LayerError("DISABLED_CAPABILITY", "snapshot dependency validation is unavailable")

        def identity(pin):
            return (
                pin.collection_id,
                pin.layer_id,
                pin.record_id,
                pin.layer_version,
                pin.record_revision,
            )

        available = {identity(pin_record(row)) for row in records}
        for key in keys:
            declaration = service.declaration(key).registration
            if identity(declaration.output) not in available or any(
                identity(pin) not in available for pin in declaration.manifest.inputs
            ):
                raise LayerError(
                    "INCOMPLETE_SNAPSHOT", "snapshot is missing required source ancestry"
                )
