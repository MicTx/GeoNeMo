# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exact layer content sources for #20; no parallel encoder or vector storage."""

from __future__ import annotations

import json
from contextlib import contextmanager
from contextvars import ContextVar

from geonemo.client.layers import DependencyManifest, LayerContentSelection, SourcePin, content_id

from ..embedding_retrieval.contracts import SourceRevision, canonical
from .contracts import LayerError
from .fields import value_at
from .provenance import pin_record, validate_dependencies
from .registry import BINDING_SCOPE

AUTHORITY = "collection-layer"


def source_for_record(record, *, dependencies=None, selection=None):
    pin = pin_record(record)
    if dependencies is not None and not any(
        (p.collection_id, p.layer_id, p.record_id, p.record_revision)
        == (pin.collection_id, pin.layer_id, pin.record_id, pin.record_revision)
        for p in dependencies.inputs
    ):
        raise LayerError("INVALID_DEPENDENCIES", "manifest must include the embedded record")
    metadata = {
        "pin": pin.model_dump(mode="json"),
        "dependencies": dependencies.model_dump(mode="json") if dependencies else None,
    }
    selection = selection or LayerContentSelection()
    # Preserve the existing record-source identity. Native selections are distinct
    # source branches and can be reused in different corpora without collisions.
    native = selection.kind != "record"
    if native:
        metadata["selection"] = selection.model_dump(mode="json")
    key = [record.collection_id, record.layer_id, record.id]
    revision = [record.revision_id, dependencies.id if dependencies else None]
    if native:
        key.append(selection.model_dump(mode="json"))
        revision.append(selection.model_dump(mode="json"))
    media_type = "application/json"
    if selection.kind == "text":
        media_type = "text/plain"
    if selection.kind in {"asset", "raster_window"}:
        asset = next((a for a in record.assets if a.id == selection.asset_id), None)
        if asset is None:
            raise LayerError("NOT_FOUND", "selected source asset is not declared")
        if selection.kind == "asset":
            media_type = asset.media_type
    return SourceRevision(
        authority=AUTHORITY,
        source_id=content_id("layer-member", key),
        revision=content_id("layer-source", revision),
        media_type=media_type,
        metadata_json=canonical(metadata),
    )


class LayerEmbeddingSource:
    """A fixed principal for one execution, or a scoped per-request principal.

    Workers must wrap the WHOLE Pipeline.run in context(), including eligibility
    before preparation. Invocation credentials remain #20's execution-grant concern.
    A shared adapter never captures the first user's identity as a global default.
    """

    requires_binding = True

    def __init__(self, layers, principal=None):
        self.layers, self._principal = layers, principal
        self._context = ContextVar("collection_source_principal", default=None)

    @property
    def principal(self):
        from geonemo.core.access.context import current_principal

        principal = self._context.get() or self._principal or current_principal.get()
        if principal is None:
            raise LayerError("FORBIDDEN", "layer source requires an admitted caller context")
        return principal

    @contextmanager
    def context(self, principal):
        token = self._context.set(principal)
        try:
            yield self
        finally:
            self._context.reset(token)

    def binding(self, scope):
        from geonemo.client.layers import LayerBindingView

        with self.layers.registry.transaction(BINDING_SCOPE) as tx:
            value = tx.get(BINDING_SCOPE, "binding", scope)
        if value is None:
            raise LayerError("NOT_FOUND", "layer corpus binding is unavailable")
        return LayerBindingView.model_validate(value)

    def authorize_scope(self, principal, scope):
        binding = self.binding(scope).binding
        self.layers.descriptor(principal, binding.collection_id, binding.layer_id)

    def watermark(self, scope):
        binding = self.binding(scope).binding
        return self.layer_watermark(self.principal, binding)

    def layer_watermark(self, principal, binding):
        # Generic/external layers have no common global change log. Revalidate
        # this explicitly bounded inventory, including derived ancestry. Large
        # dataset corpora retain their native compact certificate path.
        layer = self.layers.descriptor(principal, binding.collection_id, binding.layer_id)
        sources, cursor, watermark = [], "", None
        while True:
            page = self.layers.page(
                principal, layer.collection_id, layer.id, after=cursor, limit=100
            )
            if watermark is not None and page.source_watermark != watermark:
                raise LayerError("CONFLICT", "layer changed during inventory validation")
            watermark = page.source_watermark
            sources.extend(
                source_for_record(row, selection=binding.selection) for row in page.items
            )
            if len(sources) > binding.max_records:
                raise LayerError("BUDGET_EXHAUSTED", "layer inventory exceeds binding bounds")
            if page.next_cursor is None:
                break
            cursor = page.next_cursor
        with self.context(principal):
            allowed = self.eligible(sources, historical=False)
        if allowed != {source.id for source in sources}:
            raise LayerError("STALE_SOURCE", "layer inventory contains stale ancestry")
        return content_id(
            "layer-inventory",
            [
                layer.version_id,
                watermark,
                binding.selection.model_dump(mode="json"),
                sorted(source.id for source in sources),
            ],
        )

    def _resolve(self, source, *, historical=False):
        if source.authority != AUTHORITY:
            raise LayerError("INVALID_SOURCE", "source authority does not match")
        metadata = json.loads(source.metadata_json)
        if set(metadata) not in ({"pin", "dependencies"}, {"pin", "dependencies", "selection"}):
            raise LayerError("INVALID_SOURCE", "source metadata contract does not match")
        pin = SourcePin.model_validate(metadata["pin"])
        selection = LayerContentSelection.model_validate(metadata.get("selection", {}))
        current = self.layers.descriptor(self.principal, pin.collection_id, pin.layer_id)
        if not historical and current.version_id != pin.layer_version:
            raise LayerError("STALE_SOURCE", "source layer revision changed")
        row = self.layers.read(
            self.principal,
            pin.collection_id,
            pin.layer_id,
            pin.record_id,
            revision_id=pin.record_revision,
            layer_version=pin.layer_version if historical else None,
        )
        dependencies = metadata["dependencies"]
        if dependencies is not None:
            dependencies = DependencyManifest.model_validate(dependencies)
            validate_dependencies(self.layers, self.principal, dependencies, historical=historical)
        derived = getattr(self.layers, "derived_outputs", None)
        if not historical and derived is not None and not derived.eligible(self.principal, row):
            raise LayerError("STALE_SOURCE", "derived source ancestry is stale")
        if source_for_record(row, dependencies=dependencies, selection=selection) != source:
            raise LayerError("STALE_SOURCE", "source identity or ancestry does not match")
        if selection.kind == "text" and not isinstance(
            value_at(row.properties, selection.field), str
        ):
            # Selected content that does not exist is not an eligible member, so
            # bindings and inventory validation exclude it before any read.
            raise LayerError("NOT_FOUND", "selected text property is unavailable")
        if selection.kind in {"asset", "raster_window"}:
            if not hasattr(self.layers, "assets"):
                raise LayerError("DISABLED_CAPABILITY", "native asset reads are unavailable")
            self.layers.authorize(self.principal, current, "asset_read")
            self.layers.adapter(current, "asset_read")
            if selection.kind == "raster_window":
                self.layers.authorize(self.principal, current, "raster_window")
                self.layers.adapter(current, "raster_window")
        return row, selection

    def read(self, source, *, max_bytes):
        if type(max_bytes) is not int or max_bytes < 1:
            raise LayerError("BUDGET_EXHAUSTED", "source read exceeds admitted bounds")
        row, selection = self._resolve(source)
        if selection.kind == "text":
            text = value_at(row.properties, selection.field)
            if not isinstance(text, str):
                raise LayerError("INVALID_SOURCE", "selected text property is unavailable")
            value = text.encode()
        elif selection.kind in {"asset", "raster_window"}:
            args = (self.principal, row.collection_id, row.layer_id, row.id, selection.asset_id)
            if selection.kind == "asset":
                value = self.layers.assets.read(*args)[2]
            else:
                value = (
                    self.layers.assets.window(*args, selection.window).model_dump_json().encode()
                )
        else:
            value = canonical(row.model_dump(mode="json")).encode()
        if len(value) > min(max_bytes, 6 * 1024 * 1024):
            raise LayerError("BUDGET_EXHAUSTED", "selected content exceeds source read bounds")
        # Recheck authoritative revision after potentially slow native decode.
        self._resolve(source)
        return value

    def eligible(self, sources, *, historical):
        if len(sources) > 1000:
            raise LayerError("BUDGET_EXHAUSTED", "source eligibility batch is too large")
        _ = self.principal
        result = set()
        for source in sources:
            try:
                self._resolve(source, historical=historical)
            except LayerError as exc:
                if exc.code not in {"NOT_FOUND", "FORBIDDEN", "STALE_SOURCE"}:
                    raise
            else:
                result.add(source.id)
        return result
