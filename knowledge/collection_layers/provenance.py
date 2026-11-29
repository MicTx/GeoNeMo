# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bounded exact-source ancestry for both embedded and nonembedded inputs."""

from geonemo.client.layers import DependencyManifest, SourcePin

from .contracts import LayerError


def pin_record(record, *, role="input", member=None):
    return SourcePin(
        collection_id=record.collection_id,
        layer_id=record.layer_id,
        record_id=record.id,
        layer_version=record.layer_version,
        record_revision=record.revision_id,
        role=role,
        member=member or {},
    )


def validate_dependencies(service, principal, manifest: DependencyManifest, *, historical=False):
    """Fail closed when even one required revision is unavailable or revoked.

    Member selectors are retained as ancestry; format-specific member validation
    is the admitted preparer's responsibility, not implied by source existence.
    """
    records = []
    for pin in manifest.inputs:
        # Always admit against current policy even when reading an older schema.
        current = service.descriptor(principal, pin.collection_id, pin.layer_id)
        if not historical and current.version_id != pin.layer_version:
            raise LayerError("STALE_SOURCE", "dependency layer revision changed")
        row = service.read(
            principal,
            pin.collection_id,
            pin.layer_id,
            pin.record_id,
            revision_id=pin.record_revision,
            layer_version=pin.layer_version if historical else None,
        )
        records.append(row)
    return records
