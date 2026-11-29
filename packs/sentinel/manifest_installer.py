# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Guarded host-local installation of checksum-bound Sentinel media manifests."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from geonemo.knowledge.collection_metadata import MEDIA_ASSETS_FIELD

from .catalog import (
    _read_product_receipts,
    _receipt_files,
    _record_identity,
    media_manifest_from_receipt,
)
from .state import resolve_destination, sha256_file

_MIN_RECORDS = 1
_MAX_RECORDS = 20
_MAX_RECORD_ID_BYTES = 2048
_LEGACY_CONTRACT_VERSION = "2.0"
_CURRENT_CONTRACT_VERSION = "2.1"
_S1_PREVIEW_ID = re.compile(r"^(quicklook|preview)-([0-9a-f]{12})$")
_LEGACY_ASSET_FIELDS = (
    "relative_path",
    "byte_size",
    "media_type",
    "label",
    "semantic_role",
    "spectral_band",
    "polarization",
    "resolution_m",
    "georeferencing_required",
    "georeferencing_annotation_path",
    "sha256",
)


class MediaManifestInstallError(RuntimeError):
    """The bounded manifest installation could not be completed safely."""


def _validate_request(
    *,
    collection: str,
    record_ids: Sequence[str],
    apply: bool,
    confirmation: str | None,
) -> tuple[str, ...]:
    if not isinstance(collection, str) or not collection or len(collection.encode()) > 255:
        raise ValueError("collection must be a non-empty value of at most 255 bytes")
    selected = tuple(record_ids)
    if not _MIN_RECORDS <= len(selected) <= _MAX_RECORDS:
        raise ValueError("manifest installation requires 1-20 exact record IDs")
    if any(
        not isinstance(record_id, str)
        or not record_id
        or len(record_id.encode()) > _MAX_RECORD_ID_BYTES
        for record_id in selected
    ):
        raise ValueError("record IDs must be non-empty values of at most 2048 bytes")
    if len(set(selected)) != len(selected):
        raise ValueError("record IDs must be unique")
    if apply and confirmation != collection:
        raise ValueError("--apply requires --confirmation to exactly match the collection")
    return tuple(sorted(selected))


def _verify_checksum_assets(
    receipt: Mapping[str, Any],
    *,
    destination: str | Path,
) -> None:
    """Rehash every declared member while rejecting legacy or unsafe inventories."""

    raw_files = receipt.get("files")
    files = _receipt_files(receipt)
    if not isinstance(raw_files, list) or not files or len(files) != len(raw_files):
        raise MediaManifestInstallError("collector receipt lacks a complete checksum inventory")
    safe_relative = receipt.get("relative_path")
    if not isinstance(safe_relative, str):
        raise MediaManifestInstallError("collector receipt lacks a SAFE-relative path")
    safe_root = resolve_destination(destination, safe_relative)
    if safe_root.is_symlink() or not safe_root.is_dir():
        raise MediaManifestInstallError("collector SAFE is missing or unsafe")
    for relative_path, expected_size, expected_sha256 in files:
        member = resolve_destination(safe_root, relative_path)
        if member.is_symlink() or not member.is_file():
            raise MediaManifestInstallError("collector SAFE checksum asset is missing or unsafe")
        if member.stat().st_size != expected_size:
            raise MediaManifestInstallError("collector SAFE checksum asset size changed")
        if sha256_file(member) != expected_sha256:
            raise MediaManifestInstallError("collector SAFE checksum asset digest changed")


def _desired_manifests(
    destination: str | Path,
    *,
    media_root: str | Path,
    record_ids: tuple[str, ...],
) -> dict[str, dict[str, Any]]:
    receipts: dict[str, Mapping[str, Any]] = {}
    for receipt in _read_product_receipts(destination):
        identity = _record_identity(receipt)
        if identity is None or identity not in record_ids:
            continue
        if identity in receipts:
            raise MediaManifestInstallError(f"duplicate collector receipt for {identity}")
        receipts[identity] = receipt
    missing = sorted(set(record_ids) - receipts.keys())
    if missing:
        raise MediaManifestInstallError(
            "exact record IDs are absent from verified collector receipts: " + ", ".join(missing)
        )

    desired: dict[str, dict[str, Any]] = {}
    for record_id in record_ids:
        receipt = receipts[record_id]
        if receipt.get("verified") is not True:
            raise MediaManifestInstallError(f"collector receipt is not verified: {record_id}")
        _verify_checksum_assets(receipt, destination=destination)
        manifest = media_manifest_from_receipt(
            receipt,
            destination=destination,
            media_root=media_root,
        )
        if manifest is None or manifest.contract_version != "2.1":
            raise MediaManifestInstallError(
                f"collector receipt cannot produce a complete checksum-bound manifest: {record_id}"
            )
        payload = manifest.model_dump(mode="json", exclude_none=True)
        assets = payload.get("assets")
        if (
            not isinstance(assets, list)
            or not assets
            or any(not isinstance(asset, dict) or not asset.get("sha256") for asset in assets)
        ):
            raise MediaManifestInstallError(
                f"derived manifest contains an asset without a checksum: {record_id}"
            )
        desired[record_id] = payload
    return desired


def _connect(dsn: str):
    try:
        import psycopg
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "manifest installation requires the 'gkb' extra: uv pip install -e '.[gkb]'"
        ) from exc
    return psycopg.connect(dsn)


def _json_parameter(value: Mapping[str, Any]) -> Any:
    try:
        from psycopg.types.json import Jsonb
    except ImportError:  # pragma: no cover - _connect reports the actionable dependency
        return json.dumps(value, sort_keys=True, separators=(",", ":"))
    return Jsonb(dict(value))


def _media_manifests_equal(current: Any, desired: Mapping[str, Any]) -> bool:
    """Compare exact manifest content while treating the asset inventory as unordered."""

    if not isinstance(current, Mapping):
        return False

    def normalized(value: Mapping[str, Any]) -> dict[str, Any] | None:
        assets = value.get("assets")
        if not isinstance(assets, list) or any(not isinstance(asset, Mapping) for asset in assets):
            return None
        result = dict(value)
        normalized_assets = []
        for asset in assets:
            normalized_asset = dict(asset)
            relative_path = normalized_asset.get("relative_path")
            if (
                isinstance(relative_path, str)
                and Path(relative_path).suffix.casefold() == ".xsl"
                and normalized_asset.get("media_type")
                in {"application/xml", "application/xslt+xml"}
            ):
                normalized_asset["media_type"] = "application/xml"
            normalized_assets.append(normalized_asset)
        result["assets"] = sorted(
            normalized_assets,
            key=lambda asset: json.dumps(asset, sort_keys=True, separators=(",", ":")),
        )
        return result

    return normalized(current) == normalized(desired)


def _validate_legacy_upgrade(
    current: Any,
    desired: Mapping[str, Any],
    *,
    record_id: str,
) -> None:
    """Prove that a 2.0 manifest is a strict subset of its derived 2.1 replacement."""

    if (
        not isinstance(current, Mapping)
        or current.get("contract_version") != _LEGACY_CONTRACT_VERSION
    ):
        raise MediaManifestInstallError(
            f"catalog already contains a non-identical media manifest: {record_id}"
        )
    if desired.get("contract_version") != _CURRENT_CONTRACT_VERSION:
        raise MediaManifestInstallError(
            f"derived manifest is not contract {_CURRENT_CONTRACT_VERSION}: {record_id}"
        )

    def allowed_label_upgrade(
        legacy_asset: Mapping[str, Any], replacement_asset: Mapping[str, Any]
    ) -> bool:
        replacement_label = replacement_asset.get("label")
        relative_path = replacement_asset.get("relative_path")
        if not isinstance(replacement_label, str) or not isinstance(relative_path, str):
            return False
        if replacement_label != Path(relative_path).name:
            return False
        if (
            legacy_asset.get("label") == "Quicklook"
            and "preview" in legacy_asset.get("roles", [])
            and replacement_asset.get("semantic_role") == "preview"
        ):
            return True
        resolution = replacement_asset.get("resolution_m")
        return (
            isinstance(resolution, (int, float))
            and not isinstance(resolution, bool)
            and legacy_asset.get("label") == f"True color {resolution:g} m"
            and legacy_asset.get("spectral_band") is None
            and replacement_asset.get("spectral_band") is None
            and replacement_asset.get("semantic_role") == "measurement"
        )

    if current.get("product_root") != desired.get("product_root"):
        raise MediaManifestInstallError(
            f"legacy media manifest product_root does not match verified replacement: {record_id}"
        )

    current_assets = current.get("assets")
    desired_assets = desired.get("assets")
    if not isinstance(current_assets, list) or not current_assets:
        raise MediaManifestInstallError(f"legacy media manifest has no assets: {record_id}")
    if not isinstance(desired_assets, list) or not desired_assets:
        raise MediaManifestInstallError(f"verified replacement has no assets: {record_id}")
    desired_by_id = {
        asset.get("id"): asset
        for asset in desired_assets
        if isinstance(asset, Mapping) and isinstance(asset.get("id"), str)
    }
    if len(desired_by_id) != len(desired_assets):
        raise MediaManifestInstallError(
            f"verified replacement contains invalid or duplicate asset IDs: {record_id}"
        )
    desired_by_path = {
        asset.get("relative_path"): asset
        for asset in desired_assets
        if isinstance(asset, Mapping) and isinstance(asset.get("relative_path"), str)
    }
    if len(desired_by_path) != len(desired_assets):
        raise MediaManifestInstallError(
            f"verified replacement contains invalid or duplicate asset paths: {record_id}"
        )
    current_by_id = {
        asset.get("id"): asset
        for asset in current_assets
        if isinstance(asset, Mapping) and isinstance(asset.get("id"), str)
    }
    if len(current_by_id) != len(current_assets):
        raise MediaManifestInstallError(
            f"legacy media manifest contains invalid or duplicate asset IDs: {record_id}"
        )

    def selected_path(
        manifest: Mapping[str, Any], assets_by_id: Mapping[str, Any], field: str
    ) -> str | None:
        selected = manifest.get(field)
        if selected is None:
            return None
        asset = assets_by_id.get(selected)
        if not isinstance(asset, Mapping) or not isinstance(asset.get("relative_path"), str):
            raise MediaManifestInstallError(
                f"legacy media manifest {field} is invalid: {record_id}"
            )
        return asset["relative_path"]

    for field in ("preview_asset_id", "default_inspection_asset_id"):
        if selected_path(current, current_by_id, field) != selected_path(
            desired, desired_by_id, field
        ):
            raise MediaManifestInstallError(
                f"legacy media manifest {field} does not select the verified asset: {record_id}"
            )

    seen: set[str] = set()
    for current_asset in current_assets:
        if not isinstance(current_asset, Mapping) or not isinstance(current_asset.get("id"), str):
            raise MediaManifestInstallError(
                f"legacy media manifest contains an invalid asset: {record_id}"
            )
        asset_id = current_asset["id"]
        if asset_id in seen:
            raise MediaManifestInstallError(
                f"legacy media manifest contains a duplicate asset ID: {record_id}"
            )
        seen.add(asset_id)
        replacement = desired_by_id.get(asset_id)
        if replacement is None:
            by_path = desired_by_path.get(current_asset.get("relative_path"))
            current_match = _S1_PREVIEW_ID.fullmatch(asset_id)
            desired_match = (
                _S1_PREVIEW_ID.fullmatch(str(by_path.get("id")))
                if isinstance(by_path, Mapping)
                else None
            )
            if (
                current_match is not None
                and desired_match is not None
                and current_match.group(1) == "quicklook"
                and desired_match.group(1) == "preview"
                and current_match.group(2) == desired_match.group(2)
            ):
                replacement = by_path
        if replacement is None:
            raise MediaManifestInstallError(
                f"legacy media asset is absent from verified replacement: {record_id}"
            )
        current_roles = current_asset.get("roles")
        replacement_roles = replacement.get("roles")
        if (
            not isinstance(current_roles, list)
            or not current_roles
            or not isinstance(replacement_roles, list)
            or not set(current_roles).issubset(set(replacement_roles))
        ):
            raise MediaManifestInstallError(
                f"legacy media asset roles conflict with verified replacement: {record_id}"
            )
        for field in _LEGACY_ASSET_FIELDS:
            if field not in current_asset or current_asset[field] == replacement.get(field):
                continue
            if field == "label" and allowed_label_upgrade(current_asset, replacement):
                continue
            raise MediaManifestInstallError(
                f"legacy media asset {field} conflicts with verified replacement: {record_id}"
            )


def install_media_manifests(
    destination: str | Path,
    *,
    media_root: str | Path,
    dsn: str,
    collection: str,
    record_ids: Sequence[str],
    apply: bool = False,
    confirmation: str | None = None,
    upgrade_legacy_v2: bool = False,
    connect: Callable[[str], Any] | None = None,
) -> dict[str, Any]:
    """Plan or atomically install `_media_assets` for 1-20 exact catalog rows.

    Dry-run is the default. Apply locks all selected rows in one transaction and
    changes only the private ``_media_assets`` member of ``metadata``.
    """

    selected = _validate_request(
        collection=collection,
        record_ids=record_ids,
        apply=apply,
        confirmation=confirmation,
    )
    desired = _desired_manifests(
        destination,
        media_root=media_root,
        record_ids=selected,
    )
    connector = connect or _connect
    suffix = " FOR UPDATE" if apply else ""
    with connector(dsn) as connection:
        rows = connection.execute(
            "SELECT source_id, source_checksum, metadata "
            "FROM catalog.image_records "
            "WHERE collection=%s AND source_id = ANY(%s) "
            f"ORDER BY source_id{suffix}",
            (collection, list(selected)),
        ).fetchall()
        by_id = {str(row[0]): row for row in rows}
        missing = sorted(set(selected) - by_id.keys())
        if missing:
            raise MediaManifestInstallError(
                "exact record IDs are absent from the catalog collection: " + ", ".join(missing)
            )

        changes: list[dict[str, Any]] = []
        pending_updates: list[tuple[str, dict[str, Any]]] = []
        for record_id in selected:
            _source_id, source_checksum, metadata = by_id[record_id]
            manifest = desired[record_id]
            if source_checksum != manifest.get("tree_sha256"):
                raise MediaManifestInstallError(
                    f"catalog source checksum does not match collector receipt: {record_id}"
                )
            current_metadata = dict(metadata or {})
            has_manifest = MEDIA_ASSETS_FIELD in current_metadata
            current = current_metadata.get(MEDIA_ASSETS_FIELD)
            action = "unchanged"
            if has_manifest and not _media_manifests_equal(current, manifest):
                if not upgrade_legacy_v2:
                    raise MediaManifestInstallError(
                        f"catalog already contains a non-identical media manifest: {record_id}"
                    )
                _validate_legacy_upgrade(current, manifest, record_id=record_id)
                action = "upgrade"
            elif not has_manifest:
                action = "update"
            changed = action != "unchanged"
            digest = hashlib.sha256(
                json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()
            ).hexdigest()
            changes.append(
                {
                    "record_id": record_id,
                    "action": action,
                    "manifest_sha256": digest,
                    "asset_count": len(manifest["assets"]),
                }
            )
            if changed:
                pending_updates.append((record_id, manifest))

        if apply:
            for record_id, manifest in pending_updates:
                result = connection.execute(
                    "UPDATE catalog.image_records "
                    "SET metadata=jsonb_set(COALESCE(metadata, '{}'::jsonb), "
                    "'{_media_assets}', %s, true) "
                    "WHERE collection=%s AND source_id=%s",
                    (_json_parameter(manifest), collection, record_id),
                )
                if result.rowcount != 1:
                    raise MediaManifestInstallError(
                        f"catalog row changed during manifest installation: {record_id}"
                    )

    changed_count = sum(item["action"] != "unchanged" for item in changes)
    return {
        "mode": "applied" if apply else "dry-run",
        "collection": collection,
        "requested": len(selected),
        "changed": changed_count,
        "unchanged": len(selected) - changed_count,
        "records": changes,
    }


__all__ = ["MediaManifestInstallError", "install_media_manifests"]
