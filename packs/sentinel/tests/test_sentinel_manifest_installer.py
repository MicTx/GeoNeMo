# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from geonemo.packs.sentinel import manifest_installer
from geonemo.packs.sentinel.manifest_installer import (
    MediaManifestInstallError,
    install_media_manifests,
)


class _Result:
    def __init__(self, rows: list[tuple[Any, ...]] | None = None, *, rowcount: int = 0) -> None:
        self._rows = rows or []
        self.rowcount = rowcount

    def fetchall(self) -> list[tuple[Any, ...]]:
        return self._rows


class _Connection:
    def __init__(self, rows: list[tuple[Any, ...]]) -> None:
        self.rows = rows
        self.calls: list[tuple[str, Any]] = []
        self.exited_with: type[BaseException] | None = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, *_args):
        self.exited_with = exc_type

    def execute(self, sql: str, params: Any = None) -> _Result:
        self.calls.append((sql, params))
        if sql.startswith("SELECT"):
            return _Result(self.rows)
        return _Result(rowcount=1)


def _manifest(tree: str = "cd" * 32) -> dict[str, Any]:
    return {
        "contract_version": "2.1",
        "product_root": "sentinel/S2.SAFE",
        "preview_asset_id": "manifest-1",
        "default_inspection_asset_id": None,
        "assets": [
            {
                "id": "manifest-1",
                "relative_path": "manifest.safe",
                "byte_size": 8,
                "media_type": "application/xml",
                "label": "manifest.safe",
                "roles": ["preview", "download"],
                "sha256": "ab" * 32,
            }
        ],
        "tree_sha256": tree,
    }


def _legacy_manifest() -> dict[str, Any]:
    return {
        "contract_version": "2.0",
        "product_root": "sentinel/S2.SAFE",
        "preview_asset_id": "manifest-1",
        "default_inspection_asset_id": None,
        "assets": [
            {
                "id": "manifest-1",
                "relative_path": "manifest.safe",
                "byte_size": 8,
                "media_type": "application/xml",
                "label": "manifest.safe",
                "roles": ["preview"],
            }
        ],
    }


def _invoke(monkeypatch, connection: _Connection, *, apply: bool = False, confirmation=None):
    record_id = "sentinel:sentinel-2-l2a:S2_TEST:" + "ef" * 32
    monkeypatch.setattr(
        manifest_installer,
        "_desired_manifests",
        lambda *_args, **_kwargs: {record_id: _manifest()},
    )
    result = install_media_manifests(
        "/unused",
        media_root="/unused",
        dsn="postgresql://unused",
        collection="imagery",
        record_ids=(record_id,),
        apply=apply,
        confirmation=confirmation,
        connect=lambda _dsn: connection,
    )
    return record_id, result


@pytest.mark.parametrize("count", [0, 21])
def test_installer_requires_one_to_twenty_exact_ids(monkeypatch, count: int) -> None:
    with pytest.raises(ValueError, match="1-20"):
        install_media_manifests(
            "/unused",
            media_root="/unused",
            dsn="postgresql://unused",
            collection="imagery",
            record_ids=tuple(f"id-{index}" for index in range(count)),
            connect=lambda _dsn: None,
        )


def test_apply_requires_exact_collection_confirmation() -> None:
    with pytest.raises(ValueError, match="exactly match"):
        install_media_manifests(
            "/unused",
            media_root="/unused",
            dsn="postgresql://unused",
            collection="imagery",
            record_ids=("id",),
            apply=True,
            confirmation="other",
            connect=lambda _dsn: None,
        )


def test_dry_run_reads_without_locking_or_writing(monkeypatch) -> None:
    record_id = "sentinel:sentinel-2-l2a:S2_TEST:" + "ef" * 32
    connection = _Connection([(record_id, "cd" * 32, {"preserved": True})])

    _record_id, result = _invoke(monkeypatch, connection)

    assert result["mode"] == "dry-run"
    assert result["changed"] == 1
    sql = "\n".join(call[0] for call in connection.calls)
    assert "FOR UPDATE" not in sql
    assert "UPDATE catalog.image_records" not in sql


def test_apply_row_locks_and_updates_only_media_member(monkeypatch) -> None:
    record_id = "sentinel:sentinel-2-l2a:S2_TEST:" + "ef" * 32
    connection = _Connection([(record_id, "cd" * 32, {"preserved": {"all": "other state"}})])

    _record_id, result = _invoke(
        monkeypatch,
        connection,
        apply=True,
        confirmation="imagery",
    )

    assert result["mode"] == "applied"
    assert len(connection.calls) == 2
    select_sql, update_sql = (call[0] for call in connection.calls)
    assert select_sql.endswith("FOR UPDATE")
    assert (
        "SET metadata=jsonb_set(COALESCE(metadata, '{}'::jsonb), "
        "'{_media_assets}', %s, true)" in update_sql
    )
    assert "updated_at" not in update_sql
    assert connection.exited_with is None


def test_apply_is_atomic_when_an_exact_row_is_missing(monkeypatch) -> None:
    connection = _Connection([])
    with pytest.raises(MediaManifestInstallError, match="absent from the catalog"):
        _invoke(monkeypatch, connection, apply=True, confirmation="imagery")

    assert connection.exited_with is MediaManifestInstallError
    assert len(connection.calls) == 1
    assert connection.calls[0][0].endswith("FOR UPDATE")


def test_catalog_checksum_must_match_verified_receipt(monkeypatch) -> None:
    record_id = "sentinel:sentinel-2-l2a:S2_TEST:" + "ef" * 32
    connection = _Connection([(record_id, "00" * 32, {})])

    with pytest.raises(MediaManifestInstallError, match="source checksum"):
        _invoke(monkeypatch, connection, apply=True, confirmation="imagery")

    assert len(connection.calls) == 1


def test_nonidentical_existing_manifest_aborts_batch_before_any_update(monkeypatch) -> None:
    first = "sentinel:sentinel-2-l2a:FIRST:" + "11" * 32
    second = "sentinel:sentinel-2-l2a:SECOND:" + "22" * 32
    desired = {first: _manifest(), second: _manifest()}
    monkeypatch.setattr(
        manifest_installer,
        "_desired_manifests",
        lambda *_args, **_kwargs: desired,
    )
    connection = _Connection(
        [
            (first, "cd" * 32, {"preserved": True}),
            (second, "cd" * 32, {"_media_assets": {"different": True}}),
        ]
    )

    with pytest.raises(MediaManifestInstallError, match="non-identical"):
        install_media_manifests(
            "/unused",
            media_root="/unused",
            dsn="postgresql://unused",
            collection="imagery",
            record_ids=(first, second),
            apply=True,
            confirmation="imagery",
            connect=lambda _dsn: connection,
        )

    assert connection.exited_with is MediaManifestInstallError
    assert len(connection.calls) == 1
    assert connection.calls[0][0].endswith("FOR UPDATE")


def test_existing_manifest_is_unchanged_when_only_asset_order_differs(monkeypatch) -> None:
    record_id = "sentinel:sentinel-2-l2a:S2_TEST:" + "ef" * 32
    desired = _manifest()
    desired["assets"].append(
        {
            "id": "second",
            "relative_path": "second.jp2",
            "byte_size": 4,
            "media_type": "image/jp2",
            "label": "second.jp2",
            "roles": ["inspection", "download"],
            "sha256": "12" * 32,
        }
    )
    current = {**desired, "assets": list(reversed(desired["assets"]))}
    connection = _Connection([(record_id, "cd" * 32, {"_media_assets": current})])
    monkeypatch.setattr(
        manifest_installer,
        "_desired_manifests",
        lambda *_args, **_kwargs: {record_id: desired},
    )

    result = install_media_manifests(
        "/unused",
        media_root="/unused",
        dsn="postgresql://unused",
        collection="imagery",
        record_ids=(record_id,),
        apply=True,
        confirmation="imagery",
        connect=lambda _dsn: connection,
    )

    assert result["changed"] == 0
    assert result["unchanged"] == 1
    assert result["records"][0]["action"] == "unchanged"
    assert len(connection.calls) == 1


def test_existing_xsl_manifest_accepts_only_the_historical_mime_alias(monkeypatch) -> None:
    record_id = "sentinel:sentinel-2-l2a:S2_TEST:" + "ef" * 32
    desired = _manifest()
    desired["assets"][0]["relative_path"] = "HTML/UserProduct_index.xsl"
    current = {
        **desired,
        "assets": [{**desired["assets"][0], "media_type": "application/xslt+xml"}],
    }
    connection = _Connection([(record_id, "cd" * 32, {"_media_assets": current})])
    monkeypatch.setattr(
        manifest_installer,
        "_desired_manifests",
        lambda *_args, **_kwargs: {record_id: desired},
    )

    result = install_media_manifests(
        "/unused",
        media_root="/unused",
        dsn="postgresql://unused",
        collection="imagery",
        record_ids=(record_id,),
        connect=lambda _dsn: connection,
    )

    assert result["changed"] == 0
    assert result["records"][0]["action"] == "unchanged"

    current["assets"][0]["media_type"] = "text/plain"
    with pytest.raises(MediaManifestInstallError, match="non-identical"):
        install_media_manifests(
            "/unused",
            media_root="/unused",
            dsn="postgresql://unused",
            collection="imagery",
            record_ids=(record_id,),
            connect=lambda _dsn: connection,
        )


def test_compatible_legacy_manifest_requires_explicit_upgrade_flag(monkeypatch) -> None:
    record_id = "sentinel:sentinel-2-l2a:S2_TEST:" + "ef" * 32
    connection = _Connection([(record_id, "cd" * 32, {"_media_assets": _legacy_manifest()})])

    with pytest.raises(MediaManifestInstallError, match="non-identical"):
        _invoke(monkeypatch, connection)

    assert len(connection.calls) == 1


@pytest.mark.parametrize("apply", [False, True])
def test_explicit_compatible_legacy_upgrade_is_bounded(monkeypatch, apply: bool) -> None:
    record_id = "sentinel:sentinel-2-l2a:S2_TEST:" + "ef" * 32
    connection = _Connection([(record_id, "cd" * 32, {"_media_assets": _legacy_manifest()})])
    monkeypatch.setattr(
        manifest_installer,
        "_desired_manifests",
        lambda *_args, **_kwargs: {record_id: _manifest()},
    )

    result = install_media_manifests(
        "/unused",
        media_root="/unused",
        dsn="postgresql://unused",
        collection="imagery",
        record_ids=(record_id,),
        apply=apply,
        confirmation="imagery" if apply else None,
        upgrade_legacy_v2=True,
        connect=lambda _dsn: connection,
    )

    assert result["changed"] == 1
    assert result["records"][0]["action"] == "upgrade"
    assert len(connection.calls) == (2 if apply else 1)


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        (lambda manifest: manifest.update(product_root="other/S2.SAFE"), "product_root"),
        (
            lambda manifest: manifest["assets"][0].update(byte_size=9),
            "byte_size conflicts",
        ),
        (
            lambda manifest: manifest["assets"][0].update(label="invented"),
            "label conflicts",
        ),
        (
            lambda manifest: manifest["assets"][0].update(roles=["preview", "arbitrary"]),
            "roles conflict",
        ),
        (
            lambda manifest: manifest["assets"][0].update(id="unknown"),
            "preview_asset_id is invalid",
        ),
    ],
)
def test_legacy_upgrade_rejects_conflicts_before_writing(
    monkeypatch, mutation, message: str
) -> None:
    record_id = "sentinel:sentinel-2-l2a:S2_TEST:" + "ef" * 32
    legacy = _legacy_manifest()
    mutation(legacy)
    connection = _Connection([(record_id, "cd" * 32, {"_media_assets": legacy})])
    monkeypatch.setattr(
        manifest_installer,
        "_desired_manifests",
        lambda *_args, **_kwargs: {record_id: _manifest()},
    )

    with pytest.raises(MediaManifestInstallError, match=message):
        install_media_manifests(
            "/unused",
            media_root="/unused",
            dsn="postgresql://unused",
            collection="imagery",
            record_ids=(record_id,),
            apply=True,
            confirmation="imagery",
            upgrade_legacy_v2=True,
            connect=lambda _dsn: connection,
        )

    assert len(connection.calls) == 1


def test_legacy_s1_quicklook_id_migrates_to_preview_id_by_same_asset_path(
    monkeypatch,
) -> None:
    record_id = "sentinel:sentinel-1-grd:S1_TEST:" + "ef" * 32
    legacy = _legacy_manifest()
    legacy["preview_asset_id"] = "quicklook-123456789abc"
    legacy["assets"][0]["id"] = "quicklook-123456789abc"
    replacement = _manifest()
    replacement["preview_asset_id"] = "preview-123456789abc"
    replacement["assets"][0]["id"] = "preview-123456789abc"
    connection = _Connection([(record_id, "cd" * 32, {"_media_assets": legacy})])
    monkeypatch.setattr(
        manifest_installer,
        "_desired_manifests",
        lambda *_args, **_kwargs: {record_id: replacement},
    )

    result = install_media_manifests(
        "/unused",
        media_root="/unused",
        dsn="postgresql://unused",
        collection="imagery",
        record_ids=(record_id,),
        upgrade_legacy_v2=True,
        connect=lambda _dsn: connection,
    )

    assert result["records"][0]["action"] == "upgrade"


@pytest.mark.parametrize(
    ("legacy_label", "semantic_role", "resolution"),
    [("Quicklook", "preview", None), ("True color 20 m", "measurement", 20.0)],
)
def test_known_legacy_display_labels_upgrade_to_canonical_filenames(
    monkeypatch, legacy_label: str, semantic_role: str, resolution: float | None
) -> None:
    record_id = "sentinel:sentinel-2-l2a:S2_TEST:" + "ef" * 32
    legacy = _legacy_manifest()
    legacy["assets"][0]["label"] = legacy_label
    replacement = _manifest()
    replacement["assets"][0]["label"] = "manifest.safe"
    replacement["assets"][0]["semantic_role"] = semantic_role
    if resolution is not None:
        legacy["assets"][0]["resolution_m"] = resolution
        replacement["assets"][0]["resolution_m"] = resolution
    connection = _Connection([(record_id, "cd" * 32, {"_media_assets": legacy})])
    monkeypatch.setattr(
        manifest_installer,
        "_desired_manifests",
        lambda *_args, **_kwargs: {record_id: replacement},
    )

    result = install_media_manifests(
        "/unused",
        media_root="/unused",
        dsn="postgresql://unused",
        collection="imagery",
        record_ids=(record_id,),
        upgrade_legacy_v2=True,
        connect=lambda _dsn: connection,
    )

    assert result["records"][0]["action"] == "upgrade"


def test_derivation_rejects_an_unverified_receipt(monkeypatch) -> None:
    record_id = "sentinel:sentinel-2-l2a:S2_TEST:" + "ef" * 32
    monkeypatch.setattr(
        manifest_installer,
        "_read_product_receipts",
        lambda _destination: [
            {
                "provider_collection": "sentinel-2-l2a",
                "provider_item_id": "S2_TEST",
                "inventory_sha256": "ef" * 32,
                "verified": False,
            }
        ],
    )

    with pytest.raises(MediaManifestInstallError, match="not verified"):
        manifest_installer._desired_manifests(
            "/unused",
            media_root="/unused",
            record_ids=(record_id,),
        )


def test_derivation_rejects_legacy_unhashed_manifest(monkeypatch) -> None:
    record_id = "sentinel:sentinel-2-l2a:S2_TEST:" + "ef" * 32
    receipt = {
        "provider_collection": "sentinel-2-l2a",
        "provider_item_id": "S2_TEST",
        "inventory_sha256": "ef" * 32,
        "verified": True,
    }
    monkeypatch.setattr(
        manifest_installer,
        "_read_product_receipts",
        lambda _destination: [receipt],
    )
    monkeypatch.setattr(manifest_installer, "_verify_checksum_assets", lambda *_a, **_kw: None)
    monkeypatch.setattr(
        manifest_installer,
        "media_manifest_from_receipt",
        lambda *_a, **_kw: SimpleNamespace(contract_version="2.0"),
    )

    with pytest.raises(MediaManifestInstallError, match="complete checksum-bound"):
        manifest_installer._desired_manifests(
            "/unused",
            media_root="/unused",
            record_ids=(record_id,),
        )


def test_checksum_verification_detects_tampered_safe_member(tmp_path: Path) -> None:
    safe = tmp_path / "S2_TEST.SAFE"
    safe.mkdir()
    member = safe / "manifest.safe"
    member.write_bytes(b"changed")
    receipt = {
        "relative_path": "S2_TEST.SAFE",
        "files": [
            {
                "path": "manifest.safe",
                "bytes": len(b"changed"),
                "sha256": "ab" * 32,
            }
        ],
    }

    with pytest.raises(MediaManifestInstallError, match="digest changed"):
        manifest_installer._verify_checksum_assets(receipt, destination=tmp_path)
