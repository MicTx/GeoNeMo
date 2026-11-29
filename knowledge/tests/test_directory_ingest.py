# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest
from PIL import Image

from geonemo.core.config import Settings
from geonemo.knowledge.directory_ingest import (
    UnsafeIngestDirectoryError,
    catalog_draft,
    discover_media,
    resolve_ingest_directory,
)


def _settings(root: Path) -> Settings:
    return Settings(media_roots=[root], max_ingest_directory_files=2)


def test_directory_discovery_is_root_bounded_and_deterministic(tmp_path: Path) -> None:
    root = tmp_path / "media"
    directory = root / "images"
    directory.mkdir(parents=True)
    Image.new("RGB", (8, 6), "red").save(directory / "scene.png")
    (directory / "notes.txt").write_text("not media", encoding="utf-8")

    resolved, selected_root = resolve_ingest_directory("images", _settings(root))
    first = discover_media(resolved, selected_root, limit=2)
    second = discover_media(resolved, selected_root, limit=2)

    assert [item.record_id for item in first] == [item.record_id for item in second]
    assert [item.relative_path for item in first] == ["images/scene.png"]
    draft = catalog_draft(first[0], _settings(root))
    assert draft.metadata == {
        "filename": "scene.png",
        "relative_path": "images/scene.png",
        "width": 8,
        "height": 6,
        "format": "PNG",
        "source_checksum": hashlib.sha256((directory / "scene.png").read_bytes()).hexdigest(),
        "media_type": "image/png",
    }
    assert str(root) not in draft.id


def test_directory_resolution_rejects_escape_and_external_symlink(tmp_path: Path) -> None:
    root = tmp_path / "media"
    root.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (root / "escape").symlink_to(outside, target_is_directory=True)

    with pytest.raises(UnsafeIngestDirectoryError):
        resolve_ingest_directory("../outside", _settings(root))
    with pytest.raises(UnsafeIngestDirectoryError):
        resolve_ingest_directory("escape", _settings(root))


def test_directory_resolution_skips_missing_configured_roots(tmp_path: Path) -> None:
    root = tmp_path / "media"
    root.mkdir()
    settings = Settings(media_roots=[tmp_path / "missing", root])

    resolved, selected_root = resolve_ingest_directory(".", settings)

    assert resolved == root.resolve()
    assert selected_root == root.resolve()


def test_record_ids_do_not_collide_across_configured_roots(tmp_path: Path) -> None:
    records = []
    for root_name in ("first", "second"):
        root = tmp_path / root_name
        root.mkdir()
        Image.new("RGB", (2, 2), "blue").save(root / "scene.png")
        records.append(discover_media(root, root, limit=1)[0])

    assert records[0].relative_path == records[1].relative_path
    assert records[0].record_id != records[1].record_id


def test_directory_discovery_enforces_file_limit(tmp_path: Path) -> None:
    root = tmp_path / "media"
    root.mkdir()
    for index in range(3):
        Image.new("RGB", (2, 2), "blue").save(root / f"{index}.png")

    with pytest.raises(UnsafeIngestDirectoryError, match="2-file limit"):
        discover_media(root, root, limit=2)


def test_shared_image_read_rejects_symlinks_escape_and_oversize_before_open(tmp_path, monkeypatch):
    from geonemo.knowledge import media_inputs

    root = tmp_path / "media"
    root.mkdir()
    path = root / "scene.png"
    Image.new("RGB", (2, 2), "red").save(path)
    settings = _settings(root)
    outside = tmp_path / "outside.png"
    outside.write_bytes(path.read_bytes())
    link = root / "link.png"
    link.symlink_to(path)
    for untrusted in (outside, link):
        with pytest.raises(media_inputs.UnsafeMediaInputError):
            media_inputs.image_bytes(str(untrusted), settings)

    def forbidden(*_args, **_kwargs):
        pytest.fail("oversize image must be rejected before opening content")

    monkeypatch.setattr(media_inputs.os, "open", forbidden)
    with pytest.raises(media_inputs.UnsafeMediaInputError) as error:
        media_inputs.image_bytes(str(path), settings, max_bytes=1)
    assert error.value.category == "budget_exhausted"


def test_shared_image_read_accepts_atime_updates_but_rejects_content_changes(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from geonemo.knowledge import media_inputs

    path = tmp_path / "scene.png"
    Image.new("RGB", (2, 2), "red").save(path)
    expected = path.read_bytes()
    original_fstat = media_inputs.os.fstat
    fields = ("st_dev", "st_ino", "st_mode", "st_size", "st_mtime_ns", "st_ctime_ns")

    def atime_changed(fd):
        value = original_fstat(fd)
        return SimpleNamespace(**{field: getattr(value, field) for field in fields}, st_atime=0)

    monkeypatch.setattr(media_inputs.os, "fstat", atime_changed)
    assert media_inputs.image_bytes(str(path), _settings(tmp_path)) == (expected, "image/png")
    calls = 0

    def content_changed(fd):
        nonlocal calls
        calls += 1
        if calls == 2:
            path.write_bytes(b"changed")
        return original_fstat(fd)

    monkeypatch.setattr(media_inputs.os, "fstat", content_changed)
    with pytest.raises(media_inputs.UnsafeMediaInputError, match="changed during reading"):
        media_inputs.image_bytes(str(path), _settings(tmp_path))


def test_directory_registration_rechecks_discovered_paths_before_read(tmp_path):
    root = tmp_path / "media"
    root.mkdir()
    path = root / "scene.png"
    Image.new("RGB", (2, 2), "red").save(path)
    discovered = discover_media(root, root, limit=1)[0]
    outside = tmp_path / "outside.png"
    path.replace(outside)
    path.symlink_to(outside)
    with pytest.raises(ValueError, match="non-symlink"):
        catalog_draft(discovered, _settings(root))
    path.unlink()
    path.write_bytes(outside.read_bytes())
    with pytest.raises(ValueError, match="byte limit"):
        catalog_draft(
            discovered, Settings(_env_file=None, media_roots=[root], max_ingest_media_bytes=1)
        )
