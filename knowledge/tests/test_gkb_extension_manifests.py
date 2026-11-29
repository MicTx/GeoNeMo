# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Each part pins its own GKB extension schemas; the registry loads them all (P68)."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
import yaml

from geonemo.knowledge.gkb.extensions import (
    MANIFEST,
    ExtensionSchemaRegistry,
    _digest,
    assemble,
    read_manifest,
)

SCHEMA = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "type": "object",
    "properties": {"score": {"type": "number"}},
    "required": ["score"],
}


def _folder(path: Path, *entries: tuple[str, str, dict]) -> Path:
    """A manifest folder pinning ``(namespace, file name, schema)`` entries at version 1.0.0."""
    path.mkdir(parents=True, exist_ok=True)
    listed = []
    for namespace, name, schema in entries:
        (path / name).write_text(json.dumps(schema, indent=2) + "\n", encoding="utf-8")
        listed.append(
            {"namespace": namespace, "version": "1.0.0", "schema": name, "sha256": _digest(schema)}
        )
    document = {"schema_registry": "1.0", "extensions": listed}
    (path / MANIFEST).write_text(yaml.safe_dump(document, sort_keys=False), encoding="utf-8")
    return path


def test_the_registry_adds_each_part_manifest_to_the_root(tmp_path: Path) -> None:
    root = _folder(tmp_path / "root", ("toolkit.example/v1", "toolkit.json", SCHEMA))
    part = _folder(tmp_path / "part", ("pack.example/v1", "pack.json", SCHEMA))
    registry = ExtensionSchemaRegistry.from_directory(root, parts=[part])
    assert registry.namespaces() == ("pack.example/v1", "toolkit.example/v1")
    assert registry.inspect({"pack.example/v1": {"score": 1}})[0].status == "valid"
    assert registry.inspect({"pack.example/v1": {}})[0].status == "invalid"
    # Without a root, as in development and tests, the parts' schemas still apply.
    alone = ExtensionSchemaRegistry.from_directory(tmp_path / "missing", parts=[part])
    assert alone.namespaces() == ("pack.example/v1",)


def test_an_assembled_folder_repeats_its_parts_and_loads_the_same(tmp_path: Path) -> None:
    root = _folder(tmp_path / "root", ("toolkit.example/v1", "toolkit.json", SCHEMA))
    part = _folder(tmp_path / "part", ("pack.example/v1", "pack.json", SCHEMA))
    assembled = tmp_path / "assembled"
    shutil.copytree(root, assembled)
    assemble(assembled, [part])

    assert [entry["namespace"] for entry in read_manifest(assembled)] == [
        "toolkit.example/v1",
        "pack.example/v1",
    ]
    assert (assembled / "pack.json").read_bytes() == (part / "pack.json").read_bytes()
    alone = ExtensionSchemaRegistry.from_directory(assembled)
    with_parts = ExtensionSchemaRegistry.from_directory(assembled, parts=[part])
    separate = ExtensionSchemaRegistry.from_directory(root, parts=[part])
    assert alone.describe() == with_parts.describe() == separate.describe()


def test_a_conflicting_repeat_is_refused(tmp_path: Path) -> None:
    root = _folder(tmp_path / "root", ("pack.example/v1", "pack.json", SCHEMA))
    changed = {**SCHEMA, "required": []}
    part = _folder(tmp_path / "part", ("pack.example/v1", "pack.json", changed))
    with pytest.raises(ValueError, match="duplicate extension schema"):
        ExtensionSchemaRegistry.from_directory(root, parts=[part])

    twice = _folder(
        tmp_path / "twice",
        ("pack.example/v1", "one.json", SCHEMA),
        ("pack.example/v1", "two.json", SCHEMA),
    )
    with pytest.raises(ValueError, match="duplicate extension schema"):
        ExtensionSchemaRegistry.from_directory(twice)


def test_a_part_folder_needs_its_manifest_and_pinned_bytes(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        ExtensionSchemaRegistry.from_directory(None, parts=[tmp_path / "empty"])
    part = _folder(tmp_path / "part", ("pack.example/v1", "pack.json", SCHEMA))
    (part / "pack.json").write_text(json.dumps({**SCHEMA, "required": []}), encoding="utf-8")
    with pytest.raises(ValueError, match="digest mismatch"):
        ExtensionSchemaRegistry.from_directory(None, parts=[part])


def test_assembly_refuses_what_one_folder_cannot_hold(tmp_path: Path) -> None:
    root = _folder(tmp_path / "root", ("toolkit.example/v1", "shared.json", SCHEMA))

    duplicate = _folder(tmp_path / "duplicate", ("toolkit.example/v1", "other.json", SCHEMA))
    with pytest.raises(ValueError, match="duplicate extension schema"):
        assemble(root, [duplicate])

    clash = _folder(tmp_path / "clash", ("pack.example/v1", "shared.json", {**SCHEMA, "a": 1}))
    with pytest.raises(ValueError, match="two extension schemas are named shared.json"):
        assemble(root, [clash])

    nested = _folder(tmp_path / "nested", ("pack.example/v1", "pack.json", SCHEMA))
    manifest = yaml.safe_load((nested / MANIFEST).read_text())
    (nested / "sub").mkdir()
    shutil.move(nested / "pack.json", nested / "sub/pack.json")
    manifest["extensions"][0]["schema"] = "sub/pack.json"
    (nested / MANIFEST).write_text(yaml.safe_dump(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="must sit beside its manifest"):
        assemble(root, [nested])
    # Nothing was added by the refused assemblies.
    assert [entry["namespace"] for entry in read_manifest(root)] == ["toolkit.example/v1"]
