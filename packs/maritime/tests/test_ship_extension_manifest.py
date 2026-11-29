# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The maritime pack pins its Ship v4 GKB extension schemas in its own manifest (P68)."""

from __future__ import annotations

import fnmatch
import shutil
import tomllib
from pathlib import Path

from geonemo.core.config import Settings
from geonemo.core.parts import load_parts
from geonemo.core.runtime import ServiceRuntime
from geonemo.knowledge.gkb.extensions import ExtensionSchemaRegistry, assemble
from geonemo.packs.maritime.vessel_detection.part import SCHEMAS

ROOT = Path(__file__).resolve().parents[3]
PART = "geonemo.packs.maritime.vessel_detection.part"
# The Ship v4 entries as the single manifest pinned them before the split.
SHIP = [
    {
        "namespace": "geonemo.ship-detection/v4",
        "version": "4.0.0",
        "sha256": "7330290a2dcc85e1228a1778671cc45fbb38379ec55933d56edd48295559229a",
    },
    {
        "namespace": "geonemo.ship-observation/v4",
        "version": "4.0.0",
        "sha256": "6e2ba5da17c410690c6019b43a81729d59f0ba51cb4cd47dc4cacdd9ab719df5",
    },
]
REVIEW = {
    "namespace": "gkb.review/v1",
    "version": "1.0.0",
    "sha256": "d926d28effd55762151da9cce993562a58bba39a4fbab3ccf7cff956cc945a26",
}


def test_the_pack_manifest_pins_the_ship_schemas() -> None:
    assert SCHEMAS == ROOT / "packs/maritime/schemas"
    assert ExtensionSchemaRegistry.from_directory(None, parts=[SCHEMAS]).describe() == SHIP
    assert load_parts([PART]).gkb_extensions == [SCHEMAS]


def test_the_wheel_carries_the_manifest_and_its_schemas() -> None:
    pyproject = tomllib.loads((ROOT / "packs/maritime/pyproject.toml").read_text())
    patterns = pyproject["tool"]["setuptools"]["package-data"]["geonemo.packs.maritime"]
    files = sorted(path.relative_to(SCHEMAS.parent).as_posix() for path in SCHEMAS.iterdir())
    assert files == [
        "schemas/geonemo.ship-detection-v4.schema.json",
        "schemas/geonemo.ship-observation-v4.schema.json",
        "schemas/manifest.yaml",
    ]
    assert all(any(fnmatch.fnmatch(name, pattern) for pattern in patterns) for name in files)


def _runtime(tmp_path: Path, extensions: Path) -> ServiceRuntime:
    settings = Settings(
        gkb_enabled=False,
        gkb_root=tmp_path / "canonical-gkb",
        state_root=tmp_path / "state",
        extension_registry_root=extensions,
        catalog_database_url="postgresql://runtime@127.0.0.1:1/catalog",
        gkb_database_url="postgresql://runtime@127.0.0.1:1/gkb",
        telemetry_database_url="postgresql://runtime@127.0.0.1:1/telemetry",
    )
    return ServiceRuntime.from_environment(settings=settings)


def test_the_runtime_adds_the_pack_schemas_to_the_image_registry(tmp_path: Path) -> None:
    # The image's /app/extensions already lists the pack's entries; they count once.
    image = tmp_path / "extensions"
    shutil.copytree(ROOT / "knowledge/gkb/extensions", image)
    shutil.copy(ROOT / "contracts/schemas/gkb/gkb.review-v1.schema.json", image)
    assemble(image, [SCHEMAS])
    runtime = _runtime(tmp_path, image)
    try:
        assert runtime.extension_registry.describe() == [*SHIP, REVIEW]
    finally:
        runtime.close()


def test_the_runtime_has_the_pack_schemas_without_a_registry_folder(tmp_path: Path) -> None:
    runtime = _runtime(tmp_path, tmp_path / "missing")
    try:
        assert runtime.extension_registry.describe() == SHIP
    finally:
        runtime.close()
