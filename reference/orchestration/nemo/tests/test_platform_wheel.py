# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import hashlib
import zipfile
from pathlib import Path

import pytest

from ci.verify_platform_wheel import verify


def _wheel(tmp_path: Path, version: str = "0.5.0") -> Path:
    wheel = tmp_path / f"nemo_platform-{version}-py3-none-any.whl"
    metadata = f"Metadata-Version: 2.5\nName: nemo-platform\nVersion: {version}\n"
    with zipfile.ZipFile(wheel, "w") as archive:
        archive.writestr(f"nemo_platform-{version}.dist-info/METADATA", metadata)
    return wheel


def _lock(tmp_path: Path, wheel: Path, version: str = "0.5.0") -> Path:
    path = tmp_path / "nvidia-platform.lock.toml"
    digest = hashlib.sha256(wheel.read_bytes()).hexdigest()
    path.write_text(
        f'platform_release = "{version}"\nplatform_wheel_sha256 = "{digest}"\n',
        encoding="utf-8",
    )
    return path


def test_verify_accepts_exact_platform_wheel(tmp_path: Path) -> None:
    wheel = _wheel(tmp_path)
    verify(wheel, _lock(tmp_path, wheel))


def test_verify_rejects_changed_platform_wheel(tmp_path: Path) -> None:
    wheel = _wheel(tmp_path)
    lock = _lock(tmp_path, wheel)
    wheel.write_bytes(wheel.read_bytes() + b"changed")
    with pytest.raises(ValueError, match="digest"):
        verify(wheel, lock)
