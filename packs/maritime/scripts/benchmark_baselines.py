# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read exact historical benchmark inputs without retaining source Git history."""

from __future__ import annotations

import hashlib
from pathlib import Path

FIXTURES = Path(__file__).resolve().parent / "fixtures/benchmark-baselines"
REVISIONS = {
    "2fe4aa5": "2fe4aa53c00c3d3e8269dc5cba51f3c6e185b98d",
}
CHECKSUMS = {
    (
        "2fe4aa5",
        "tools/vessel_detection/runtime_s2_seam.py",
    ): "1a3582d5cd63b051b7e5320510b58faf2bb55b022a60f612ade9425b00fa123a",
    (
        "2fe4aa5",
        "tools/vessel_detection/runtime_postprocess.py",
    ): "b41889b1a03b17aebe78c210778e63937a66ad495375ff1c54cca5d5614d7178",
    (
        "2fe4aa5",
        "tools/vessel_detection/runtime_preprocessing.py",
    ): "b0bf3dac7934a666952921ae72bc030ccf5a5daf7de67236dc00ec1f46d5757c",
}


def read_baseline(relative: str, revision: str, *, source_root: Path | None = None) -> str:
    """Read a checked fixture or a source file from an explicit extracted archive."""
    path = Path(relative)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError("benchmark baseline path must be relative to the Services package")
    if source_root is not None:
        target = source_root / "src/geonemo_services" / path
        return target.read_text(encoding="utf-8")
    short = next((key for key, full in REVISIONS.items() if revision in {key, full}), None)
    expected = CHECKSUMS.get((short, relative))
    if expected is None:
        raise ValueError("baseline is not bundled; supply --baseline-dir with a source archive")
    data = (FIXTURES / short / (relative + ".txt")).read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError("bundled benchmark baseline checksum differs from the original source")
    return data.decode("utf-8")
