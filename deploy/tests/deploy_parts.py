# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Skip a deployment test whose subject is an optional part that is not here.

Support folders may name an optional part, but skip it safely when it is missing (design
section 2.7): deleting packs/ and reference/ leaves a toolkit whose tests still pass.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]


def missing(*parts: str) -> list[str]:
    """The part folders, relative to the repository root, that are not here."""
    return [part for part in parts if not (ROOT / part).is_dir()]


def needs(*parts: str) -> pytest.MarkDecorator:
    """Mark a test to skip when one of the part folders is not here."""
    absent = missing(*parts)
    return pytest.mark.skipif(bool(absent), reason="optional part not here: " + ", ".join(absent))


def require(*parts: str) -> None:
    """Skip the running test when one of the part folders is not here."""
    absent = missing(*parts)
    if absent:
        pytest.skip("optional part not here: " + ", ".join(absent))


def present(by_part: Mapping[str, Iterable[str]]) -> set[str]:
    """The names listed under each part folder that is here, such as a part's services."""
    return {name for part, names in by_part.items() if not missing(part) for name in names}


def listed(environment: str) -> tuple[str, ...]:
    """The folders of the parts deploy/<environment>/parts.yaml lists.

    A pack's module is under packs/<name>; a reference part's under reference/<area>/<name>,
    where the folder may spell an underscore as a hyphen.
    """
    parts = yaml.safe_load((ROOT / "deploy" / environment / "parts.yaml").read_text())["parts"]
    folders = []
    for part in parts:
        names = part["module"].split(".")
        depth = {"packs": 3, "reference": 4}[names[1]]
        folders.append("/".join(name.replace("_", "-") for name in names[1:depth]))
    return tuple(folders)
