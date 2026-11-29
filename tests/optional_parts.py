# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Skip a repository test whose subject is an optional part that is not here.

Support folders may name an optional part, but skip it safely when it is missing (design
section 2.7): deleting packs/ and reference/ leaves a toolkit whose tests still pass.
"""

import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# Part folders that several tests need.
NEMO_RUNTIME = "reference/orchestration/nemo"
MARITIME_AGENTS = "reference/orchestration/maritime"
AGENT_TEMPLATES = "reference/orchestration/templates"
# The maintainers' unpublished folders, including each part's own change history. A public
# copy leaves them out, so nothing outside them may link into them, and a check about their
# contents skips when they are absent.
MAINTAINER_DOCS = (
    "docs/internal",
    "docs/changes",
    "docs/design",
    "reference/orchestration/nemo/docs/changes",
    "skills/docs/changes",
)


def missing(*parts: str) -> list[str]:
    """The part folders, relative to the repository root, that are not here."""
    return [part for part in parts if not (ROOT / part).is_dir()]


def needs(*parts: str):
    """Skip the decorated test or class when one of the part folders is not here."""
    absent = missing(*parts)
    return unittest.skipIf(bool(absent), "optional part not here: " + ", ".join(absent))


def part_folder(path: str) -> str | None:
    """The folder of the optional part that holds a path; None outside packs/ and reference/.

    A pack is packs/<name>; a reference part is reference/<area>/<name>. A file directly in
    an area belongs to the area's folder.
    """
    parts = path.rstrip("/").split("/")
    depth = {"packs": 2, "reference": 3}.get(parts[0])
    if depth is None:
        return None
    return "/".join(parts[: depth if len(parts) > depth else depth - 1])
