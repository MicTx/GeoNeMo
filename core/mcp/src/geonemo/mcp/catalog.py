# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Strict loader for the immutable Agent Skills catalog artifact."""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from .families import DEFAULT_FAMILIES, load_families, tool_names

# The toolkit's skills, and the skills the installed tool families come with (#99): the
# maritime pack's vessel tools bring the maritime skills.
TOOLKIT_SKILLS = frozenset(
    {
        "geonemo-change-analysis",
        "geonemo-gkb-publish",
        "geonemo-gkb-research",
        "geonemo-imagery-discovery",
        "geonemo-report-generation",
    }
)
EXPECTED_SKILLS = TOOLKIT_SKILLS | tool_names(load_families(), "SKILLS")
# Accept the legacy catalog during the Services-first coordinated release and
# the complete reviewed companion catalog once its artifact is available. The agent task
# tools bring the agent execution skill to it.
EXECUTION_CATALOG_SKILLS = frozenset(
    {
        "geonemo-api-credentials",
        "geonemo-mcp-credentials",
    }
) | tool_names(load_families(), "EXECUTION_SKILLS")
SUPPORTED_SKILL_CATALOGS = (EXPECTED_SKILLS, EXPECTED_SKILLS | EXECUTION_CATALOG_SKILLS)
# Without some default family (geonemo-mcp installed without a part, decision P121), the
# catalog artifact may still hold that part's skills. They are left out rather than
# refused; with every family installed, the catalog must match exactly.
PARTIAL_FAMILIES = len(load_families()) < len(DEFAULT_FAMILIES)
MAX_RESOURCE_BYTES = 1024 * 1024


@dataclass(frozen=True)
class SkillCatalog:
    root: Path
    skills: tuple[str, ...]
    digest: str

    @classmethod
    def load(cls, root: Path | None = None) -> SkillCatalog:
        bundled = Path(__file__).parent / "_skills"
        default = bundled if bundled.is_dir() else Path("/app/skills")
        selected = root or Path(os.environ.get("GEONEMO_MCP_SKILLS_ROOT", str(default)))
        selected = selected.resolve(strict=True)
        discovered = frozenset(
            path.parent.name for path in selected.glob("*/SKILL.md") if path.is_file()
        )
        if PARTIAL_FAMILIES:
            discovered &= SUPPORTED_SKILL_CATALOGS[-1]
        if discovered not in SUPPORTED_SKILL_CATALOGS:
            required = (
                SUPPORTED_SKILL_CATALOGS[-1]
                if discovered & EXECUTION_CATALOG_SKILLS
                else EXPECTED_SKILLS
            )
            raise RuntimeError(
                "invalid skill catalog artifact; "
                f"missing={sorted(required - discovered)}, "
                f"unexpected={sorted(discovered - SUPPORTED_SKILL_CATALOGS[-1])}"
            )
        catalog = cls(selected, tuple(sorted(discovered)), _tree_digest(selected))
        for skill in catalog.skills:
            catalog.read(skill, "SKILL.md")
        return catalog

    def read(self, skill: str, relative_path: str = "SKILL.md") -> str:
        if skill not in self.skills:
            raise FileNotFoundError("unknown skill")
        relative = PurePosixPath(relative_path)
        if (
            not relative_path
            or relative.is_absolute()
            or ".." in relative.parts
            or "__pycache__" in relative.parts
            or relative.suffix in {".pyc", ".pyo"}
            or "\x00" in relative_path
        ):
            raise FileNotFoundError("invalid resource path")
        target = self.root.joinpath(skill, *relative.parts)
        if target.is_symlink() or not target.is_file():
            raise FileNotFoundError("skill resource does not exist")
        resolved = target.resolve(strict=True)
        skill_root = (self.root / skill).resolve(strict=True)
        if not resolved.is_relative_to(skill_root):
            raise FileNotFoundError("skill resource escaped its package")
        if resolved.stat().st_size > MAX_RESOURCE_BYTES:
            raise ValueError("skill resource exceeds the 1 MiB limit")
        try:
            return resolved.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            raise ValueError("skill resources must be UTF-8 text") from None


def _tree_digest(root: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise RuntimeError("skill catalog artifact must not contain symlinks")
        if "__pycache__" in path.relative_to(root).parts or path.suffix in {".pyc", ".pyo"}:
            continue
        if not path.is_file():
            continue
        relative = path.relative_to(root).as_posix()
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return f"sha256:{digest.hexdigest()}"


__all__ = ["EXPECTED_SKILLS", "SUPPORTED_SKILL_CATALOGS", "MAX_RESOURCE_BYTES", "SkillCatalog"]
