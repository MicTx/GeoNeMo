# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Collect the pages other folders publish on the documentation site.

Two kinds of pages are not under docs/:

* An optional part's own docs/ folder. Parts are found by folder (packs/<name>,
  reference/application/<name>, reference/orchestration/<name>), and a part publishes its
  pages only when <part>/docs/index.md exists. They are copied to docs/_parts/<name>/.
* The skills. Each skill's published Markdown and its web images are copied to
  docs/_parts/skills/<skill>/, and a catalog page and one index page per skill are
  generated. The skills are the toolkit's own (skills/skills/) and those of every part in
  the production parts list that names a skills folder.

The collection runs when a Sphinx build starts and only copies; the source folders are not
changed. docs/_parts/ is git-ignored. Everything here except ``setup`` is plain Python
with no Sphinx import, so repository tests can use it without Sphinx installed.
"""

from __future__ import annotations

import importlib.util
import re
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import yaml

ROOT = Path(__file__).resolve().parents[2]
SITE = ROOT / "docs"
SKILLS_ROOT = ROOT / "skills/skills"
PARTS_LIST = ROOT / "deploy/production/parts.yaml"
# Where optional parts live (tests/optional_parts.py): packs/<name> and reference/<area>/<name>.
PART_AREAS = ("packs", "reference/application", "reference/orchestration")
# Folders of a part's docs/ that are not published.
UNPUBLISHED_PART_DIRECTORIES = {"changes", "internal"}
# A skill publishes its top-level Markdown and these folders (never scripts, tests, evals).
PUBLISHED_DIRECTORIES = {"docs", "references"}
WEB_ASSET_SUFFIXES = {".gif", ".jpeg", ".jpg", ".png", ".svg", ".webp"}
MAX_ASSET_BYTES = 10 * 1024 * 1024


@dataclass(frozen=True)
class SkillDocument:
    source: Path
    destination: Path
    title: str


@dataclass(frozen=True)
class Part:
    name: str
    folder: Path

    @property
    def index(self) -> Path:
        return self.folder / "docs/index.md"

    @property
    def published(self) -> bool:
        return self.index.is_file()


def _safe_files(root: Path, files: Iterable[Path]) -> list[Path]:
    """The files, sorted, after rejecting any that is or sits under a symlink or escapes root."""
    resolved_root = root.resolve(strict=True)
    safe: list[Path] = []
    for path in files:
        relative = path.relative_to(root)
        cursor = root
        contains_symlink = False
        for part in relative.parts:
            cursor /= part
            contains_symlink = contains_symlink or cursor.is_symlink()
        if contains_symlink:
            raise ValueError(f"documentation symlinks are not allowed: {path}")
        resolved = path.resolve(strict=True)
        if not resolved.is_relative_to(resolved_root):
            raise ValueError(f"documentation path escapes its skill: {path}")
        safe.append(path)
    return sorted(safe)


def _frontmatter(path: Path) -> dict:
    text = path.read_text(encoding="utf-8")
    if not text.startswith("---\n"):
        return {}
    return yaml.safe_load(text.split("---", 2)[1]) or {}


ACRONYMS = {"api", "eo", "gkb", "id", "mcp", "s1", "s2", "sar", "url"}


def title_words(text: str) -> str:
    """A file or skill name as a title: words capitalized, known acronyms upper-case.

    A number that follows a word joins it with a hyphen, so ``sentinel-1`` stays
    ``Sentinel-1``.
    """
    words: list[str] = []
    for word in re.split(r"[-_\s]+", text.strip()):
        if not word:
            continue
        if word.isdigit() and words:
            words[-1] = f"{words[-1]}-{word}"
        elif word.lower() in ACRONYMS:
            words.append(word.upper())
        else:
            words.append(word.capitalize())
    return " ".join(words)


def skill_display_name(skill: str) -> str:
    """The display name of a skill: its folder name without the ``geonemo-`` prefix."""
    return title_words(skill.removeprefix("geonemo-"))


def _first_heading(path: Path) -> str | None:
    """The text of the first level 1 heading outside code fences, if there is one."""
    fenced = False
    for line in path.read_text(encoding="utf-8").split("\n"):
        if _FENCE.match(line):
            fenced = not fenced
        elif not fenced and line.startswith("# ") and line[2:].strip():
            return line[2:].strip()
    return None


def _title(source: Path, relative: Path, skill: str) -> str:
    """The title a page gets in navigation.

    The skill's main page is named by the skill's display name and the card is "Skill
    card". Other pages use their frontmatter ``title``, else their first heading, else
    their file name.
    """
    if relative == Path("SKILL.md"):
        return skill_display_name(skill)
    if relative == Path("skill-card.md"):
        return "Skill card"
    title = _frontmatter(source).get("title")
    if isinstance(title, str) and title.strip():
        return " ".join(title.split())
    return _first_heading(source) or title_words(relative.stem)


def discover_skill_documents(skills_root: Path = SKILLS_ROOT) -> dict[str, list[SkillDocument]]:
    """Each skill's publishable Markdown: SKILL.md, other top-level files, docs/, references/."""
    discovered: dict[str, list[SkillDocument]] = {}
    destinations: set[str] = set()
    for skill in sorted(skills_root.glob("geonemo-*")):
        if not skill.is_dir() or skill.is_symlink() or not (skill / "SKILL.md").is_file():
            raise ValueError(f"invalid skill documentation root: {skill}")
        candidates = []
        for source in skill.rglob("*.md"):
            relative = source.relative_to(skill)
            if len(relative.parts) == 1 or relative.parts[0] in PUBLISHED_DIRECTORIES:
                candidates.append(source)
        documents = []
        for source in _safe_files(skill, candidates):
            relative = source.relative_to(skill)
            destination = Path("skills") / skill.name / relative
            destination_key = destination.as_posix().casefold()
            if destination_key in destinations:
                raise ValueError(f"duplicate documentation destination: {destination}")
            destinations.add(destination_key)
            documents.append(SkillDocument(source, destination, _title(source, relative, skill.name)))
        discovered[skill.name] = documents
    return discovered


def discover_skill_assets(skills_root: Path = SKILLS_ROOT) -> list[tuple[Path, Path]]:
    """(source, destination) for each web image under a skill's assets/ folder."""
    assets: list[tuple[Path, Path]] = []
    for skill in sorted(skills_root.glob("geonemo-*")):
        asset_root = skill / "assets"
        if not asset_root.exists():
            continue
        if asset_root.is_symlink():
            raise ValueError(f"documentation asset directory cannot be a symlink: {asset_root}")
        for source in _safe_files(skill, (p for p in asset_root.rglob("*") if p.is_file())):
            if source.suffix.lower() not in WEB_ASSET_SUFFIXES:
                raise ValueError(f"unsupported documentation asset format: {source}")
            if source.stat().st_size > MAX_ASSET_BYTES:
                raise ValueError(f"documentation asset exceeds 10 MiB: {source}")
            assets.append((source, Path("skills") / skill.name / source.relative_to(skill)))
    return assets


def _parts_list_module(root: Path):
    """deploy/parts_list.py, which reads a parts list without PyYAML, loaded by path."""
    spec = importlib.util.spec_from_file_location("geonemo_parts_list", root / "deploy/parts_list.py")
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    return module


def skill_roots(parts_file: Path | None = None, root: Path = ROOT) -> list[Path]:
    """The toolkit's skills, then each listed part's skills folder that exists.

    The same folders as the catalog image (skills/catalog/assemble.sh, design L19).
    """
    parts_file = parts_file or root / "deploy/production/parts.yaml"
    roots = [root / "skills/skills"]
    listed = _parts_list_module(root).parse(parts_file.read_text(encoding="utf-8"))["parts"]
    for part in listed:
        if not part.get("skills"):
            continue
        folder = root / part["skills"]
        if folder.is_dir():
            roots.append(folder)
    return roots


def discover_all_skill_documents(
    roots: Iterable[Path] | None = None,
) -> dict[str, list[SkillDocument]]:
    """Skill documents from every skills folder, in skill-name order."""
    discovered: dict[str, list[SkillDocument]] = {}
    for folder in skill_roots() if roots is None else roots:
        documents = discover_skill_documents(folder)
        repeated = sorted(set(documents) & set(discovered))
        if repeated:
            raise ValueError(f"skills appear in more than one skills folder: {repeated}")
        discovered.update(documents)
    return dict(sorted(discovered.items()))


def discover_parts(root: Path = ROOT) -> list[Part]:
    """The folders under the part areas, in area then name order (not all are parts).

    A folder such as reference/application/compose holds only Compose files and has no
    docs/index.md, so it publishes nothing. Two folders that publish under one name are an
    error, because they would share docs/_parts/<name>/.
    """
    parts = []
    for area in PART_AREAS:
        base = root / area
        if base.is_dir():
            parts += [
                Part(folder.name, folder)
                for folder in sorted(base.iterdir())
                if folder.is_dir() and not folder.is_symlink()
            ]
    published = [part.name for part in parts if part.published]
    repeated = sorted({name for name in published if published.count(name) > 1})
    if repeated:
        raise ValueError(f"two optional parts publish pages as {repeated}")
    return parts


def discover_part_pages(part: Part) -> list[tuple[Path, Path]]:
    """(source, destination under the part's folder) for a published part's pages and images."""
    docs = part.folder / "docs"
    files = []
    for source in docs.rglob("*"):
        if not source.is_file():
            continue
        relative = source.relative_to(docs)
        if relative.parts[0] in UNPUBLISHED_PART_DIRECTORIES:
            continue
        if source.suffix.lower() == ".md" or source.suffix.lower() in WEB_ASSET_SUFFIXES:
            if source.stat().st_size > MAX_ASSET_BYTES:
                raise ValueError(f"documentation file exceeds 10 MiB: {source}")
            files.append(source)
    seen: set[str] = set()
    pages = []
    for source in _safe_files(docs, files):
        relative = source.relative_to(docs)
        if relative.as_posix().casefold() in seen:
            raise ValueError(f"duplicate documentation destination: {part.name}/{relative}")
        seen.add(relative.as_posix().casefold())
        pages.append((source, Path(part.name) / relative))
    return pages


_HEADING = re.compile(r"^(#{1,6})\s+\S")
_FENCE = re.compile(r"^\s*(```|~~~)")


def with_title(text: str, title: str) -> str:
    """The Markdown with ``# title`` added when its first heading is not a level 1 heading.

    Skill pages are written for a file browser and some have no heading, or begin at level
    2, which Sphinx does not accept as a page title. The page's own text is otherwise kept.
    """
    lines = text.split("\n")
    start = 0
    if lines and lines[0] == "---":
        for index in range(1, len(lines)):
            if lines[index] == "---":
                start = index + 1
                break
    fenced = False
    for line in lines[start:]:
        if _FENCE.match(line):
            fenced = not fenced
        match = None if fenced else _HEADING.match(line)
        if match:
            if len(match.group(1)) == 1:
                return text
            break
    return "\n".join([*lines[:start], f"# {title}", "", *lines[start:]])


def _toctree_entry(title: str, target: str) -> str:
    return f"{' '.join(title.split()).replace('<', '(').replace('>', ')')} <{target}>"


def _yaml_text(value: object) -> str:
    return " ".join(str(value or "").split())


def skills_pages(skills: dict[str, list[SkillDocument]]) -> dict[Path, str]:
    """The generated catalog page and each skill's index page, by path under skills/."""
    catalog = [
        "---",
        "title: Skills",
        "---",
        "",
        "# Skills",
        "",
        "Skills are portable, instruction-first procedures for agents. This catalog is",
        "generated from the skill packages in the repository: the toolkit's own and those of",
        "the optional parts a deployment lists.",
        "",
    ]
    index_names = []
    pages: dict[Path, str] = {}
    for name, documents in skills.items():
        skill_file = Path("skills", name, "SKILL.md")
        main = next(document for document in documents if document.destination == skill_file)
        if any(document.destination == Path("skills", name, "index.md") for document in documents):
            raise ValueError(f"{name} has its own index.md, which the generated page would hide")
        description = _yaml_text(_frontmatter(main.source).get("description"))
        catalog += [f"## [{name}]({name}/index.md)", "", description, ""]
        index_names.append(f"{name}/index")
        ordered = sorted(
            documents,
            key=lambda d: (
                d.destination != skill_file,
                d.destination != Path("skills", name, "skill-card.md"),
                d.destination.as_posix(),
            ),
        )
        entries = [
            _toctree_entry(
                d.title, d.destination.relative_to(Path("skills", name)).with_suffix("").as_posix()
            )
            for d in ordered
        ]
        pages[Path(name) / "index.md"] = "\n".join(
            [
                f"# {name}",
                "",
                description,
                "",
                "```{toctree}",
                ":maxdepth: 1",
                "",
                *entries,
                "```",
                "",
            ]
        )
    catalog += ["```{toctree}", ":hidden:", ":maxdepth: 1", "", *index_names, "```", ""]
    pages[Path("index.md")] = "\n".join(catalog)
    return pages


def parts_page(parts: list[Part]) -> str:
    """The generated page that lists the optional parts that publish pages."""
    published = [part for part in parts if part.published]
    lines = [
        "---",
        "title: Optional parts",
        "---",
        "",
        "# Optional parts",
        "",
        "Each optional part keeps its own `docs/` folder. A part publishes its pages here when",
        "its `docs/index.md` exists.",
        "",
    ]
    if not published:
        lines += ["No optional part publishes pages yet.", ""]
    else:
        lines += ["```{toctree}", ":maxdepth: 1", "", *(f"{part.name}/index" for part in published)]
        lines += ["```", ""]
    return "\n".join(lines)


def _write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.is_file() or path.read_bytes() != data:
        path.write_bytes(data)


def collect(out: Path, root: Path = ROOT, roots: Iterable[Path] | None = None) -> list[Path]:
    """Rebuild ``out`` (docs/_parts) from the parts and skills; the files it holds."""
    expected: dict[Path, bytes] = {}
    parts = discover_parts(root)
    for part in parts:
        if part.name == "skills":
            raise ValueError("an optional part cannot be named skills")
        if part.published:
            for source, destination in discover_part_pages(part):
                expected[destination] = source.read_bytes()
    expected[Path("index.md")] = parts_page(parts).encode()
    folders = skill_roots(root=root) if roots is None else list(roots)
    skills = discover_all_skill_documents(folders)
    for document in (d for documents in skills.values() for d in documents):
        text = document.source.read_text(encoding="utf-8")
        expected[document.destination] = with_title(text, document.title).encode()
    for folder in folders:
        for source, destination in discover_skill_assets(folder):
            expected[destination] = source.read_bytes()
    for relative, text in skills_pages(skills).items():
        expected[Path("skills") / relative] = text.encode()
    out.mkdir(parents=True, exist_ok=True)
    for stale in out.rglob("*"):
        if (stale.is_file() or stale.is_symlink()) and stale.relative_to(out) not in expected:
            stale.unlink()
    for folder in sorted((p for p in out.rglob("*") if p.is_dir()), reverse=True):
        if not any(folder.iterdir()):
            folder.rmdir()
    for relative, data in expected.items():
        _write(out / relative, data)
    return sorted(expected)


def _on_builder_inited(app) -> None:
    from sphinx.errors import ExtensionError

    try:
        collect(Path(app.srcdir) / "_parts", Path(app.srcdir).parent)
    except (OSError, ValueError) as error:
        raise ExtensionError(f"geonemo_parts: {error}") from error


def setup(app):
    # The skills mark JSON Schema examples as jsonschema; Pygments has no such lexer.
    from pygments.lexers.data import JsonLexer
    from sphinx.highlighting import lexers

    lexers.setdefault("jsonschema", JsonLexer())
    app.connect("builder-inited", _on_builder_inited)
    return {"version": "1", "parallel_read_safe": True, "parallel_write_safe": True}


if __name__ == "__main__":
    # Collect without Sphinx, for a look at what the site would hold.
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else SITE / "_parts"
    for item in collect(target):
        print(item.as_posix())
