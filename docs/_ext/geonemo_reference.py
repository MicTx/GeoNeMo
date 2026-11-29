# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Write the generated reference pages when a Sphinx build starts.

The pages are Markdown in docs/_generated/reference/ (git-ignored), built from the
repository's contract files, the committed CLI and settings snapshots
(ci/docs_snapshots.py), the Compose files and the client's ``--help``. The generators are
in ``reference_gen`` and need no Sphinx, so repository tests can use them.
"""

from __future__ import annotations

from pathlib import Path

import reference_gen

OUTPUT = reference_gen.ROOT / "docs" / "_generated" / "reference"


def write_pages(pages: dict[str, str], output: Path = OUTPUT) -> list[Path]:
    """Replace the output folder with ``pages``, leaving unchanged files untouched."""
    wanted = {output / name for name in pages}
    if output.is_dir():
        for path in sorted(output.rglob("*"), reverse=True):
            if path.is_file() and path not in wanted:
                path.unlink()
            elif path.is_dir() and not any(path.iterdir()):
                path.rmdir()
    for name, text in pages.items():
        target = output / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.is_file() or target.read_text(encoding="utf-8") != text:
            target.write_text(text, encoding="utf-8")
    return sorted(wanted)


def build(app) -> None:
    write_pages(reference_gen.generate())


def defaults(app, config) -> None:
    """Document the client without type hints: its model types are not all importable
    by name from one module, so cross-references to them would not resolve."""
    if "autodoc_typehints" not in config._raw_config:
        config.autodoc_typehints = "none"


def setup(app):
    app.setup_extension("sphinx.ext.autodoc")
    app.setup_extension("sphinx.ext.napoleon")
    app.connect("config-inited", defaults)
    app.connect("builder-inited", build)
    return {"version": "1", "parallel_read_safe": True, "parallel_write_safe": True}
