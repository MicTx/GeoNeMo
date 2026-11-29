# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Sphinx configuration for the GeoNeMo Toolkit documentation site.

    uv sync --project docs --frozen
    uv run --project docs sphinx-build -W --keep-going -n -b html docs docs/_build/html

Which files are published is decided by the ``include_patterns`` allowlist below, so a new
folder under docs/ stays out of the site until it is listed. See contribute/writing-docs.md.
"""

import sys
import tomllib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "_ext"))

project = "GeoNeMo Toolkit"
author = "NVIDIA"
copyright = "2026, NVIDIA CORPORATION & AFFILIATES"
# The server version, from the root pyproject.toml; the site describes that release.
release = tomllib.loads((Path(__file__).parents[1] / "pyproject.toml").read_text())["project"][
    "version"
]
version = release
language = "en"

extensions = [
    "myst_parser",
    "sphinx_design",
    "sphinx_copybutton",
    # Collects optional-part pages and the skills into docs/_parts/ (docs/_ext/geonemo_parts.py).
    "geonemo_parts",
    # Shows each published diagram's -dark.svg in the dark theme (docs/_ext/geonemo_diagrams.py).
    "geonemo_diagrams",
    # --- Reference generators: the reference pages' extensions are added below this line. ---
    "sphinx.ext.autodoc",
    # Writes docs/_generated/reference/ (docs/_ext/geonemo_reference.py).
    "geonemo_reference",
    # --- End of the reference extensions. ---
]

source_suffix = {".md": "markdown"}
root_doc = "index"

# An allowlist: nothing else under docs/ is published. changes/, design/, internal/, the
# licensing pages and pages not yet replaced by the rewrite stay out.
include_patterns = [
    "index.md",
    "get-started/**",
    "architecture/**",
    "use/**",
    "deploy/**",
    "extend/**",
    "contribute/**",
    "reference/**",
    "roadmap.md",
    "glossary.md",
    "resources/**",
    "_parts/**",
    "_generated/**",
    "diagrams/*.svg",
]
# Legacy pages inside an allowlisted folder, until the phase that replaces them deletes them.
exclude_patterns = ["_build"]

myst_enable_extensions = ["colon_fence", "deflist"]
myst_heading_anchors = 3

nitpicky = True

# Copy buttons leave out shell prompts and Python REPL prompts.
copybutton_prompt_text = r"\$ |>>> |\.\.\. "
copybutton_prompt_is_regexp = True

html_theme = "nvidia_sphinx_theme"
html_title = f"GeoNeMo Toolkit {release}"
html_theme_options = {
    "show_prev_next": True,
    "navigation_depth": 3,
}
html_show_sourcelink = False
# The diagram figures' corners and outline (docs/_static/geonemo.css).
html_static_path = ["_static"]
html_css_files = ["geonemo.css"]
