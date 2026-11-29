# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Show each published diagram in the palette of the site's theme.

``docs/diagrams/published.py`` writes every sheet twice: ``<name>.svg`` and
``<name>-dark.svg``. A page references the light file only. For each image of a published
diagram that has a dark file, this transform marks the image ``only-light`` and adds the dark
file beside it as ``only-dark``; the theme (pydata-sphinx-theme) shows the one that matches
its light or dark mode.
"""

from __future__ import annotations

from pathlib import Path

from docutils import nodes
from sphinx.transforms import SphinxTransform


def dark_uri(uri: str) -> str:
    return uri.removesuffix(".svg") + "-dark.svg"


class DarkDiagrams(SphinxTransform):
    default_priority = 700

    def apply(self, **kwargs) -> None:
        diagrams = (Path(self.env.srcdir) / "diagrams").resolve()
        for image in list(self.document.findall(nodes.image)):
            uri = image.get("uri", "")
            if not uri.endswith(".svg") or uri.endswith("-dark.svg") or "://" in uri:
                continue
            _, path = self.env.relfn2path(uri, self.env.docname)
            light = Path(path).resolve()
            dark = light.with_name(light.stem + "-dark.svg")
            if light.parent != diagrams or not dark.is_file():
                continue
            twin = image.deepcopy()
            twin["uri"] = dark_uri(uri)
            twin["classes"] = [*image.get("classes", []), "only-dark"]
            image["classes"] = [*image.get("classes", []), "only-light"]
            image.parent.insert(image.parent.index(image) + 1, twin)


def setup(app):
    app.add_transform(DarkDiagrams)
    return {"version": "1", "parallel_read_safe": True, "parallel_write_safe": True}
