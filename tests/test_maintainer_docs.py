# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Nothing outside the maintainers' unpublished folders links into them.

A public copy leaves out docs/internal/, docs/changes/, docs/design/ and the parts' own
docs/changes/ folders (MAINTAINER_DOCS),
so a Markdown link or a Sphinx {doc} reference into them from any other file would break.
"""

import re
import subprocess
import unittest

from optional_parts import MAINTAINER_DOCS, ROOT

# A target is bare, or wrapped in <...> (which may hold spaces).
LINK = re.compile(r"\[[^\]]*\]\((?:<([^>\n]+)>|([^)\s]+))")
DOC = re.compile(r"\{doc\}`(?:[^`<]*<)?([^`>]+)>?`")
# Vendored third-party notices keep their upstream text.
SKIPPED = ("reference/application/console/third-party/",)


def markdown_files() -> list[str]:
    try:
        listed = subprocess.run(
            ["git", "ls-files", "-z", "--", "*.md"], cwd=ROOT, capture_output=True, check=True
        ).stdout.decode()
        files = [path for path in listed.split("\0") if path]
    except (OSError, subprocess.CalledProcessError):
        files = [str(p.relative_to(ROOT)) for p in ROOT.rglob("*.md") if ".git" not in p.parts]
    return [
        path
        for path in files
        if not path.startswith(SKIPPED)
        and not any(path.startswith(folder + "/") for folder in MAINTAINER_DOCS)
    ]


def inside(target, folders=MAINTAINER_DOCS) -> bool:
    try:
        relative = target.resolve().relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return False
    return any(relative == folder or relative.startswith(folder + "/") for folder in folders)


def links_into_maintainer_docs(path: str) -> list[str]:
    source = ROOT / path
    text = source.read_text(encoding="utf-8", errors="replace")
    found = []
    for wrapped, bare in LINK.findall(text):
        target = wrapped or bare
        if re.match(r"^[a-z][a-z0-9+.-]*:|^#", target):
            continue
        local = target.split("#", 1)[0]
        if local and inside(source.parent / local):
            found.append(target)
    for target in DOC.findall(text):
        target = target.strip()
        base = (
            ROOT / "docs" / target.lstrip("/") if target.startswith("/") else source.parent / target
        )
        if inside(base):
            found.append("{doc}" + target)
    return found


class MaintainerDocsLinkTests(unittest.TestCase):
    def test_no_kept_file_links_into_the_maintainer_folders(self):
        broken = {
            path: links for path in markdown_files() if (links := links_into_maintainer_docs(path))
        }
        self.assertEqual(
            broken, {}, "these links break in a copy without " + ", ".join(MAINTAINER_DOCS)
        )

    def test_the_check_sees_a_relative_link_and_a_doc_reference(self):
        self.assertTrue(inside(ROOT / "docs" / "internal" / "operations.md"))
        self.assertTrue(inside(ROOT / "docs" / "use" / ".." / "changes" / "x.md"))
        self.assertFalse(inside(ROOT / "docs" / "use" / "mcp.md"))
        found = [w or b for w, b in LINK.findall("[a](<../internal/x y.md>) [b](../changes/z.md)")]
        self.assertEqual(found, ["../internal/x y.md", "../changes/z.md"])
        self.assertTrue(inside(ROOT / "skills" / "docs" / "changes" / "x.md"))
        self.assertFalse(inside(ROOT / "packs" / "sentinel" / "docs" / "x.md"))


if __name__ == "__main__":
    unittest.main()
