#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generate the diagrams of the documentation site.

The sheets are page-width SVGs of the code as built: no counts of files or lines, no
library versions and nothing that is planned. Structure sheets are drawn from the same
declarations as the engineering diagrams (``build.py``). Flow sheets are written by hand in
``flows.py``, and this script checks every route, MCP tool, container, part and code symbol
they name against ``contracts/openapi/v1.json``, ``contracts/mcp/tools-v1.json``, the Compose
stacks, ``deploy/production/parts.yaml`` and the source (with ``ast``). A wrong name fails
``--check``.

    python3 docs/diagrams/published.py           # write the SVGs into docs/diagrams/
    python3 docs/diagrams/published.py --check   # fail on a wrong name or a stale SVG

When the inputs are missing, as in a toolkit-only checkout, ``--check`` says so and skips.
Standard library only (Python 3.11 or later).
"""

from __future__ import annotations

import argparse
import ast
import importlib.util
import json
import re
import sys
from contextlib import contextmanager
from html import escape
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))

REQUIRED = [
    "contracts/openapi/v1.json",
    "contracts/mcp/tools-v1.json",
    "reference/orchestration/nemo/nvidia-platform.lock.toml",
    "deploy/production/parts.yaml",
    "deploy/development/parts.yaml",
    "deploy/development/development.env",
    "deploy/compose_files.py",
    "deploy/parts_list.py",
    "ci/import_rules.py",
    "ci/boundaries/tiers.toml",
]

W = 960
M = 16

# The palette is the one of the documentation site (nvidia-sphinx-theme): NVIDIA green, a
# dark green, near-black and greys, plus purple for the reference parts, which a deployment
# customizes or replaces. Every text colour is checked against the fill it sits on (WCAG AA,
# 4.5:1); see the legend in README.md for what each tier's colour means. Each sheet is also
# written in the dark palette (DARK_SHAPE, DARK_TEXT) as <name>-dark.svg.
GREEN = "#76b900"  # toolkit stroke and header bars; carries ON_ACCENT text only
ON_ACCENT = "#000000"  # text on green; the only pure black, so it keeps its colour when dark
GREEN_2 = "#004831"  # packs, and the ink on the toolkit tint
BLACK = "#1a1a1a"  # contracts, and the main text
INK = BLACK
MUTED = "#666666"  # secondary text; 5.7:1 on white, at least 4.9:1 on every tint
ARROW = "#4d4d4d"  # call arrows
LINE = "#cccccc"  # lifelines and dividers
FRAME = "#d9d9d9"  # the one-pixel frame around every sheet
ROUTE_INK = GREEN_2  # REST routes in the flow sheets
TOOL_INK = BLACK  # MCP tools
SKILL_INK = "#3d6b00"  # skill resources; 6.4:1 on white
NOTE_FILL, NOTE_LINE = "#f7f7f7", "#b3b3b3"
BADGE = GREEN  # the step numbers of the flow sheets
REF, REF_FILL, REF_INK = "#952fc6", "#f7effc", "#5d1682"  # reference parts: customize them
REF_TAG = "#7d2aa8"  # the CUSTOMIZE tag, white text (7.6:1)

# Tier -> stroke, fill, ink. The fill is for the band; cards on it are white.
STYLES = {
    "toolkit": dict(stroke=GREEN, fill="#f1f8e4", ink=GREEN_2, dash=None),
    "pack": dict(stroke=GREEN_2, fill="#e8f0ed", ink=GREEN_2, dash="10 6"),
    "refapp": dict(stroke=REF, fill=REF_FILL, ink=REF_INK, dash="10 6"),
    "reforch": dict(stroke=REF, fill=REF_FILL, ink=REF_INK, dash="10 6"),
    "contracts": dict(stroke=BLACK, fill="#ffffff", ink=BLACK, dash=None),
    "deploy": dict(stroke="#999999", fill="#eeeeee", ink="#333333", dash=None),
}
SANS = '"NVIDIA", "Helvetica Neue", Arial, sans-serif'
MONO = '"RobotoMono", "SFMono-Regular", Menlo, Consolas, "Liberation Mono", monospace'


class Missing(Exception):
    """An input of the diagrams is not in this checkout."""


BACKGROUND = re.compile(
    r'<rect x="0" y="0" width="([\d.]+)" height="([\d.]+)"(?: rx="0")? fill="#ffffff"'
    r'(?: stroke="none" stroke-width="0")?/>'
)


def framed(svg: str, recolor: dict[str, str] | None = None) -> str:
    """The sheet with its white background drawn as a rounded card with a light frame.

    The figures are ``<img>`` elements and cannot read the site's theme, so the background
    stays explicit; ``dark()`` makes the variant the site shows in its dark theme.
    """

    def card(m: re.Match) -> str:
        w, h = float(m.group(1)), float(m.group(2))
        return (
            f'<rect x="0.5" y="0.5" width="{w - 1:g}" height="{h - 1:g}" rx="8" fill="#ffffff" '
            f'stroke="{FRAME}" stroke-width="1"/>'
        )

    out, n = BACKGROUND.subn(card, svg, count=1)
    if n != 1:
        raise SystemExit("a sheet has no background rectangle to frame")
    if recolor:
        keys = sorted(recolor, key=len, reverse=True)
        out = re.sub("|".join(map(re.escape, keys)), lambda m: recolor[m.group(0)], out)
    return out


# What concept.py draws in the design sheets' colours, in this palette. The built, partial and
# missing shading of the capabilities stays (a green fill, hatching and a dashed outline).
CONCEPT_RECOLOR = {
    "Reference (replaceable)": "Reference (customize)",
    ">REPLACEABLE<": ">CUSTOMIZE<",
    'Inter, "Segoe UI", "Helvetica Neue", Arial, sans-serif': SANS,
    '"SFMono-Regular", Menlo, Consolas, "Liberation Mono", monospace': MONO,
    "fill: #fff; letter-spacing: 0.4px": f"fill: {ON_ACCENT}; letter-spacing: 0.4px",
    'fill="#222"': f'fill="{ARROW}"',
    "stroke: #222;": f"stroke: {ARROW};",
    "#e8f1fc": STYLES["toolkit"]["fill"],
    "#f7fbff": "#ffffff",
    "#3b82c4": GREEN,
    "#1d4f86": GREEN_2,
    "#e2f4f0": STYLES["pack"]["fill"],
    "#d3efe8": "#ffffff",
    "#0f7d6c": GREEN_2,
    "#0b5247": GREEN_2,
    "#2d5b52": GREEN_2,
    "#eaf6e4": STYLES["reforch"]["fill"],
    "#4c9a2a": STYLES["reforch"]["stroke"],
    "#2f6b1a": STYLES["reforch"]["ink"],
    "#2f5130": STYLES["reforch"]["ink"],
    "#fff1d6": "#ffffff",
    "#e3a21a": BLACK,
    "#f4f6f9": "#f7f7f7",
    "#4a5f7a": "#808080",
    "#33475b": "#333333",
    "#44505c": ARROW,
    "#f6f7f2": "#f7f7f7",
    "#5f6b4e": "#808080",
    "#3f4a30": "#333333",
    "#c3dbf5": "#cfe6a6",
    "#1d3d63": "#333333",
    "#9a3412": "#333333",
    "#55606b": MUTED,
    "#9aa3ad": "#b3b3b3",
    "#2b2b2b": "#333333",
}


def apply_theme(B) -> None:
    """Give build.py's drawing code this palette, in this process only.

    The engineering diagrams of ``docs/design/`` keep the design sheets' colours: this
    changes the loaded module, not ``build.py``.
    """
    for tier, style in STYLES.items():
        B.TIERS[tier].update(style)
    B.TEXT = ARROW  # the arrow heads
    B.SANS, B.MONO = SANS, MONO
    base = B.Svg

    class Svg(base):
        def document(self, w, h, title, desc) -> str:
            return framed(
                super().document(w, h, title, desc), {"#6a3d9e": TOOL_INK, "#b4361a": ARROW}
            )

    B.Svg = Svg


# The dark variant: every colour of a light sheet, by whether it paints text or a shape. A
# colour that is not listed fails the build, so a new colour needs its dark one here.
DARK_SHAPE = {
    "#ffffff": "#1a1a1a",  # the card and the boxes on it: the site's dark surface
    "#fff": "#1a1a1a",
    "#d9d9d9": "#3a3a3a",  # the frame
    GREEN: GREEN,
    "#f1f8e4": "#1f2b12",  # toolkit band
    "#cfe6a6": "#29400f",  # built capabilities (roadmap)
    GREEN_2: "#3aa680",  # packs
    "#e8f0ed": "#14261f",
    REF: "#b26be0",
    REF_FILL: "#2a1d33",
    REF_TAG: REF_TAG,
    BLACK: "#d9d9d9",  # contracts, arrow heads
    "#333333": "#a6a6a6",
    ARROW: "#b3b3b3",
    MUTED: "#8c8c8c",
    "#808080": "#8c8c8c",
    "#999999": "#737373",
    NOTE_LINE: "#5c5c5c",
    LINE: "#404040",
    "#eeeeee": "#262626",
    NOTE_FILL: "#242424",
}
DARK_TEXT = {
    ON_ACCENT: ON_ACCENT,
    "#ffffff": "#ffffff",  # on REF_TAG
    BLACK: "#e6e6e6",
    "#333333": "#cccccc",
    "#333": "#cccccc",
    ARROW: "#b3b3b3",
    MUTED: "#a6a6a6",
    GREEN_2: "#8fd14f",
    SKILL_INK: "#b5e07a",
    REF_INK: "#d6a8f0",
}
COLOUR = r"#[0-9a-fA-F]{6}\b|#[0-9a-fA-F]{3}\b"
TAG = re.compile(r"<(\w+)\b[^>]*>")
PAINT = re.compile(rf'\b(fill|stroke)(=")({COLOUR})(")|\b(fill|stroke)(\s*:\s*)({COLOUR})')
STYLE = re.compile(r"<style>.*?</style>", re.S)


def dark(svg: str, name: str) -> str:
    """The sheet in the dark palette.

    Text (``<text>``, ``<tspan>`` and the ``fill`` of ``<style>`` rules, which only style text)
    takes DARK_TEXT; every other paint takes DARK_SHAPE.
    """

    def swap(table: dict[str, str], where: str):
        def one(m: re.Match) -> str:
            prop, sep, colour, end = m.group(1, 2, 3, 4) if m.group(1) else (*m.group(5, 6, 7), "")
            key = colour.lower()
            if key not in table:
                raise SystemExit(f"{name}: no dark colour for {key} ({prop} of {where})")
            return f"{prop}{sep}{table[key]}{end}"

        return one

    def tag(m: re.Match) -> str:
        kind = m.group(1)
        table = DARK_TEXT if kind in ("text", "tspan") else DARK_SHAPE
        return PAINT.sub(swap(table, f"<{kind}>"), m.group(0))

    def style(m: re.Match) -> str:
        def rule(r: re.Match) -> str:
            prop = r.group(1) or r.group(5)
            table = DARK_TEXT if prop == "fill" else DARK_SHAPE
            return swap(table, "<style>")(r)

        return PAINT.sub(rule, m.group(0))

    parts, last = [], 0
    for m in STYLE.finditer(svg):
        parts += [TAG.sub(tag, svg[last : m.start()]), style(m)]
        last = m.end()
    parts.append(TAG.sub(tag, svg[last:]))
    return "".join(parts)


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


# ------------------------------------------------------------------------- inputs


class Inputs:
    """What the diagrams are checked against."""

    def __init__(self) -> None:
        absent = [p for p in REQUIRED if not (ROOT / p).exists()]
        if absent:
            raise Missing("missing " + ", ".join(absent))
        try:
            self.B = load_module("geonemo_diagram_build", HERE / "build.py")
            apply_theme(self.B)
            self.compose_files = load_module(
                "geonemo_compose_files", ROOT / "deploy/compose_files.py"
            )
            self.prod = self.B.compose_services()
            self.dev_files = self.compose_files.stack(
                "development", ["deploy/development/compose.yml"], require=True
            )
        except (SystemExit, Exception) as exc:  # noqa: BLE001 - any missing part
            raise Missing(f"cannot load the stacks: {exc}") from exc
        self.spec = json.loads((ROOT / "contracts/openapi/v1.json").read_text())
        catalog = json.loads((ROOT / "contracts/mcp/tools-v1.json").read_text())
        self.tools = {t if isinstance(t, str) else t["name"] for t in catalog["tools"]}
        self.resources = {
            r if isinstance(r, str) else r.get("uri", "") for r in catalog.get("resources", [])
        }
        self.parts_mod = load_module("geonemo_parts_list", ROOT / "deploy/parts_list.py")
        listed = self.parts_mod.parse((ROOT / "deploy/production/parts.yaml").read_text())
        self.parts = {p["name"] for p in listed["parts"]}
        self.dev_env = read_env(ROOT / DEV_ENV)
        self.dev = parse_compose([ROOT / f for f in self.dev_files], self.dev_env)
        self.compose_text = "\n".join((ROOT / f).read_text() for f in self.dev_files)
        self.compose_text += "\n" + "\n".join(
            (ROOT / f).read_text() for f in self.B.compose_files()
        )
        self._trees: dict[str, ast.Module] = {}

    def tree(self, path: str) -> ast.Module | None:
        if path not in self._trees:
            file = ROOT / path
            try:
                self._trees[path] = ast.parse(file.read_text(encoding="utf-8"))
            except (OSError, SyntaxError):
                return None
        return self._trees[path]


DEV_ENV = "deploy/development/development.env"


def read_env(path: Path) -> dict[str, str]:
    """The NAME=value lines of an env file."""
    env: dict[str, str] = {}
    for line in path.read_text().splitlines():
        m = re.match(r"^([A-Z][A-Z0-9_]*)=(.*)$", line.strip())
        if m:
            env[m.group(1)] = m.group(2)
    return env


def parse_compose(files: list[Path], env: dict[str, str] | None = None) -> dict[str, dict]:
    """Service names, profiles and published ports of Compose files, without PyYAML.

    ``${NAME:-default}`` in a port takes the value of NAME in ``env`` when it is set there,
    as ``docker compose --env-file`` does.
    """
    env = env or {}
    services: dict[str, dict] = {}
    for file in files:
        in_services, current, key = False, None, None
        for line in file.read_text().splitlines():
            if re.match(r"^services:\s*$", line):
                in_services = True
                continue
            if in_services and re.match(r"^\S", line) and not line.startswith("#"):
                in_services = False
            if not in_services:
                continue
            m = re.match(r"^  ([A-Za-z0-9_.-]+):\s*(!\w+)?\s*$", line)
            if m:
                current = services.setdefault(m.group(1), {"ports": [], "profiles": ""})
                key = None
                continue
            if current is None:
                continue
            m = re.match(r"^    (\w+):\s*(.*)$", line)
            if m:
                key = m.group(1)
                if key == "profiles":
                    current["profiles"] = m.group(2)
                continue
            m = re.match(r'^      - "?([^"]+)"?\s*$', line)
            if m and key == "ports":
                port = re.sub(
                    r"\$\{([A-Z_]+):-([^}]*)\}",
                    lambda v: env.get(v.group(1), v.group(2)),
                    m.group(1),
                )
                parts = port.split(":")
                if len(parts) == 3:
                    current["ports"].append((parts[1], parts[2]))
    return services


# ---------------------------------------------------------------------- checking


class Checker:
    def __init__(self, inp: Inputs) -> None:
        self.inp = inp
        self.errors: list[str] = []

    def err(self, where: str, message: str) -> None:
        self.errors.append(f"{where}: {message}")

    def path(self, where: str, path: str) -> None:
        if not (ROOT / path).exists():
            self.err(where, f"path {path} does not exist")

    def route(self, where: str, operation: str) -> None:
        method, _, path = operation.partition(" ")
        if method.lower() not in self.inp.spec["paths"].get(path, {}):
            self.err(where, f"route {operation} is not in contracts/openapi/v1.json")

    def route_prefix(self, where: str, prefix: str) -> None:
        if not any(p.startswith(prefix) for p in self.inp.spec["paths"]):
            self.err(where, f"no route starts with {prefix}")

    def tool(self, where: str, name: str) -> None:
        if name not in self.inp.tools:
            self.err(where, f"MCP tool {name} is not in contracts/mcp/tools-v1.json")

    def tool_prefix(self, where: str, prefix: str) -> None:
        if not any(t.startswith(prefix) for t in self.inp.tools):
            self.err(where, f"no MCP tool starts with {prefix}")

    def resource(self, where: str, uri: str) -> None:
        if uri not in self.inp.resources:
            self.err(where, f"MCP resource {uri} is not in contracts/mcp/tools-v1.json")

    def container(self, where: str, name: str) -> None:
        if name not in self.inp.prod and name not in self.inp.dev:
            self.err(where, f"container {name} is in no Compose stack")

    def part(self, where: str, name: str) -> None:
        if name not in self.inp.parts:
            self.err(where, f"part {name} is not in deploy/production/parts.yaml")

    def symbol(self, where: str, ref: str) -> None:
        path, _, name = ref.rpartition(":")
        tree = self.inp.tree(path)
        if tree is None:
            self.err(where, f"cannot read {path}")
        elif not find_symbol(tree, name.split(".")):
            self.err(where, f"{name} is not defined in {path}")

    def literal(self, where: str, ref: str) -> None:
        path, _, text = ref.rpartition(":")
        try:
            found = text in (ROOT / path).read_text(encoding="utf-8")
        except OSError:
            found = False
        if not found:
            self.err(where, f"{text!r} is not in {path}")

    def ref(self, where: str, ref: tuple[str, str]) -> str:
        """Check one reference and return its hover text."""
        kind, value = ref
        check = {
            "route": self.route,
            "tool": self.tool,
            "resource": self.resource,
            "container": self.container,
            "part": self.part,
            "symbol": self.symbol,
            "literal": self.literal,
        }.get(kind)
        if check is None:
            self.err(where, f"unknown reference kind {kind}")
            return value
        check(where, value)
        return {
            "route": "REST " + value,
            "tool": "MCP tool " + value,
            "resource": "MCP resource " + value,
            "container": "container " + value,
            "part": "part " + value,
            "symbol": "code " + value,
            "literal": "code " + value,
        }[kind]


def find_symbol(tree: ast.Module, parts: list[str]) -> bool:
    body = tree.body
    for i, name in enumerate(parts):
        found = None
        for node in body:
            if isinstance(node, ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef):
                if node.name == name:
                    found = node
            elif isinstance(node, ast.Assign):
                if any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
                    found = node
            elif isinstance(node, ast.AnnAssign):
                if isinstance(node.target, ast.Name) and node.target.id == name:
                    found = node
            if found:
                break
        if found is None:
            return False
        if i < len(parts) - 1:
            if not isinstance(found, ast.ClassDef):
                return False
            body = found.body
    return True


# ---------------------------------------------------------------------- drawing


class Draw:
    """Drawing helpers over build.Svg."""

    def __init__(self, inp: Inputs) -> None:
        self.B = inp.B
        self.inp = inp

    def style(self, kind: str) -> dict:
        t = self.B.TIERS
        table = {
            "toolkit": t["toolkit"],
            "pack": t["pack"],
            "refapp": t["refapp"],
            "reforch": t["reforch"],
            "contracts": t["contracts"],
            "client": t["contracts"],
            "deploy": t["deploy"],
            "app": dict(fill="#f7f7f7", stroke="#808080", ink="#333333", dash=None),
            "state": dict(fill="#ffffff", stroke="#808080", ink="#333333", dash="2 3"),
            "external": dict(fill="#ffffff", stroke="#808080", ink="#333333", dash="6 4"),
        }
        st = dict(table[kind])
        if st.get("dash") == "10 6":
            st["dash"] = "7 4"
        return st

    def para(
        self, svg, x, y, w, s, size=12.5, fill=INK, bold=False, mono=False, anchor="start", lh=None
    ) -> float:
        lh = lh or round(size * 1.4, 1)
        for line in self.B.wrap(s, size, w, bold, mono):
            svg.rich(x, y + size, line, size, fill, bold=bold, mono_fill=fill, anchor=anchor)
            y += lh
        return y

    def lines(self, s, size, w, bold=False, mono=False) -> int:
        return len(self.B.wrap(s, size, w, bold, mono))

    @contextmanager
    def tip(self, svg, text: str):
        svg.add(f"<g><title>{escape(text)}</title>")
        yield
        svg.add("</g>")

    def header(self, svg, title: str, subtitle: str) -> float:
        svg.text(M, 32, title, 22, INK, bold=True)
        return self.para(svg, M, 44, W - 2 * M, subtitle, 13, MUTED) + 10

    def chip(self, svg, x, y, s, st, size=11.5, mono=False, fill=None) -> float:
        w = self.B.tw(s, size, mono=mono, bold=not mono) + 14
        svg.rect(x, y, w, size + 8, fill or "#ffffff", st["stroke"], 1.2, rx=(size + 8) / 2)
        svg.text(x + 7, y + size + 1, s, size, st["ink"], bold=not mono, mono=mono)
        return w

    def customize(self, svg, x: float, y: float) -> float:
        """The CUSTOMIZE tag of a reference part: left edge ``x``, middle ``y``. Returns its width."""
        label, size = "CUSTOMIZE", 10
        w = self.B.tw(label, size, bold=True) + 0.8 * len(label) + 14
        svg.rect(x, y - 8, w, 16, REF_TAG, "none", 0, rx=8)
        svg.text(x + 7, y + 3.6, label, size, "#ffffff", bold=True, spacing=0.8)
        return w

    def chips(self, svg, x, y, w, items, st, size=11.5, mono=False) -> float:
        cx, cy = x, y
        for item in items:
            cw = self.B.tw(item, size, mono=mono, bold=not mono) + 14
            if cx + cw > x + w and cx > x:
                cx, cy = x, cy + size + 14
            self.chip(svg, cx, cy, item, st, size, mono)
            cx += cw + 6
        return cy + size + 8

    def swatches(self, svg, y, kinds: list[tuple[str, str]]) -> float:
        x = M
        for kind, label in kinds:
            st = self.style(kind)
            svg.rect(x, y, 20, 14, st["fill"], st["stroke"], 1.6, rx=3, dash=st["dash"])
            svg.text(x + 26, y + 11.5, label, 12, MUTED)
            x += 26 + self.B.tw(label, 12) + 22
        return y + 24


def card(
    d: Draw,
    w: float,
    kind: str,
    title: str,
    *,
    path: str | None = None,
    body: str = "",
    rows: list[tuple[str, str, bool]] = (),
    fill: str | None = None,
) -> tuple[float, list[str]]:
    """A card drawn at the origin. Returns its height and its SVG parts."""
    st = d.style(kind)
    s = d.B.Svg()
    inner = w - 24
    y = 11.0
    s.text(12, y + 14, title, 14, st["ink"], bold=True)
    y += 21
    if path:
        y = d.para(s, 12, y, inner, path, 11, MUTED, mono=True, lh=14) + 3
    if body:
        y = d.para(s, 12, y, inner, body, 12.5, INK) + 2
    for label, value, mono in rows:
        y += 5
        s.text(12, y + 11, label, 10.5, MUTED, bold=True)
        y = d.para(s, 66, y, inner - 54, value, 11.5 if mono else 12.5, INK, mono=mono, lh=15.5)
    h = y + 10
    return h, [
        f'<rect x="0" y="0" width="{w:.1f}" height="@H@" rx="8" fill="{fill or "#ffffff"}" '
        f'stroke="{st["stroke"]}" stroke-width="1.6"'
        + (f' stroke-dasharray="{st["dash"]}"' if st["dash"] else "")
        + "/>",
        *s.parts,
    ]


def place(svg, x: float, y: float, h: float, parts: list[str]) -> None:
    svg.add(f'<g transform="translate({x:.1f},{y:.1f})">')
    svg.parts.extend(p.replace("@H@", f"{h:.1f}") for p in parts)
    svg.add("</g>")


def grid(d: Draw, svg, y: float, x: float, w: float, cols: int, cards: list, gap=12) -> float:
    """Place ``cards`` as (kind, title, kwargs) in equal-width columns, equal height per row."""
    cw = (w - gap * (cols - 1)) / cols
    built = [card(d, cw, kind, title, **kw) for kind, title, kw in cards]
    for i in range(0, len(built), cols):
        row = built[i : i + cols]
        h = max(b[0] for b in row)
        for j, (_, parts) in enumerate(row):
            place(svg, x + j * (cw + gap), y, h, parts)
        y += h + gap
    return y


def band(d: Draw, svg, y: float, x: float, w: float, kind: str, label: str, sub: str, build):
    """A tier band: ``build(svg, x, y, w)`` draws inside and returns its bottom."""
    st = d.style(kind)
    inner = d.B.Svg()
    top = y + 34
    bottom = build(inner, x + 12, top, w - 24)
    h = bottom - y + 8
    svg.rect(x, y, w, h, st["fill"], st["stroke"], 2, rx=10, dash=st["dash"])
    svg.text(x + 14, y + 20, label, 12, st["ink"], bold=True, spacing=0.6)
    sx = x + 14 + d.B.tw(label, 12, bold=True) + 8 * len(label) / 10 + 12
    if kind in ("refapp", "reforch"):
        sx += d.customize(svg, sx, y + 16) + 10
    if sub:
        svg.text(sx, y + 20, sub, 11.5, MUTED)
    svg.parts.extend(inner.parts)
    return y + h


# ------------------------------------------------------------- structure: overview


def overview(d: Draw, ck: Checker) -> str:
    B, inp = d.B, d.inp
    svg = B.Svg()
    tk, pk, ro, ra, ct = (d.style(k) for k in ("toolkit", "pack", "reforch", "refapp", "contracts"))
    y = d.header(
        svg,
        "GeoNeMo Toolkit",
        "Applications on top. The toolkit and agent orchestration side by side, each with its "
        "own API. Packs plug in below the toolkit.",
    )
    # applications
    app_h = 96
    svg.rect(M, y, W - 2 * M, app_h, ra["fill"], ra["stroke"], 2, rx=10)
    svg.text(M + 14, y + 20, "APPLICATIONS", 12, ra["ink"], bold=True, spacing=0.6)
    tag_w = d.customize(svg, M + 134, y + 16)
    svg.text(
        M + 134 + tag_w + 10,
        y + 20,
        "reference applications: customize them, or use any application on the same APIs",
        11.5,
        MUTED,
    )
    bw = (W - 2 * M - 36) / 2
    for i, (name, lines, tip) in enumerate(
        [
            (
                "Agent Console",
                ["Operator UI: launch and observe agents,", "browse knowledge and reports"],
                "reference application",
            ),
            (
                "Monitoring",
                [
                    "Telemetry, traces, fleet and run reporting",
                    "from the toolkit's spans and open APIs",
                ],
                "reference application",
            ),
        ]
    ):
        bx = M + 12 + i * (bw + 12)
        with d.tip(svg, f"{name}: {tip}"):
            svg.rect(bx, y + 32, bw, 54, "#ffffff", ra["stroke"], 1.6, rx=8, dash="7 4")
            svg.text(bx + 12, y + 51, name, 13.5, ra["ink"], bold=True)
            svg.text(bx + bw - 12, y + 51, "reference", 11, ra["ink"], anchor="end", italic=True)
            for j, ln in enumerate(lines):
                svg.text(bx + 12, y + 67 + j * 14, ln, 12, INK)
    for cont in ("console", "monitoring-api"):
        ck.container("overview", cont)
    y += app_h

    left_w, mid_w, gap = 580, 96, 12
    right_w = W - 2 * M - left_w - mid_w - 2 * gap
    lx, mx, rx = M, M + left_w + gap, M + left_w + mid_w + 2 * gap
    # API bars
    ay = y + 26
    for x, w, title, sub in (
        (lx, left_w, "TOOLKIT APIs", "REST /v1  ·  MCP tools  ·  skills"),
        (rx, right_w, "AGENT SERVICE API", "launch, observe, converse"),
    ):
        svg.rect(x, ay, w, 44, ct["fill"], ct["stroke"], 2.2, rx=10)
        svg.text(x + w / 2, ay + 19, title, 14, ct["ink"], bold=True, anchor="middle")
        svg.text(x + w / 2, ay + 35, sub, 12, INK, anchor="middle")
        svg.line(x + w / 2, y + 2, x + w / 2, ay - 2, ARROW, 1.8, marker="a-dark")
        svg.line(x + w / 2, ay + 60 - 10, x + w / 2, ay + 46, ARROW, 1.8, marker="a-dark")
    y = ay + 62

    # toolkit
    caps = {c.id: c for c in B.CAPABILITIES}
    knowledge = [c.title for c in B.CAPABILITIES if c.group == "knowledge"]
    skills = [s.removeprefix("geonemo-").replace("-", " ") for s in caps["skills"].skills]
    tools_items = [
        ("Async tool runs", "tools/runs/controller.py:RunController"),
        ("GPU time sharing", "tools/gpu_admission.py:GpuAdmissionStore"),
        ("GPU status and control", "tools/gpu_control.py:GpuControlClient"),
        ("GPU jobs on NeMo Platform", "tools/gpu_jobs.py:PlatformJobsBackend"),
        ("Tool families from packs", "core/mcp/src/geonemo/mcp/families.py:load_families"),
    ]
    for _, sym in tools_items:
        ck.symbol("overview", sym)
    columns = [
        ("1  KNOWLEDGE", knowledge),
        ("2  TOOLS", [t for t, _ in tools_items]),
        ("3  SKILLS", skills),
    ]
    core_chips = [
        "REST app",
        "MCP server",
        "access + scopes",
        "idempotent writes",
        "OpenTelemetry spans",
        "extension registry",
        "health + status",
        "event feeds",
    ]
    state_chips = ["PostgreSQL", "Milvus", "canonical GKB Markdown"]
    colw = (left_w - 24 - 20) / 3
    item_h = 21
    col_h = 34 + max(len(items) for _, items in columns) * item_h + 6
    chips_svg = B.Svg()
    cy = d.chips(chips_svg, 0, 0, left_w - 140, core_chips, tk, 11)
    sy = d.chips(chips_svg, 0, cy + 4, left_w - 140, state_chips, tk, 11)
    core_h = sy + 20
    tk_h = 58 + col_h + 12 + core_h + 14
    svg.rect(lx, y, left_w, tk_h, tk["fill"], tk["stroke"], 2.6, rx=12)
    svg.text(lx + 14, y + 24, "GEONEMO TOOLKIT", 16, tk["ink"], bold=True)
    svg.text(
        lx + 14, y + 42, "required  ·  names no sensor, domain or model", 12, tk["ink"], bold=True
    )
    for i, (head, items) in enumerate(columns):
        x = lx + 12 + i * (colw + 10)
        svg.rect(x, y + 54, colw, col_h, "#ffffff", tk["stroke"], 1.4, rx=8)
        svg.rect(x, y + 54, colw, 24, tk["stroke"], "none", 0, rx=8)
        svg.text(x + 10, y + 71, head, 12.5, ON_ACCENT, bold=True, spacing=0.4)
        for j, it in enumerate(items):
            svg.text(x + 10, y + 96 + j * item_h, it, 12, INK)
    cy0 = y + 54 + col_h + 10
    svg.rect(lx + 12, cy0, left_w - 24, core_h, "#ffffff", tk["stroke"], 1.6, rx=8)
    svg.text(lx + 24, cy0 + 22, "CORE", 12.5, tk["ink"], bold=True, spacing=0.4)
    svg.text(lx + 24, cy0 + 38, "serving code", 11, MUTED)
    svg.text(lx + 24, cy0 + 10 + cy + 4 + 14, "state", 11, MUTED, bold=True)
    gx = lx + 12 + 112
    svg.add(f'<g transform="translate({gx:.1f},{cy0 + 10:.1f})">')
    svg.parts.extend(chips_svg.parts)
    svg.add("</g>")
    y_after_tk = y + tk_h

    # agent orchestration
    inner_h = tk_h
    svg.rect(rx, y, right_w, inner_h, ro["fill"], ro["stroke"], 2.4, rx=12)
    svg.text(rx + 12, y + 24, "AGENT ORCHESTRATION", 12.5, ro["ink"], bold=True)
    tag_w = d.customize(svg, rx + 12, y + 37)
    svg.text(rx + 12 + tag_w + 8, y + 41, "where agents run", 11.5, MUTED)
    boxes = [
        (
            "Agent service",
            ["agents, releases, runs,", "deployments, wakes"],
            ["agent-service-api", "agent-controller"],
        ),
        (
            "NeMo agent runtime",
            ["NeMo Platform projects and", "runs the agents"],
            ["nemo-platform"],
        ),
        ("Agent templates", ["generic and maritime", "agents, MCP bridge"], []),
    ]
    for c in ("agent-service-api", "agent-controller", "nemo-platform"):
        ck.container("overview", c)
    by = y + 52
    bh = (inner_h - 52 - 10 - 8 * 2) / 3
    for name, lines, conts in boxes:
        with d.tip(svg, name + (": " + ", ".join(conts) if conts else "")):
            svg.rect(rx + 10, by, right_w - 20, bh, "#ffffff", ro["stroke"], 1.6, rx=8, dash="7 4")
            svg.text(rx + 20, by + 20, name, 13, ro["ink"], bold=True)
            for j, ln in enumerate(lines):
                svg.text(rx + 20, by + 37 + j * 14, ln, 11.5, INK)
        by += bh + 8

    # agent APIs
    svg.rect(mx, ay + 62, mid_w, tk_h, ct["fill"], ct["stroke"], 2.2, rx=10)
    svg.text(mx + mid_w / 2, ay + 84, "AGENT APIs", 12.5, ct["ink"], bold=True, anchor="middle")
    for j, ln in enumerate(
        ["MCP tools", "skill", "resources", "", "REST /v1", "", "scoped", "credentials"]
    ):
        if ln:
            svg.text(mx + mid_w / 2, ay + 112 + j * 17, ln, 12, INK, anchor="middle")
    for ay2 in (ay + 62 + tk_h / 2 - 10,):
        svg.line(rx - 2, ay2, mx + mid_w + 2, ay2, ARROW, 1.8, marker="a-dark")
        svg.line(mx - 2, ay2, lx + left_w + 2, ay2, ARROW, 1.8, marker="a-dark")
    y = y_after_tk + 26

    # packs
    names = [
        (
            "sentinel",
            "Sentinel",
            "sensor",
            "Sentinel-1 and -2 acquisition, product and media adapters, the sentinel2 encoder input, ingest",
        ),
        (
            "maritime",
            "Maritime",
            "domain, needs Sentinel",
            "Vessel detection tool family, S1 and S2 detectors, Ship reports, maritime skills",
        ),
        ("clay", "Clay", "model", "Clay embeddings through the embedding service"),
        ("nemotron", "Nemotron", "model", "Nemotron VL text and image embeddings"),
    ]
    for pname, *_ in names:
        ck.part("overview", pname)
        ck.path("overview", f"packs/{pname}")
    pw = (left_w - 24 - 12) / 2
    heights = [24 + d.lines(desc, 11.5, pw - 20) * 14.5 + 12 for *_, desc in names]
    row_h = [max(heights[0], heights[1]), max(heights[2], heights[3])]
    pack_h = 36 + sum(row_h) + 8 + 10
    svg.rect(lx, y, left_w, pack_h, pk["fill"], pk["stroke"], 2, rx=12, dash=pk["dash"])
    svg.text(lx + 14, y + 22, "PACKS", 12, pk["ink"], bold=True, spacing=0.6)
    svg.text(lx + 70, y + 22, "optional  ·  plug in through the extension registry", 11.5, MUTED)
    svg.line(lx + left_w / 2, y - 2, lx + left_w / 2, y - 20, ARROW, 1.8, marker="a-dark")
    py = y + 34
    for i, ((pname, title, kind, desc), h) in enumerate(
        zip(names, [row_h[0], row_h[0], row_h[1], row_h[1]], strict=True)
    ):
        x = lx + 12 + (i % 2) * (pw + 12)
        with d.tip(svg, f"packs/{pname}"):
            svg.rect(x, py, pw, h, "#ffffff", pk["stroke"], 1.5, rx=8)
            svg.text(x + 10, py + 18, title, 13, pk["ink"], bold=True)
            svg.text(x + 18 + B.tw(title, 13, bold=True), py + 18, kind, 11, MUTED)
            d.para(svg, x + 10, py + 25, pw - 20, desc, 11.5, INK, lh=14.5)
        if i % 2 == 1:
            py += h + 8
    # legend on the right
    ly = y
    svg.rect(rx, ly, right_w, pack_h, "#ffffff", LINE, 1.3, rx=10)
    svg.text(rx + 12, ly + 20, "KEY", 11.5, MUTED, bold=True, spacing=0.6)
    for k, (kind, label) in enumerate(
        [
            ("toolkit", "Toolkit (required)"),
            ("pack", "Pack (optional)"),
            ("reforch", "Reference (customize)"),
            ("contracts", "Open APIs"),
        ]
    ):
        st = d.style(kind)
        yy = ly + 32 + k * 21
        svg.rect(rx + 12, yy, 20, 14, st["fill"], st["stroke"], 1.6, rx=3, dash=st["dash"])
        svg.text(rx + 40, yy + 11.5, label, 12, INK)
    y += pack_h + 18
    return svg.document(
        W,
        int(y),
        "GeoNeMo Toolkit overview",
        "Applications on top. The required toolkit (knowledge, tools, skills, with core) and the "
        "optional agent orchestration side by side, each with its own API. Packs plug in below "
        "the toolkit.",
    )


def overview_target(d: Draw, ck: Checker) -> str:
    import concept

    return framed(concept.render("reference", CONCEPT_RECOLOR))


# ----------------------------------------------------------- structure: capabilities

CAP_TEXT = {
    "catalog": "Collections and records. Search by place, time and attributes.",
    "layers": "Typed layers over collections, snapshots, derived outputs and the ontology.",
    "media": "Inspect, preview, download and georeference media and product assets.",
    "gkb": "Validated reports with evidence and lineage, from canonical Markdown.",
    "retrieval": "Corpora, embedding jobs and search by text, image or vector.",
    "models": "Embedding setups and defaults over any hosted or remote encoder.",
    "toolruns": "Durable GPU jobs, GPU time sharing, and status and control per GPU.",
    "skills": "Procedures that teach any harness to work with geospatial data and the APIs.",
    "mcp": "Every toolkit capability as scoped MCP tools, over HTTP and stdio.",
    "access": "Sign-in, API tokens, consent and discovery of what a caller may do.",
    "status": "Liveness, readiness, per-service status, incidents and history.",
    "events": "Replayable feeds of catalog and GKB changes.",
}
CAP_PACKS = {
    "catalog": "sensor packs add product manifests",
    "layers": "operators compose layer adapters",
    "media": "sensor packs add georeferencing and display recipes",
    "gkb": "packs add extension schemas and renderers",
    "retrieval": "packs add sources, models and input types",
    "models": "model packs add adapters",
    "toolruns": "tool families add their routes and tools",
    "skills": "packs add their own skills",
    "access": "packs add tool scopes",
    "status": "packs add health checks",
}


def capabilities(d: Draw, ck: Checker) -> str:
    B = d.B
    svg = B.Svg()
    tk = d.style("toolkit")
    y = d.header(
        svg,
        "Toolkit capabilities",
        "What a toolkit-only deployment offers any harness or application: route groups, "
        "MCP tools and skills, grouped as knowledge, tools, skills and core.",
    )
    by_id = {c.id: c for c in B.CAPABILITIES}
    missing = set(CAP_TEXT) - set(by_id)
    if missing:
        ck.err("capabilities", f"unknown capabilities {sorted(missing)}")
    tool_names = sorted(d.inp.tools)

    def cap_card(cid: str) -> tuple:
        c = by_id[cid]
        rows = []
        if c.api:
            for p in c.api:
                ck.route_prefix(cid, p)
            rows.append(("REST", ", ".join(p + "*" if p.endswith("-") else p for p in c.api), True))
        if c.tools:
            names = [t for t in tool_names if any(t.startswith(p) for p in c.tools)]
            names = [t for t in names if not t.startswith(("vessel_", "sentinel_"))]
            for p in c.tools:
                ck.tool_prefix(cid, p)
            if len(names) > 5:
                names = [p + "*" for p in c.tools]
            rows.append(("MCP", ", ".join(names), True))
        if c.skills:
            for s in c.skills:
                ck.path(cid, f"skills/skills/{s}/SKILL.md")
            rows.append(("Skills", ", ".join(s.removeprefix("geonemo-") for s in c.skills), True))
        if cid in CAP_PACKS:
            rows.append(("Packs", CAP_PACKS[cid], False))
        return ("toolkit", c.title, dict(body=CAP_TEXT[cid], rows=rows))

    groups = [
        ("1  GEOSPATIAL KNOWLEDGE", "knowledge", 2),
        ("2  GEOSPATIAL TOOLS", "tools", 1),
        ("3  GEOSPATIAL SKILLS", "skills", 1),
        ("CORE", "core", 2),
    ]
    for label, group, cols in groups:
        ids = [c.id for c in B.CAPABILITIES if c.group == group]
        if group == "core":
            ids = [i for i in ids if i in CAP_TEXT]

        def build(inner, x, yy, w, ids=ids, cols=cols):
            cards = [cap_card(i) for i in ids]
            return grid(d, inner, yy, x, w, cols, cards, gap=10)

        y = band(d, svg, y, M, W - 2 * M, "toolkit", label, "", build) + 12
    svg_h = int(y + 8)
    return svg.document(
        W,
        svg_h,
        "GeoNeMo Toolkit capabilities",
        "Toolkit capabilities with their REST route groups, MCP tools and skills.",
    )


# ------------------------------------------------------------ structure: components


def row_value(ck: Checker, where: str, row) -> tuple[str, str, bool]:
    label, kind, vals = row
    if kind == "routes":
        for v in vals:
            ck.route_prefix(where, v)
        return label, ", ".join(v + "*" if v.endswith("-") else v for v in vals), True
    if kind == "exact":
        for v in vals:
            ck.route(where, v)
        return label, ", ".join(vals), True
    if kind == "tools":
        for v in vals:
            ck.tool_prefix(where, v)
        return label, ", ".join(v + "*" for v in vals), True
    if kind == "containers":
        for v in vals:
            ck.container(where, v)
        return label, ", ".join(vals), True
    if kind == "code":
        for v in vals:
            ck.literal(where, v)
        return label, ", ".join(v.rpartition(":")[2] for v in vals), True
    if kind == "mono":
        return label, vals, True
    return label, vals, False


def component_sheet(d: Draw, ck: Checker, name: str, title: str, subtitle: str, sections) -> str:
    B = d.B
    svg = B.Svg()
    y = d.header(svg, title, subtitle)
    for kind, label, sub, cols, specs in sections:

        def build(inner, x, yy, w, specs=specs, cols=cols, kind=kind):
            cards = []
            for spec in specs:
                where = f"{name}: {spec['title']}"
                if spec.get("path"):
                    ck.path(where, spec["path"].rstrip("/"))
                rows = [row_value(ck, where, r) for r in spec.get("rows", ())]
                cards.append(
                    (
                        spec.get("kind", kind),
                        spec["title"],
                        dict(path=spec.get("path"), body=spec.get("body", ""), rows=rows),
                    )
                )
            return grid(d, inner, yy, x, w, cols, cards, gap=10)

        y = band(d, svg, y, M, W - 2 * M, kind, label, sub, build) + 12
    return svg.document(W, int(y + 4), title, subtitle)


REG = "core/parts.py:PartRegistry."

KNOWLEDGE = [
    (
        "toolkit",
        "KNOWLEDGE",
        "knowledge/",
        2,
        [
            dict(
                title="Catalog + spatial search",
                path="knowledge/spatial_catalog/",
                body="Collections and records with PostGIS footprints and H3 cells, collection "
                "metadata and directory ingest. Sensor-neutral: product manifests come from packs.",
                rows=[
                    ("REST", "routes", ["/v1/catalog"]),
                    ("MCP", "tools", ["catalog_"]),
                    ("State", "text", "catalog schema in PostgreSQL with PostGIS"),
                ],
            ),
            dict(
                title="Collection layers + ontology",
                path="knowledge/collection_layers/",
                body="Typed layers derived from collections, layer snapshots, bindings to "
                "retrieval corpora, derived outputs and the ontology. Operators compose the "
                "layer adapters; they are never uploaded.",
                rows=[
                    (
                        "REST",
                        "routes",
                        [
                            "/v1/ontology",
                            "/v1/layer-snapshots",
                            "/v1/layer-corpus-bindings",
                            "/v1/collection-descriptors",
                            "/v1/derived-outputs",
                        ],
                    ),
                    ("MCP", "tools", ["collection_layer", "ontology_"]),
                    ("State", "text", "layer tables in the catalog schema"),
                ],
            ),
            dict(
                title="Media + georeferencing",
                path="knowledge/media_service.py",
                body="Inspect, preview and download media records and product assets, and "
                "georeference rasters. Sensor-specific geolocation and display recipes plug in "
                "from packs.",
                rows=[
                    ("REST", "routes", ["/v1/media"]),
                    ("State", "text", "media roots and product manifests on disk"),
                ],
            ),
            dict(
                title="Knowledge base (GKB)",
                path="knowledge/gkb/",
                body="Validated reports with evidence and lineage. Canonical Markdown is "
                "authoritative; PostgreSQL projections serve search and browse and can be "
                "rebuilt from it.",
                rows=[
                    ("REST", "routes", ["/v1/gkb"]),
                    ("MCP", "tools", ["gkb_"]),
                    ("Runs as", "containers", ["gkb-worker", "gkb-maintenance", "gkb-backup"]),
                    (
                        "State",
                        "text",
                        "canonical Markdown root, one writer set; geonemo_gkb projection schema",
                    ),
                ],
            ),
            dict(
                title="Shared retrieval",
                path="knowledge/embedding_retrieval/",
                body="Corpora built from catalog sources, embedding jobs and exact or filtered "
                "search over vector indexes. Sources come through a sensor-neutral port; "
                "vectors come from the embedding service.",
                rows=[
                    ("REST", "routes", ["/v1/retrieval"]),
                    ("MCP", "tools", ["retrieval_"]),
                    ("Runs as", "containers", ["retrieval-worker"]),
                    ("State", "text", "geonemo_retrieval schema, Milvus indexes, vector archives"),
                ],
            ),
            dict(
                title="Embeddings (model hosting)",
                path="knowledge/embedding_service.py",
                body="Embedding setups and defaults over any hosted or remote encoder. Model "
                "profiles and gateways are configuration; model packs add adapters.",
                rows=[
                    (
                        "REST",
                        "routes",
                        ["/v1/embedding-setups", "/v1/embedding-models", "/v1/embedding-default"],
                    ),
                    ("State", "text", "setups and defaults in the access records"),
                ],
            ),
        ],
    ),
    (
        "pack",
        "PACKS ADD TO KNOWLEDGE THROUGH",
        "the part registry",
        1,
        [
            dict(
                title="Registry hooks",
                body="A pack never changes knowledge's code. It registers what it adds.",
                rows=[
                    (
                        "Hooks",
                        "mono",
                        "add_input_type, add_embedding_adapter, add_retrieval_model, "
                        "add_product_resolver, add_media_headers, add_annotation_reader",
                    ),
                ],
            )
        ],
    ),
]


def registry_checks(ck: Checker, hooks: list[str]) -> None:
    for h in hooks:
        ck.symbol("registry hooks", "core/parts.py:PartRegistry." + h)


TOOLS = [
    (
        "toolkit",
        "TOOLS",
        "tools/",
        2,
        [
            dict(
                title="GPU time sharing",
                path="tools/gpu_admission.py",
                body="Durable GPU admission shared by controllers and workers, with history "
                "and an audit trail. Work asks for admission before it uses a GPU.",
                rows=[("State", "text", "an admission store private to NeMo Platform")],
            ),
            dict(
                title="GPU status + control",
                path="tools/gpu_control.py",
                body="Per-GPU status, and enabling or disabling a GPU. Changes need the GPU "
                "management scope.",
                rows=[("REST", "routes", ["/v1/status/gpus"])],
            ),
            dict(
                title="GPU jobs",
                path="tools/gpu_jobs.py",
                body="The port a tool family launches GPU workers through. The backend is "
                "NeMo Platform Jobs.",
                rows=[("Runs on", "containers", ["nemo-platform"])],
            ),
            dict(
                title="Run controller",
                path="tools/runs/controller.py",
                body="Leases durable runs, submits their GPU jobs, follows job status, checks "
                "results, and retries or fails runs. A tool family subclasses it.",
                rows=[
                    ("State", "text", "run records in the tools schema, kept by the family's store")
                ],
            ),
        ],
    ),
    (
        "pack",
        "TOOL FAMILIES",
        "from packs",
        1,
        [
            dict(
                title="Maritime vessel detection",
                path="packs/maritime/vessel_detection/",
                body="The tool family built today. It adds its own routes, MCP tools, run store "
                "and worker images, and runs its controller in its own container. Workers "
                "read a fixed request file and write a result file.",
                rows=[
                    ("REST", "routes", ["/v1/vessel-detection"]),
                    (
                        "MCP",
                        "tools",
                        ["vessel_detection_", "sentinel_1_vessel", "sentinel_2_vessel"],
                    ),
                    ("Runs as", "containers", ["vessel-controller", "vessel-storage-init"]),
                ],
            ),
        ],
    ),
]

CORE = [
    (
        "toolkit",
        "CORE",
        "core/",
        2,
        [
            dict(
                title="REST app",
                path="core/api/app.py",
                body="The /v1 FastAPI app: correlation IDs, body limits, authentication, "
                "forwarding to other API roles, and the routers that knowledge, tools and "
                "parts register. One process serves one role.",
                rows=[("Runs as", "containers", ["services-api"])],
            ),
            dict(
                title="Access + identity",
                path="core/access/",
                body="OIDC sign-in, API tokens, consent, workload credentials and scopes. "
                "Every API role authenticates against the same access records.",
                rows=[
                    ("REST", "routes", ["/v1/auth"]),
                    ("State", "text", "access records in PostgreSQL"),
                ],
            ),
            dict(
                title="MCP server",
                path="core/mcp/src/geonemo/mcp/",
                body="Scoped MCP tools and skill resources over stdio and streamable HTTP. A "
                "caller sees only what its scope grants, and the server calls the REST API "
                "like any client.",
                rows=[
                    ("Runs as", "containers", ["services-mcp"]),
                    ("REST", "routes", ["/v1/console/mcp"]),
                    ("State", "text", "none; the scope comes from a file"),
                ],
            ),
            dict(
                title="Part registry",
                path="core/parts.py",
                body="One place where packs and reference parts add routers, settings, "
                "runtime services, CLI groups and checks. The deployment's parts list decides "
                "what loads; core never imports a part by name.",
            ),
            dict(
                title="Event feeds",
                path="core/events/",
                body="Read-only, cursor-based feeds of catalog and GKB changes, kept for seven "
                "days. Nothing is claimed or acknowledged.",
                rows=[("REST", "routes", ["/v1/events"])],
            ),
            dict(
                title="Health + status",
                path="core/api/health.py",
                body="Liveness and readiness, per-service status, incidents and history.",
                rows=[
                    ("REST", "routes", ["/v1/health", "/v1/status"]),
                    ("Runs as", "containers", ["health-monitor"]),
                ],
            ),
            dict(
                title="Idempotency + spans",
                path="core/idempotency.py",
                body="Durable receipts for retried writes, and OpenTelemetry spans that go to "
                "any OTLP collector.",
            ),
            dict(
                title="Admin CLI",
                path="core/cli.py",
                body="geonemo-services: host-local administration of the database, access, "
                "GKB and retrieval. Destructive operations are never remote APIs.",
                rows=[("Runs as", "containers", ["database-admin"])],
            ),
        ],
    ),
]

PACKS = [
    (
        "pack",
        "PACKS",
        "packs/",
        2,
        [
            dict(
                title="Sentinel",
                path="packs/sentinel/",
                body="Sentinel-1 and Sentinel-2. Host-local acquisition from Copernicus Data "
                "Space into managed storage, catalog and media publication, product manifests, "
                "L1B ortho products, the sentinel2 encoder input and a batch ingest pipeline.",
                rows=[
                    (
                        "REST",
                        "exact",
                        [
                            "GET /v1/media/records/{collection}/{record_id}/product-manifest",
                            "GET /v1/media/records/{collection}/{record_id}/l1b-ortho",
                        ],
                    ),
                    ("CLI", "mono", "geonemo-services sentinel"),
                    ("State", "text", "managed SAFE files and receipts on the host"),
                ],
            ),
            dict(
                title="Maritime",
                path="packs/maritime/",
                body="Requires the Sentinel pack. The vessel-detection tool family, Sentinel-1 "
                "and Sentinel-2 detector images, Ship report schemas and renderers, and the "
                "maritime skills.",
                rows=[
                    (
                        "REST",
                        "routes",
                        [
                            "/v1/vessel-detection",
                            "/v1/gkb/artifacts/{artifact_id}/ship-visualization",
                        ],
                    ),
                    (
                        "MCP",
                        "tools",
                        ["vessel_detection_", "sentinel_1_vessel", "sentinel_2_vessel"],
                    ),
                    ("Runs as", "containers", ["vessel-controller", "vessel-storage-init"]),
                ],
            ),
            dict(
                title="Clay",
                path="packs/clay/",
                body="A model pack: the Clay encoder behind the embedding service and shared "
                "retrieval. Swappable by configuration.",
                rows=[("Adds", "code", ["packs/clay/part.py:clay-triton"])],
            ),
            dict(
                title="Nemotron",
                path="packs/nemotron/",
                body="A model pack: Nemotron VL text and image embeddings behind the embedding "
                "service and shared retrieval.",
                rows=[("Adds", "code", ["packs/nemotron/part.py:nemotron-vl"])],
            ),
        ],
    ),
]

ORCHESTRATION = [
    (
        "reforch",
        "AGENT ORCHESTRATION",
        "reference/orchestration/  ·  customize or replace",
        2,
        [
            dict(
                title="Agent service",
                path="reference/orchestration/agent-service/",
                body="Agent definitions, releases, deployments, instances, conversations, "
                "runs, tasks and event wakes. It runs as its own API role. The toolkit reaches "
                "it only through the orchestration port.",
                rows=[
                    (
                        "REST",
                        "routes",
                        [
                            "/v1/agent-imports",
                            "/v1/agent-definitions",
                            "/v1/agents",
                            "/v1/deployments",
                            "/v1/agent-instances",
                            "/v1/conversations",
                            "/v1/runs",
                        ],
                    ),
                    ("Runs as", "containers", ["agent-service-api", "agent-controller"]),
                    ("State", "text", "agents schema in PostgreSQL"),
                ],
            ),
            dict(
                title="NeMo agent releases",
                path="reference/orchestration/nemo/",
                body="The producer workspace for native NeMo agents: agent.yaml definitions, "
                "packaging and release commands, the stdio MCP bridge agents use to reach the "
                "toolkit, and the runtime image.",
                rows=[("Runs on", "containers", ["nemo-platform"])],
            ),
            dict(
                title="Agent templates",
                path="reference/orchestration/templates/",
                body="Domain-neutral agents such as a retrieval assistant and a report "
                "generator, with their skills.",
            ),
            dict(
                title="Maritime agents",
                path="reference/orchestration/maritime/",
                body="The maritime use case: vessel observers for optical and radar imagery, "
                "a fusion analyst and a collection observer.",
                rows=[("MCP", "tools", ["agent_task_"])],
            ),
            dict(
                title="Model connections",
                path="reference/orchestration/agent-service/connections.py",
                body="Connections from agents to inference gateways and model providers.",
                rows=[("REST", "routes", ["/v1/inference-connections", "/v1/inference-gateways"])],
            ),
        ],
    ),
]

APPLICATIONS = [
    (
        "refapp",
        "APPLICATIONS",
        "reference/application/  ·  customize or replace",
        2,
        [
            dict(
                title="Agent Console",
                path="reference/application/console/",
                body="A Next.js operator UI. Launch and observe agents, browse the catalog, "
                "knowledge and reports, and manage embeddings and GPUs. It reaches the "
                "toolkit and the agent service only through their APIs.",
                rows=[("Runs as", "containers", ["console"])],
            ),
            dict(
                title="Monitoring",
                path="reference/application/monitoring/",
                body="Telemetry, traces, fleet monitoring and run reporting. It reads the "
                "toolkit's OpenTelemetry spans and open APIs, and runs as its own API role.",
                rows=[
                    (
                        "REST",
                        "routes",
                        ["/v1/telemetry", "/v1/agent-monitoring", "/v1/agent-traces"],
                    ),
                    (
                        "Runs as",
                        "containers",
                        ["monitoring-api", "telemetry-retention", "agent-monitor"],
                    ),
                    ("State", "text", "telemetry schema in PostgreSQL, Phoenix trace store"),
                ],
            ),
            dict(
                title="Trace and GPU views",
                body="Phoenix shows traces. An optional exporter reports GPU metrics.",
                rows=[("Runs as", "containers", ["phoenix", "dcgm-exporter"])],
            ),
        ],
    ),
]


# ------------------------------------------------------------------- runtime sheets

ROLES = {
    "services-api": "Toolkit API role: /v1 routers; forwards other roles' paths",
    "services-mcp": "MCP server over streamable HTTP, one scope per caller",
    "gkb-worker": "Projects GKB artifacts into PostgreSQL; the writer set of the canonical root",
    "gkb-maintenance": "Compaction, event feeds and recovery jobs for the GKB",
    "gkb-backup": "GKB backup cycle",
    "retrieval-worker": "Runs retrieval jobs: prepare, encode, persist, index",
    "health-monitor": "Probes the services and records status history",
    "database-admin": "Host-local database administration shell",
    "vessel-controller": "Run controller for the vessel-detection tool family",
    "vessel-storage-init": "Prepares the tool-run staging storage",
    "monitoring-api": "Monitoring API role: telemetry, traces, fleet monitoring",
    "console": "Agent Console web UI",
    "phoenix": "Trace UI and OTLP endpoint",
    "telemetry-retention": "Retention for the telemetry store",
    "agent-monitor": "Agent fleet monitoring",
    "dcgm-exporter": "GPU metrics",
    "agent-service-api": "Agent service API role",
    "agent-controller": "Deploys agents, runs conversations, routes event wakes",
    "postgres": "PostgreSQL with PostGIS; schemas owned per tier",
    "nemo-platform": "NeMo Platform: agent deployments, models, GPU jobs. Private",
    "web-ingress": "TLS ingress",
    "seed": "Loads sample data into a development stack",
}
STATE = [
    (
        "toolkit",
        "catalog",
        "PostgreSQL schema",
        "Catalog records and footprints, layers and the ontology, event feeds.",
    ),
    (
        "toolkit",
        "geonemo_gkb",
        "PostgreSQL schema",
        "GKB projections. Rebuildable from the canonical root.",
    ),
    (
        "toolkit",
        "geonemo_retrieval",
        "PostgreSQL schema",
        "Embedding jobs, corpora and the artifact registry.",
    ),
    ("toolkit", "geonemo_tools", "PostgreSQL schema", "Tool-run records."),
    ("refapp", "geonemo_telemetry", "PostgreSQL schema", "Traces and reports for monitoring."),
    (
        "reforch",
        "geonemo_agents",
        "PostgreSQL schema",
        "Releases, deployments, instances, conversations, runs and wakes.",
    ),
    (
        "toolkit",
        "Canonical GKB root",
        "Markdown on disk",
        "Authoritative knowledge. One writer set per root.",
    ),
    (
        "toolkit",
        "Vector indexes",
        "Milvus, optional",
        "Retrieval indexes, provisioned by the operator.",
    ),
    ("toolkit", "Media and staging", "files on disk", "Products, chips and tool-run staging."),
    ("deploy", "NeMo Platform", "private", "Agent deployments, files and GPU jobs."),
]
VOLUMES = ["gkb_data", "services_state", "media_data", "collection_assets"]
TIER_TITLES = {
    "toolkit": ("TOOLKIT", "the server image unless noted"),
    "pack": ("PACKS", "from each pack's compose overlay"),
    "refapp": ("APPLICATIONS", "reference: customize or replace"),
    "reforch": ("ORCHESTRATION", "reference: customize or replace"),
    "deploy": ("SHARED INFRASTRUCTURE", "third-party images"),
}


def service_card(d, ck, name, info, extra=""):
    ck.container("runtime", name)
    optional = info.get("profiles", "").strip("[]\"' ")
    rows = []
    if optional:
        rows.append(("Profile", optional.replace('"', "").replace("'", ""), True))
    return ("toolkit", name, dict(body=ROLES[name] + extra, rows=rows))


def runtime(d: Draw, ck: Checker) -> str:
    B, inp = d.B, d.inp
    svg = B.Svg()
    y = d.header(
        svg,
        "Runtime",
        "The containers of the production stack by the tier that owns them, and the state each "
        "tier keeps. A toolkit-only deployment is the toolkit column plus shared infrastructure.",
    )
    for name in inp.prod:
        if name not in ROLES:
            ck.err("runtime", f"no role text for Compose service {name}")
    for tier, cols in (("toolkit", 3), ("pack", 2), ("refapp", 2), ("reforch", 2), ("deploy", 3)):
        label, sub = TIER_TITLES[tier]
        names = [n for n in inp.prod if B.COMPOSE[n][0] == tier]

        def build(inner, x, yy, w, names=names, cols=cols, tier=tier):
            cards = []
            for n in names:
                _, title, kw = service_card(d, ck, n, inp.prod[n])
                cards.append((tier, title, kw))
            return grid(d, inner, yy, x, w, cols, cards, gap=10)

        y = band(d, svg, y, M, W - 2 * M, tier, label, sub, build) + 12
    svg.text(M, y + 12, "STATE AND WHO OWNS IT", 12, INK, bold=True, spacing=0.8)
    y += 24
    for v in VOLUMES:
        if not re.search(rf"^  {v}:", inp.compose_text, re.M):
            ck.err("runtime", f"volume {v} is in no Compose stack")
    cards = [(t, n, dict(body=desc, rows=[("Kind", kind, False)])) for t, n, kind, desc in STATE]
    y = grid(d, svg, y, M, W - 2 * M, 2, cards, gap=10)
    return svg.document(W, int(y + 4), "GeoNeMo runtime by tier", "Containers and state by tier.")


# The defaults of deploy/compose.yml; the development stack publishes other ports.
DEFAULT_PORTS = {"3100", "8100", "8200", "6006", "4317", "5432"}


def deployment(d: Draw, ck: Checker) -> str:
    B, inp = d.B, d.inp
    svg = B.Svg()
    y = d.header(
        svg,
        "Deployment topology",
        "The development composition. One server image runs three API roles, the MCP server and "
        "the workers. Only the entry points publish ports.",
    )
    for name in inp.dev:
        if name not in ROLES:
            ck.err("deployment", f"no role text for Compose service {name}")

    def port(name: str) -> str:
        ports = inp.dev.get(name, {}).get("ports", [])
        return ", ".join(f":{h}" for h, _ in ports)

    def entry(name: str, label: str) -> tuple[str, str]:
        ck.container("deployment", name)
        p = port(name)
        if any(h in DEFAULT_PORTS for h, _ in inp.dev.get(name, {}).get("ports", [])):
            ck.err(
                "deployment", f"{name} shows a Compose default port, not the development stack's"
            )
        if not p:
            ck.err("deployment", f"{name} publishes no port in the development stack")
        return label, p

    # entry points
    entries = [
        entry("console", "Agent Console"),
        entry("services-api", "Toolkit API"),
        entry("services-mcp", "MCP at /mcp"),
        entry("phoenix", "Phoenix UI and OTLP"),
        entry("postgres", "PostgreSQL"),
    ]
    owner = {
        name: B.COMPOSE[name][0]
        for name in ("console", "services-api", "services-mcp", "phoenix", "postgres")
    }
    svg.text(
        M,
        y + 12,
        "ENTRY POINTS  (published ports, loopback by default)",
        12,
        INK,
        bold=True,
        spacing=0.6,
    )
    y += 22
    ew = (W - 2 * M - 8 * 4) / 5
    for i, (name, (label, p)) in enumerate(zip(owner, entries)):
        st = d.style(owner[name])
        x = M + i * (ew + 8)
        svg.rect(x, y, ew, 46, st["fill"], st["stroke"], 1.6, rx=8, dash=st["dash"])
        svg.text(x + ew / 2, y + 19, label, 12.5, st["ink"], bold=True, anchor="middle")
        svg.text(x + ew / 2, y + 36, p, 12, INK, mono=True, anchor="middle")
    y += 46
    for i in range(5):
        x = M + i * (ew + 8) + ew / 2
        svg.line(x, y + 2, x, y + 22, ARROW, 1.6, marker="a-dark")
    y += 26

    def tier_row(tier, label, names, cols):
        nonlocal y

        def build(inner, x, yy, w):
            cards = []
            for n in names:
                _, t, kw = service_card(d, ck, n, inp.dev.get(n, inp.prod.get(n, {})))
                cards.append((B.COMPOSE[n][0] if n in B.COMPOSE else tier, t, kw))
            return grid(d, inner, yy, x, w, cols, cards, gap=10)

        y = band(d, svg, y, M, W - 2 * M, tier, label, "", build) + 10

    tier_row(
        "toolkit",
        "API ROLES AND MCP  (one image, one role per process)",
        ["services-api", "agent-service-api", "monitoring-api", "services-mcp"],
        4,
    )
    svg.text(
        M,
        y + 8,
        "The toolkit API role forwards the agent service's and monitoring's paths to their own processes, so clients keep one address.",
        12,
        MUTED,
    )
    y += 20
    tier_row(
        "toolkit",
        "WORKERS AND CONTROLLERS",
        [
            "gkb-worker",
            "gkb-maintenance",
            "retrieval-worker",
            "health-monitor",
            "vessel-controller",
            "agent-controller",
            "telemetry-retention",
            "agent-monitor",
        ],
        4,
    )
    tier_row("deploy", "STATE AND PLATFORM", ["postgres", "nemo-platform"], 2)
    svg.text(M, y + 10, "Volumes: " + ", ".join(VOLUMES), 12, MUTED, mono=False)
    y = d.swatches(
        svg,
        y + 22,
        [
            ("toolkit", "toolkit"),
            ("pack", "pack"),
            ("reforch", "reference (customize)"),
            ("deploy", "infrastructure"),
        ],
    )
    for v in VOLUMES:
        if not re.search(rf"^  {v}:", inp.compose_text, re.M):
            ck.err("deployment", f"volume {v} is in no Compose stack")
    return svg.document(
        W,
        int(y + 4),
        "GeoNeMo deployment topology",
        "Compose services of the development stack: entry points, API roles, workers and state.",
    )


# ---------------------------------------------------------------------- flow sheets

KIND_NAMES = {
    "app": "caller",
    "toolkit": "toolkit",
    "pack": "pack",
    "reforch": "reference orchestration (customize)",
    "refapp": "reference application (customize)",
    "contracts": "typed client",
    "client": "typed client",
    "deploy": "infrastructure",
    "state": "state",
    "external": "external",
}


def badge(svg, x: float, y: float, n: int) -> None:
    """The number of a flow step: a green disc on the source lane, black text."""
    svg.add(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="9" fill="{BADGE}"/>')
    svg.text(x, y + 3.8, str(n), 10.5, ON_ACCENT, bold=True, anchor="middle")


def flow_sheet(d: Draw, ck: Checker, flow) -> str:
    B = d.B
    svg = B.Svg()
    n = len(flow.lanes)
    lane_ids = [lane.id for lane in flow.lanes]
    where = flow.name
    y = d.header(svg, flow.title, flow.intro)
    colw = (W - 2 * M) / n
    cx = {lane.id: M + colw * (i + 0.5) for i, lane in enumerate(flow.lanes)}

    # lanes
    heads = []
    for lane in flow.lanes:
        st = d.style(lane.kind)
        tips = [ck.ref(f"{where}: lane {lane.id}", r) for r in lane.refs]
        shown = []
        for kind, value in lane.refs:
            if kind in ("container", "part") and value not in lane.sub:
                shown.append(value)
        h = 14 + d.lines(lane.label, 13, colw - 24, True) * 17
        if lane.sub:
            h += d.lines(lane.sub, 11, colw - 24) * 14
        h += len(shown) * 14
        heads.append((lane, st, tips, shown, h + 10))
    head_h = max(h for *_, h in heads)
    for lane, st, tips, shown, _ in heads:
        x = cx[lane.id] - colw / 2 + 5
        with d.tip(svg, lane.label + ("\n" + "\n".join(tips) if tips else "")):
            svg.rect(x, y, colw - 10, head_h, st["fill"], st["stroke"], 1.8, rx=8, dash=st["dash"])
            ty = d.para(svg, x + 8, y + 7, colw - 26, lane.label, 13, st["ink"], bold=True, lh=17)
            if lane.sub:
                ty = d.para(svg, x + 8, ty + 1, colw - 26, lane.sub, 11, MUTED, lh=14)
            for s in shown:
                svg.text(x + 8, ty + 12, s, 10.5, st["ink"], mono=True)
                ty += 14
    life_top = y + head_h
    y = life_top + 14

    # steps
    body = B.Svg()
    num = 0
    for step in flow.steps:
        if step.src not in cx or step.dst not in cx:
            ck.err(where, f"step uses an unknown lane: {step.text[:40]}")
            continue
        tips = [ck.ref(f"{where}: {step.text[:40]}", r) for r in step.refs]
        shown = [
            (
                ("MCP\u00a0" + v) if k == "tool" else v,
                {"route": ROUTE_INK, "tool": TOOL_INK, "resource": SKILL_INK}[k],
            )
            for k, v in step.refs
            if k in ("route", "tool", "resource")
        ]
        if step.kind == "note":
            x1, x2 = sorted((cx[step.src], cx[step.dst]))
            x1, x2 = x1 - colw / 2 + 8, x2 + colw / 2 - 8
            w = x2 - x1
            nh = d.lines(step.text, 12, w - 20) * 16.5 + 14
            with d.tip(body, "\n".join(tips) or "note"):
                body.rect(x1, y, w, nh, NOTE_FILL, NOTE_LINE, 1.3, rx=6)
                d.para(body, x1 + 10, y + 6, w - 20, step.text, 12, INK, lh=16.5)
            y += nh + 12
            continue
        num += 1
        text = step.text
        dashed = step.kind == "reply"
        color = MUTED if dashed else INK
        x1, x2 = cx[step.src], cx[step.dst]
        if step.src == step.dst:
            left = W - M - (x1 + 54) < 220
            avail = (x1 - 54 - M) if left else (W - M - (x1 + 54))
            lw = min(avail, 360)
            lx = x1 - 52 - lw if left else x1 + 52
            anchor = "end" if left else "start"
            ax = lx + lw if left else lx
            th = d.lines(text, 12.5, lw) * 17.5
            rh = sum(d.lines(s, 11, lw, mono=True) * 15 for s, _ in shown)
            h = max(th + rh, 24)
            with d.tip(body, "\n".join(tips) or step.text):
                yy = d.para(body, ax, y, lw, text, 12.5, color, lh=17.5, anchor=anchor)
                for s, c in shown:
                    yy = d.para(body, ax, yy, lw, s, 11, c, mono=True, lh=15, anchor=anchor)
                sg = -1 if left else 1
                body.path(
                    f"M{x1 + 9 * sg:.1f},{y + 6:.1f} h{31 * sg} v{min(h, 24) - 4:.1f} h{-38 * sg}",
                    ARROW,
                    1.6,
                    marker="a-dark",
                )
                badge(body, x1, y + 6, num)
            y += h + 14
            continue
        span = abs(x2 - x1)
        lw = min(max(span - 16, 300), 440)
        mid = (x1 + x2) / 2
        lx = min(max(mid - lw / 2, M), W - M - lw)
        lines = B.wrap(text, 12.5, lw)
        th = len(lines) * 17.5
        mono_lines = []
        for s, c in shown:
            for ln in B.wrap(s, 11, lw, all_mono=True):
                mono_lines.append((ln, c))
        rh = len(mono_lines) * 15
        tw_ = max(
            [B.line_width(ln, 12.5) for ln in lines]
            + [B.line_width(ln, 11) for ln, _ in mono_lines]
            or [60]
        )
        with d.tip(body, "\n".join(tips) or step.text):
            bx = lx + (lw - tw_) / 2 if span >= tw_ else lx
            body.rect(
                mid - tw_ / 2 - 5,
                y - 2,
                tw_ + 10,
                th + rh + 4,
                "#ffffff",
                "none",
                0,
                rx=3,
                opacity=0.92,
            )
            ty = y
            for ln in lines:
                body.rich(mid, ty + 12.5, ln, 12.5, color, anchor="middle")
                ty += 17.5
            for ln, c in mono_lines:
                body.rich(mid, ty + 11, ln, 11, c, mono_fill=c, anchor="middle")
                ty += 15
            ay = y + th + rh + 12
            sign = 1 if x2 > x1 else -1
            body.line(
                x1 + 9 * sign,
                ay,
                x2 - 4 * sign,
                ay,
                MUTED if dashed else ARROW,
                1.7,
                dash="6 4" if dashed else None,
                marker="a-dark",
            )
            badge(body, x1, ay, num)
        y = ay + 16
    life_bottom = y
    for lane in flow.lanes:
        svg.line(cx[lane.id], life_top, cx[lane.id], life_bottom, LINE, 1.4, dash="3 4")
    svg.parts.extend(body.parts)
    y = life_bottom + 6
    kinds = []
    for lane in flow.lanes:
        k = "contracts" if lane.kind == "client" else lane.kind
        if k not in [kk for kk, _ in kinds]:
            kinds.append((k, KIND_NAMES[k]))
    y = d.swatches(svg, y, kinds)
    svg.line(M, y + 4, M + 30, y + 4, ARROW, 1.7, marker="a-dark")
    svg.text(M + 38, y + 8, "call", 12, MUTED)
    svg.line(M + 80, y + 4, M + 110, y + 4, MUTED, 1.7, dash="6 4", marker="a-dark")
    svg.text(M + 118, y + 8, "reply", 12, MUTED)
    y += 20
    return svg.document(W, int(y + 6), flow.title, flow.intro)


# --------------------------------------------------------------------------- main


def build_all(inp: Inputs, ck: Checker) -> dict[str, str]:
    import flows

    d = Draw(inp)
    registry_checks(
        ck,
        [
            "add_input_type",
            "add_embedding_adapter",
            "add_retrieval_model",
            "add_product_resolver",
            "add_media_headers",
            "add_annotation_reader",
        ],
    )
    out = {
        "overview.svg": overview(d, ck),
        "overview-target.svg": overview_target(d, ck),
        "capabilities.svg": capabilities(d, ck),
        "runtime.svg": runtime(d, ck),
        "deployment.svg": deployment(d, ck),
    }
    for name, title, sub, sections in (
        (
            "knowledge.svg",
            "Knowledge",
            "Geospatial knowledge served by the toolkit, and how packs extend it.",
            KNOWLEDGE,
        ),
        (
            "tools.svg",
            "Tools",
            "GPU tool services: admission, status and control, jobs, and the tool families packs add.",
            TOOLS,
        ),
        ("core.svg", "Core", "The serving code shared by knowledge, tools and skills.", CORE),
        (
            "packs.svg",
            "Packs",
            "Optional sensor, domain and model extensions. The toolkit never imports them.",
            PACKS,
        ),
        (
            "orchestration.svg",
            "Agent orchestration",
            "The reference agent service and runtime. Any orchestration that serves the same API can replace it.",
            ORCHESTRATION,
        ),
        (
            "applications.svg",
            "Applications",
            "The reference console and monitoring. Any application that uses the same APIs can replace them.",
            APPLICATIONS,
        ),
    ):
        out[name] = component_sheet(d, ck, name, title, sub, sections)
    names = [f.name for f in flows.FLOWS]
    if len(set(names)) != len(names):
        ck.err("flows", "duplicate flow names")
    for flow in flows.FLOWS:
        out[f"{flow.name}.svg"] = flow_sheet(d, ck, flow)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="fail on a wrong name or a stale SVG")
    args = parser.parse_args()
    try:
        inp = Inputs()
    except Missing as exc:
        if args.check:
            print(f"published.py: skipped, {exc}")
            return 0
        print(f"published.py: {exc}", file=sys.stderr)
        return 2
    ck = Checker(inp)
    outputs = build_all(inp, ck)
    if ck.errors:
        print(
            "published.py: names that the diagrams use but the code does not have:", file=sys.stderr
        )
        for e in ck.errors:
            print("  " + e, file=sys.stderr)
        return 1
    for name in list(outputs):
        outputs[name.removesuffix(".svg") + "-dark.svg"] = dark(outputs[name], name)
    for name, content in outputs.items():
        ET_parse(name, content)
    stale = []
    for name, content in outputs.items():
        path = HERE / name
        if args.check:
            if not path.exists() or path.read_text() != content:
                stale.append(str(path.relative_to(ROOT)))
        else:
            path.write_text(content)
            print(f"wrote {path.relative_to(ROOT)}")
    if stale:
        print(
            "out of date: " + ", ".join(stale) + "; run python3 docs/diagrams/published.py",
            file=sys.stderr,
        )
        return 1
    return 0


def ET_parse(name: str, content: str) -> None:
    from xml.etree import ElementTree

    try:
        ElementTree.fromstring(content)
    except ElementTree.ParseError as exc:
        raise SystemExit(f"{name} is not valid XML: {exc}") from exc


if __name__ == "__main__":
    raise SystemExit(main())
