#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generate the two level 0 concept diagrams of the toolkit-restructure design.

- ../target-architecture.svg shows the reference application and reference orchestration.
- ../target-architecture-custom.svg shows a custom application and custom orchestration in
  their place.

The content below is written by hand: the toolkit capabilities, the packs, the two reference
parts, and whether each toolkit capability is built, partial or missing in today's code. The
script lays them out, checks that every label fits its box, and writes the SVGs. build.py
also renders them, so `build.py --check` fails when either concept SVG is out of date.

    python3 docs/diagrams/concept.py   # write both SVGs

Standard library only.
"""

from __future__ import annotations

import re
from pathlib import Path
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parents[2]
DESIGN = ROOT / "docs/design/toolkit-restructure"
OUTPUTS = {"target-architecture.svg": "reference", "target-architecture-custom.svg": "custom"}
W = 1600

CORE_F, CORE_S, CORE_D = "#e8f1fc", "#3b82c4", "#1d4f86"
PACK_F, PACK_S, PACK_D = "#e2f4f0", "#0f7d6c", "#0b5247"
REF_F, REF_S, REF_D = "#eaf6e4", "#4c9a2a", "#2f6b1a"
CUS_F, CUS_S, CUS_D = "#f1ebfa", "#7a55b8", "#5a3a96"
CON_F, CON_S = "#fff1d6", "#e3a21a"
APP_F, APP_S = "#f4f6f9", "#4a5f7a"
ORC_F, ORC_S, ORC_D = "#f6f7f2", "#5f6b4e", "#3f4a30"
BUILT_F = "#c3dbf5"
STATE_FILL = {"built": BUILT_F, "partial": "url(#hatch)", "missing": "#fff"}
STATE_DASH = {"built": None, "partial": None, "missing": "5 4"}

# Conservative width estimate (DejaVu metrics), as in build.py.
NARROW = set("il.,:;|!'`ijI ")
SEMI = set('frt()[]{}/-"')
WIDE = set("mwMW@%&")


def tw(s, size, kind="sans", spacing=0.0):
    if kind == "mono":
        return len(s) * size * 0.603
    w = 0.0
    for ch in s:
        if ch == " ":
            w += 0.32
        elif ch in NARROW:
            w += 0.29
        elif ch in SEMI:
            w += 0.41
        elif ch in WIDE:
            w += 0.93
        elif ch.isupper():
            w += 0.72
        elif ch.isdigit():
            w += 0.64
        else:
            w += 0.6
    return w * size * (1.13 if kind == "bold" else 1.0) + len(s) * spacing


# render() clears these, then the drawing helpers append to them.
_out: list[str] = []
_errors: list[str] = []
add = _out.append


def fit(s, size, kind, width, where):
    w = tw(s, size, kind)
    if w > width:
        _errors.append(f"text overflow ({w:.0f} > {width:.0f}) in {where}: {s!r}")


def text(x, y, s, cls=None, anchor=None, style=None):
    a = f' class="{cls}"' if cls else ""
    a += f' text-anchor="{anchor}"' if anchor else ""
    a += f' style="{style}"' if style else ""
    add(f'  <text x="{x:g}" y="{y:g}"{a}>{escape(s)}</text>')


def rect(x, y, w, h, fill, stroke, sw=1.6, rx=10, dash=None):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    add(
        f'  <rect x="{x:g}" y="{y:g}" width="{w:g}" height="{h:g}" rx="{rx}" '
        f'fill="{fill}" stroke="{stroke}" stroke-width="{sw}"{d}/>'
    )


def arrow(x1, y1, x2, y2):
    add(
        f'  <line class="flow" x1="{x1:g}" y1="{y1:g}" x2="{x2:g}" y2="{y2:g}" '
        'marker-end="url(#arrow)"/>'
    )


def wrap(s, size, width):
    words, lines, cur = s.split(), [], ""
    for w_ in words:
        nxt = (cur + " " + w_).strip()
        if tw(nxt, size) > width and cur:
            lines.append(cur)
            cur = w_
        else:
            cur = nxt
    lines.append(cur)
    return lines


# ---------------------------------------------------------------- content
# (title, line, gap); gap is the "today:" note for a partial capability.
CORE = [
    (
        "GEOSPATIAL KNOWLEDGE",
        "Multispectral, multi-domain data at scale: layers, ontology and embeddings in one API.",
        [
            ("Catalog + spatial search", "items and collections by place and time", None),
            ("Data layers + ontology", "any layer, descriptors, derived outputs", None),
            ("Media + georeferencing", "imagery and files placed on the map", None),
            ("Embeddings", "any encoder: profiles, gateways, adapters", None),
            ("Retrieval", "semantic and spatial search over layers", None),
            ("Knowledge base (GKB)", "canonical reports and findings", None),
        ],
    ),
    (
        "GEOSPATIAL TOOLS",
        "GPU tool services for any harness, with GPU time sharing and hardware coordination.",
        [
            ("Async tool runs", "durable, idempotent GPU runs", "today: vessel detection only"),
            ("GPU time sharing", "durable GPU admission across controllers", None),
            ("Hardware coordination", "per-GPU status; enable or disable a GPU", None),
            (
                "Tool worker contract",
                "how GPU worker images plug in",
                "today: vessel detector images only",
            ),
            ("Tool families", "a tool's schemas, preflight and MCP tools", None),
        ],
    ),
    (
        "GEOSPATIAL SKILLS",
        "Skills for working with geospatial data and the GeoNeMo APIs, for any harness.",
        [
            ("Data skills", "imagery discovery · change analysis", None),
            ("Knowledge skills", "GKB research · GKB publish · reports", None),
            ("Access skills", "API and MCP credentials", None),
            ("Skills catalog", "versioned OCI catalog, validated in CI", None),
            ("Delivery to harnesses", "MCP skill resources for any MCP client", None),
        ],
    ),
]
PLATFORM = [
    (
        "services",
        [
            ("/v1 REST API", "built"),
            ("MCP server", "built"),
            ("access + scopes", "built"),
            ("idempotent writes", "built"),
            ("OpenTelemetry spans", "built"),
            ("extension registry", "built"),
        ],
    ),
    (
        "State:",
        [
            ("PostgreSQL", "built"),
            ("Milvus", "built"),
            ("canonical GKB root", "built"),
            ("host-only admin CLI", "built"),
        ],
    ),
]
COUNTS = {"built": 0, "partial": 0, "missing": 0}
for _n, _d, _items in CORE:
    for _t, _l, _g in _items:
        COUNTS["partial" if _g else "built"] += 1
for _label, _chips in PLATFORM:
    for _c, _st in _chips:
        COUNTS[_st] += 1

# (title, [(text, style)]); style: "" plain, "m" mono, "n" italic note
REF_APP = [
    (
        "Agent Console",
        [
            ("Next.js operator UI and BFF allowlist", ""),
            ("launch and observe agents; browse knowledge", ""),
            ("view plugins: maritime vessel reports", ""),
        ],
    ),
    (
        "Monitoring",
        [
            ("telemetry, errors, traces, fleet monitoring, run reporting", ""),
            ("/v1/telemetry · /v1/agent-traces · /v1/agent-monitoring", "m"),
            ("reads toolkit OpenTelemetry spans and open APIs", ""),
        ],
    ),
]
REF_ORCH = [
    (
        "Agent service",
        [
            ("define, release and deploy agents", ""),
            ("conversations, runs, tasks and wakes", ""),
            ("/v1/agents · /v1/agent-*", "m"),
            ("/v1/conversations · /v1/runs", "m"),
        ],
    ),
    (
        "Agent templates",
        [
            ("single-agent specs today", ""),
            ("model connections · /v1/inference-*", ""),
            ("agent-execution skill", ""),
            ("maritime agents, sweeps and missions", ""),
        ],
    ),
    (
        "NeMo agent runtime",
        [
            ("NeMo Platform controller", ""),
            ("collection and regional schedulers", ""),
            ("Fabric, DeepAgents and Relay runtime", ""),
            ("agent SDK and stdio MCP bridge", ""),
            ("Helix: not yet in this repo", "n"),
        ],
    ),
]
ORCH_NOTE = (
    "Replaceable: any agent harness or runtime that serves the agent service API and "
    "calls the agent APIs can take its place."
)
APP_NOTE = "replaceable by any application that uses the same two APIs"
CUS_APP = [
    (
        "Custom UI and workflows",
        [
            ("your own UI and job workflows", ""),
            ("calls the toolkit APIs and agent service API", ""),
            ("planned: sample client in CI", "n"),
        ],
    ),
    (
        "Custom monitoring",
        [
            ("your own telemetry, tracing and reporting", ""),
            ("reads toolkit OpenTelemetry spans and open APIs", ""),
            ("any observability stack", ""),
        ],
    ),
]
CUS_ORCH = [
    (
        "Agent service",
        [
            ("your service behind the agent service API", ""),
            ("launch, observe and converse with agents", ""),
            ("planned: agent service API as its own contract", "n"),
        ],
    ),
    (
        "Agents",
        [
            ("your agents and multi-agent workflows", ""),
            ("built with any framework", ""),
            ("use toolkit skills for geospatial work", ""),
        ],
    ),
    (
        "Agent runtime",
        [
            ("any agent harness or runtime", ""),
            ("calls toolkit MCP tools and skill resources", ""),
            ("REST /v1 with scoped credentials", ""),
        ],
    ),
]
CUS_ORCH_NOTE = (
    "Replaces the reference orchestration: serves the agent service API and calls the agent APIs."
)
CUS_APP_NOTE = "replaces the reference application · uses the same two APIs"

VARIANTS = {
    "reference": dict(
        F=REF_F,
        S=REF_S,
        D=REF_D,
        dash="10 6",
        tag="REPLACEABLE",
        app_label="REFERENCE APPLICATION",
        app_sub="reference/ · optional",
        app_note=APP_NOTE,
        app_boxes=REF_APP,
        orch_label="REFERENCE ORCHESTRATION",
        orch_sub="reference/ · optional",
        orch_boxes=REF_ORCH,
        orch_note=ORCH_NOTE,
        legend=(REF_F, REF_S, "4 3", "Reference (replaceable)"),
        title="GeoNeMo Toolkit target architecture",
        subtitle="Applications on top · toolkit and agent orchestration side by side, each "
        "with its own API to applications · agent APIs between them",
        desc="Applications sit on top: the optional reference application (Agent Console and "
        "monitoring), which any application can replace. Below it, the toolkit and agent "
        "orchestration sit side by side. Each offers its own API to applications: the toolkit "
        "APIs and the agent service API. Between them, the agent APIs (MCP tools, skill "
        "resources and REST) let any orchestration use the toolkit. The required toolkit "
        "provides geospatial knowledge, tools and skills, served by core; packs sit below it "
        "and plug in through the extension registry. Agent orchestration is the optional "
        "reference agent service, templates and NeMo runtime, which any agent harness can "
        "replace. Shading shows what exists in code today: built, partial or missing.",
    ),
    "custom": dict(
        F=CUS_F,
        S=CUS_S,
        D=CUS_D,
        dash=None,
        tag="CUSTOMER-OWNED",
        app_label="CUSTOM APPLICATION",
        app_sub="customer-owned",
        app_note=CUS_APP_NOTE,
        app_boxes=CUS_APP,
        orch_label="CUSTOM ORCHESTRATION",
        orch_sub="customer-owned",
        orch_boxes=CUS_ORCH,
        orch_note=CUS_ORCH_NOTE,
        legend=(CUS_F, CUS_S, None, "Customer-owned"),
        title="GeoNeMo Toolkit target architecture · custom deployment",
        subtitle="A custom application and custom agent orchestration on the same toolkit "
        "and agent APIs as the reference implementation",
        desc="Custom deployment. A custom application sits on top and uses the toolkit APIs and "
        "the agent service API. Below it, the toolkit and a custom agent orchestration sit side by "
        "side. The custom orchestration serves the agent service API and calls the agent APIs "
        "(MCP tools, skill resources and REST). The required toolkit provides geospatial "
        "knowledge, tools and skills, served by core; packs sit below it and plug in through "
        "the extension registry. Shading shows what exists in code today: built, partial or "
        "missing.",
    ),
}
PACKS = [
    (
        "Sentinel pack",
        "sensor",
        "CDSE acquisition, SAFE product and media adapters, sentinel2 encoder input and batch "
        "ingest.",
        ["Knowledge"],
    ),
    (
        "Maritime pack",
        "domain · requires sentinel",
        "Vessel detection tool family, S1/S2 detectors, Ship reports and maritime skills.",
        ["Tools", "Knowledge", "Skills"],
    ),
    (
        "Clay pack",
        "model",
        "The Clay encoder, configured today for toolkit embeddings; swappable by configuration.",
        ["Knowledge"],
    ),
    (
        "Nemotron pack",
        "model",
        "Nemotron VL text and image embeddings, an alternative encoder for toolkit retrieval.",
        ["Knowledge"],
    ),
]

# ---------------------------------------------------------------- fixed geometry
LX, RX = 30, 1570
TK_X, TK_W = LX, 1000
AB_W, GAP = 130, 14
AB_X = TK_X + TK_W + GAP
OR_X = AB_X + AB_W + GAP
OR_W = RX - OR_X

# applications band
AY = 100
HB_H = 88  # host box height
GRP_H = 26 + HB_H + 10
AG_Y = AY + 38
AH = AG_Y + GRP_H + 12 - AY
REF_W = (RX - LX) - 24

# API bars to applications
B1Y, BH = AY + AH + 34, 62
R1Y = B1Y + BH + 34  # row 1 top

# row 1: core (left) and orchestration (right)
COL_GAP = 10
COL_W = (TK_W - 20 - 2 * COL_GAP) / 3
B2, B3, BG = 42, 58, 6  # 2-line box, 3-line box, gap
COL_TOP = 80  # column header + description


def stack_h(items):
    return sum(B3 if g else B2 for _t, _l, g in items) + BG * (len(items) - 1)


def hbox_h(lines):
    return 42 + 17 * (len(lines) - 1) + 12


COL_NAT = COL_TOP + max(stack_h(items) for _n, _d, items in CORE) + 10
PH = 12 + 2 * 28
CORE_NAT = 64 + COL_NAT + 10 + PH + 10
OR_HEAD = 58
REF_GH = 47
NOTE_W = (RX - (TK_X + TK_W + GAP + AB_W + GAP)) - 24 - 24

# row 2: packs (left) and legend (right)
ROW_GAP = 32
PK_HEAD = 36
PK_COLS = 2
PK_ROWS = (len(PACKS) + PK_COLS - 1) // PK_COLS
PK_W = (TK_W - 24 - (PK_COLS - 1) * 12) / PK_COLS
PK_LINES = max(len(wrap(d, 12, PK_W - 24)) for _t, _k, d, _p in PACKS)
PK_BOX = 30 + 15 * PK_LINES + 36
PK_NAT = PK_HEAD + PK_ROWS * PK_BOX + (PK_ROWS - 1) * 12 + 12
LEG_NAT = 34 + 5 * 21 + 10
R2H = max(PK_NAT, LEG_NAT)

DEFS = [
    "  <defs>",
    '    <marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="8" '
    'markerHeight="8" orient="auto-start-reverse">',
    '      <path d="M0,0 L10,5 L0,10 z" fill="#222"/>',
    "    </marker>",
    '    <pattern id="hatch" width="9" height="9" patternUnits="userSpaceOnUse" '
    'patternTransform="rotate(45)">',
    '      <rect width="9" height="9" fill="#ffffff"/>',
    '      <rect width="4" height="9" fill="#c3dbf5"/>',
    "    </pattern>",
    "    <style>",
    '      text { font-family: Inter, "Segoe UI", "Helvetica Neue", Arial, sans-serif; '
    "fill: #1a1a1a; }",
    "      .h1 { font-size: 34px; font-weight: 800; }",
    "      .h2 { font-size: 18px; fill: #333; }",
    "      .lh { font-size: 17px; font-weight: 800; letter-spacing: 0.6px; }",
    "      .colh { font-size: 21px; font-weight: 800; letter-spacing: 0.3px; }",
    "      .cap { font-size: 15px; font-weight: 800; fill: #fff; letter-spacing: 0.4px; }",
    "      .capd { font-size: 12.5px; fill: #1d3d63; }",
    "      .bt { font-size: 14px; font-weight: 700; }",
    "      .bs { font-size: 12px; fill: #333; }",
    "      .bg { font-size: 12px; fill: #9a3412; font-weight: 700; }",
    "      .ht { font-size: 15.5px; font-weight: 700; }",
    "      .hs { font-size: 13px; fill: #333; }",
    "      .hm { font-size: 12px; fill: #2f5130; }",
    "      .hn { font-size: 13px; fill: #55606b; font-style: italic; }",
    "      .gl { font-size: 12px; font-weight: 800; letter-spacing: 0.5px; }",
    '      .mono { font-family: "SFMono-Regular", Menlo, Consolas, "Liberation Mono", monospace; }',
    "      .pill { font-size: 13px; font-weight: 700; }",
    "      .tsub { font-size: 11.5px; fill: #55606b; }",
    "      .chip { font-size: 12px; font-weight: 700; fill: #1d4f86; }",
    "      .pc { font-size: 12.5px; fill: #1a1a1a; }",
    "      .ab { font-size: 12.5px; fill: #333; }",
    "      .legend { font-size: 13px; fill: #333; }",
    "      .flow { stroke: #222; stroke-width: 2; fill: none; }",
    "    </style>",
    "  </defs>",
]


def host_box(bx, by, bw, bh, stroke, title, lines):
    rect(bx, by, bw, bh, "#fff", stroke, 1.6, 8)
    fit(title, 15.5, "bold", bw - 26, "host title")
    text(bx + 13, by + 22, title, "ht")
    for j, (line, style) in enumerate(lines):
        y = by + 41 + j * 17
        if y > by + bh - 6:
            _errors.append(f"host box too short: {title}")
        if style == "m":
            fit(line, 12, "mono", bw - 26, "host mono")
            text(bx + 13, y, line, "hm mono")
        else:
            fit(line, 13, "sans", bw - 26, "host line")
            text(bx + 13, y, line, "hn" if style == "n" else "hs")


def group(x, y, w, h, f, s, d, dash, label, sub, sub_below=False):
    rect(x, y, w, h, f, s, 2, 10, dash)
    text(x + 12, y + 18, label, "gl", None, f"fill:{d}")
    if sub_below:
        text(x + 12, y + 33, sub, "tsub")
    else:
        sx = x + 12 + tw(label, 12, "bold", 0.5) + 10
        fit(sub, 11.5, "sans", x + w - 12 - sx, "group sub")
        text(sx, y + 18, sub, "tsub")


def tag_w(v):
    return tw(v["tag"], 10.5, "bold", 0.6) + 14


def tag_box(v, x, y):
    w = tag_w(v)
    rect(x, y, w, 17, "#fff", v["S"], 1.3, 8)
    text(
        x + w / 2,
        y + 12.5,
        v["tag"],
        None,
        "middle",
        f"font-size:10.5px;font-weight:800;letter-spacing:0.6px;fill:{v['D']}",
    )
    return w


def badge(v, right, y, note):
    """Right-aligned tag with a short note, ending at x=right."""
    nw = tw(note, 11.5)
    text(right, y + 12, note, "tsub", "end", "font-style:italic")
    bx = right - nw - 8 - tag_w(v)
    tag_box(v, bx, y)
    return bx


def api_bar(x, y, w, title, line, size=19):
    rect(x, y, w, BH, CON_F, CON_S, 2.6, 12)
    cx = x + w / 2
    fit("contracts/ · " + title, size, "bold", w - 20, "bar title")
    add(
        f'  <text x="{cx:g}" y="{y + 27}" text-anchor="middle" '
        f'style="font-size:{size}px;font-weight:800">'
        f'<tspan class="mono" style="font-size:{size - 2}px">contracts/</tspan>  ·  '
        f"{escape(title)}</text>"
    )
    fit(line, 13.5, "sans", w - 24, "bar line")
    text(cx, y + 49, line, None, "middle", "font-size:13.5px;fill:#333")


def swatch(x, y, f, s, dash, label):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    add(
        f'  <rect x="{x:g}" y="{y:g}" width="18" height="15" rx="3" fill="{f}" '
        f'stroke="{s}" stroke-width="1.8"{d}/>'
    )
    text(x + 26, y + 12.5, label, "legend")


def ab_block(lines, mid):
    acx = AB_X + AB_W / 2
    y = mid - (len(lines) * 18) / 2 + 13
    for t in lines:
        if t:
            fit(t, 12.5, "sans", AB_W - 14, "agent API item")
            text(acx, y, t, "ab", "middle")
        y += 18


def render(mode: str, recolor: dict[str, str] | None = None) -> str:
    """Return the concept SVG for the "reference" or "custom" variant.

    ``recolor`` maps text of the SVG to its replacement (a colour or a font stack). The
    default draws the design sheets' palette; the documentation site passes its own.
    """
    v = VARIANTS[mode]
    _out.clear()
    _errors.clear()

    note_lines = wrap(v["orch_note"], 12.5, NOTE_W)
    note_h = 10 + 16 * len(note_lines)
    ref_nat = (
        OR_HEAD
        + REF_GH
        + sum(hbox_h(lines) for _t, lines in v["orch_boxes"])
        + 10 * (len(v["orch_boxes"]) - 1)
        + note_h
        + 12
        + 12
    )
    r1h = max(CORE_NAT, ref_nat)
    col_h = COL_NAT + (r1h - CORE_NAT)  # stretch core columns if orchestration is taller
    r2y = R1Y + r1h + ROW_GAP
    h = r2y + R2H + 24

    # ------------------------------------------------------------ document
    add(
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {h}" width="{W}" '
        f'height="{h}" role="img" aria-labelledby="title desc">'
    )
    add(f'  <title id="title">{escape(v["title"])}</title>')
    add(f'  <desc id="desc">{escape(v["desc"])}</desc>')
    add("\n".join(DEFS))
    rect(0, 0, W, h, "#ffffff", "none", 0, 0)
    text(30, 52, v["title"], "h1")
    text(30, 82, v["subtitle"], "h2")

    # ------------------------------------------------------------ applications
    rect(LX, AY, RX - LX, AH, APP_F, APP_S, 2.4, 14)
    text(LX + 16, AY + 25, "APPLICATIONS", "lh", None, "fill:#33475b")
    hx = LX + 16 + tw("APPLICATIONS", 17, "bold", 0.6) + 12
    text(hx, AY + 25, "the surfaces that do a job", None, None, "font-size:12.5px;fill:#44505c")
    group(
        LX + 12,
        AG_Y,
        REF_W,
        GRP_H,
        v["F"],
        v["S"],
        v["D"],
        v["dash"],
        v["app_label"],
        v["app_sub"],
    )
    badge(v, LX + 12 + REF_W - 12, AG_Y + 6, v["app_note"])
    bw = (REF_W - 24 - 12) / 2
    for i, (t, lines) in enumerate(v["app_boxes"]):
        host_box(LX + 24 + i * (bw + 12), AG_Y + 26, bw, HB_H, v["S"], t, lines)

    tk_mid = TK_X + TK_W / 2
    or_mid = OR_X + OR_W / 2
    arrow(tk_mid, AY + AH + 2, tk_mid, B1Y - 2)
    arrow(or_mid, AY + AH + 2, or_mid, B1Y - 2)

    # ------------------------------------------------------------ API bars to applications
    api_bar(
        TK_X,
        B1Y,
        TK_W,
        "TOOLKIT APIs",
        "REST /v1: catalog, layers, media, retrieval, GKB, tool runs · event feeds · "
        "OpenTelemetry spans",
    )
    api_bar(OR_X, B1Y, OR_W, "AGENT SERVICE API", "launch, observe and converse with agents", 16)
    arrow(tk_mid, R1Y - 2, tk_mid, B1Y + BH + 2)
    arrow(or_mid, R1Y - 2, or_mid, B1Y + BH + 2)

    # ------------------------------------------------------------ row 1, left: the toolkit
    rect(TK_X, R1Y, TK_W, r1h, CORE_F, CORE_S, 2.8, 14)
    text(TK_X + 16, R1Y + 29, "GEONEMO TOOLKIT", "colh", None, f"fill:{CORE_D}")
    add(
        f'  <text x="{TK_X + 16}" y="{R1Y + 50}" '
        f'style="font-size:13px;font-weight:700;fill:{CORE_D}">'
        "REQUIRED · names no sensor, domain or model</text>"
    )
    col_y = R1Y + 64
    for i, (name, desc, items) in enumerate(CORE):
        x = TK_X + 10 + i * (COL_W + COL_GAP)
        rect(x, col_y, COL_W, col_h, "#f7fbff", CORE_S, 1.5, 10)
        add(
            f'  <path d="M{x:g},{col_y + 28} V{col_y + 10} a10,10 0 0 1 10,-10 '
            f'H{x + COL_W - 10:g} a10,10 0 0 1 10,10 V{col_y + 28} Z" fill="{CORE_S}"/>'
        )
        head = f"{i + 1}  {name}"
        fit(head, 15, "bold", COL_W - 24, "column head")
        text(x + 12, col_y + 20, head, "cap")
        dl = wrap(desc, 12.5, COL_W - 24)
        if len(dl) > 2:
            _errors.append(f"column description over two lines: {name}")
        for j, line in enumerate(dl):
            text(x + 12, col_y + 46 + j * 16, line, "capd")
        by = col_y + COL_TOP
        for title, line, gap_text in items:
            bh = B3 if gap_text else B2
            st = "partial" if gap_text else "built"
            rect(x + 8, by, COL_W - 16, bh, STATE_FILL[st], "#2b2b2b", 1.3, 7, STATE_DASH[st])
            inner = COL_W - 16 - 20
            fit(title, 14, "bold", inner, "box title")
            fit(line, 12, "sans", inner, "box line")
            text(x + 18, by + 17, title, "bt")
            text(x + 18, by + 33, line, "bs")
            if gap_text:
                fit(gap_text, 12, "bold", inner, "box gap")
                text(x + 18, by + 49, gap_text, "bg")
            by += bh + BG

    py = col_y + col_h + 10
    rect(TK_X + 10, py, TK_W - 20, PH, "#fff", CORE_S, 1.8, 10)
    text(
        TK_X + 24,
        py + 27,
        "CORE",
        None,
        None,
        f"font-size:13.5px;font-weight:800;fill:{CORE_D};letter-spacing:0.4px",
    )
    text(TK_X + 24, py + 45, "serving code", "tsub")
    sep = TK_X + 160
    add(
        f'  <line x1="{sep}" y1="{py + 10}" x2="{sep}" y2="{py + PH - 10}" '
        f'stroke="{CORE_S}" stroke-width="1.3"/>'
    )
    for j, (label, chips) in enumerate(PLATFORM):
        cx = sep + 14
        cy = py + 9 + j * 28
        if label != "services":
            text(cx, cy + 16, label, None, None, f"font-size:12.5px;font-weight:700;fill:{CORE_D}")
            cx += tw(label, 12.5, "bold") + 10
        for chip, st in chips:
            w = tw(chip, 12.5) + 16
            rect(cx, cy, w, 23, STATE_FILL[st], "#2b2b2b", 1.2, 6, STATE_DASH[st])
            text(cx + w / 2, cy + 16, chip, "pc", "middle")
            cx += w + 6
        if cx > TK_X + TK_W - 14:
            _errors.append(f"platform row {j} overflows ({cx:.0f})")

    # ------------------------------------------------------------ row 2, left: packs
    arrow(tk_mid, r2y - 2, tk_mid, R1Y + r1h + 2)
    rect(TK_X, r2y, TK_W, R2H, PACK_F, PACK_S, 2.4, 14, "10 6")
    text(TK_X + 16, r2y + 25, "PACKS", "lh", None, f"fill:{PACK_D}")
    px_ = TK_X + 16 + tw("PACKS", 17, "bold", 0.6) + 12
    text(px_, r2y + 25, "packs/", "mono", None, "font-size:13px;fill:#2d5b52")
    px_ += tw("packs/", 13, "mono") + 12
    text(
        px_,
        r2y + 25,
        "optional · built",
        None,
        None,
        f"font-size:12.5px;font-weight:700;fill:{PACK_D}",
    )
    pk_h = PK_BOX
    for i, (title, kind, desc, plugs) in enumerate(PACKS):
        x = TK_X + 12 + (i % PK_COLS) * (PK_W + 12)
        y = r2y + PK_HEAD + (i // PK_COLS) * (PK_BOX + 12)
        rect(x, y, PK_W, pk_h, "#d3efe8", PACK_S, 1.6, 8)
        text(x + 12, y + 20, title, "bt", None, f"fill:{PACK_D}")
        fit(kind, 11.5, "sans", PK_W - 30 - tw(title, 14, "bold"), "pack kind")
        text(x + 12 + tw(title, 14, "bold") + 8, y + 20, kind, "tsub")
        for j, line in enumerate(wrap(desc, 12, PK_W - 24)):
            text(x + 12, y + 38 + j * 15, line, None, None, "font-size:12px;fill:#333")
        cx, cy = x + 12, y + pk_h - 27
        text(cx, cy + 14, "plugs into:", "tsub")
        cx += tw("plugs into:", 11.5) + 8
        for p in plugs:
            cw = tw(p, 12, "bold") + 16
            rect(cx, cy, cw, 19, CORE_F, CORE_S, 1.2, 9)
            text(cx + cw / 2, cy + 14, p, "chip", "middle")
            cx += cw + 6
        if cx > x + PK_W - 6:
            _errors.append(f"pack chips overflow: {title}")

    # ------------------------------------------------------------ right: agent orchestration
    oy0, oy1 = R1Y, R1Y + r1h
    rect(OR_X, oy0, OR_W, oy1 - oy0, ORC_F, ORC_S, 2.4, 14)
    fit("AGENT ORCHESTRATION", 18, "bold", OR_W - 28, "orchestration head")
    text(
        OR_X + 14,
        oy0 + 28,
        "AGENT ORCHESTRATION",
        None,
        None,
        f"font-size:18px;font-weight:800;letter-spacing:0.4px;fill:{ORC_D}",
    )
    text(
        OR_X + 14,
        oy0 + 47,
        "where agents run · chosen by configuration",
        None,
        None,
        "font-size:12.5px;fill:#44505c",
    )
    gx, gw = OR_X + 12, OR_W - 24
    ref_y = oy0 + OR_HEAD
    ref_h = oy1 - 12 - ref_y
    group(
        gx,
        ref_y,
        gw,
        ref_h,
        v["F"],
        v["S"],
        v["D"],
        v["dash"],
        v["orch_label"],
        v["orch_sub"],
        sub_below=True,
    )
    tag_box(v, gx + gw - 12 - tag_w(v), ref_y + 21)
    nat = [hbox_h(lines) for _t, lines in v["orch_boxes"]]
    extra = (ref_h - REF_GH - 12 - note_h - 10 * (len(nat) - 1) - sum(nat)) / len(nat)
    by = ref_y + REF_GH
    for (t, lines), nh in zip(v["orch_boxes"], nat, strict=True):
        host_box(gx + 12, by, gw - 24, nh + extra, v["S"], t, lines)
        by += nh + extra + 10
    for j, line in enumerate(note_lines):
        text(
            gx + 12,
            by + 6 + j * 16,
            line,
            None,
            None,
            f"font-size:12.5px;font-style:italic;fill:{v['D']}",
        )

    # ------------------------------------------------------------ row 2, right: legend
    lg_x, lg_w = OR_X, OR_W
    rect(lg_x, r2y, lg_w, R2H, "#ffffff", "#9aa3ad", 1.4, 12)
    text(lg_x + 14, r2y + 22, "LEGEND", "gl", None, "fill:#44505c")
    c1, c2 = lg_x + 14, lg_x + 14 + 196
    rows = [
        (CORE_F, CORE_S, None, "Toolkit (required)"),
        (PACK_F, PACK_S, "4 3", "Pack (optional)"),
        v["legend"],
        (CON_F, CON_S, None, "Open APIs"),
    ]
    for k, (f, s_, dash, label) in enumerate(rows):
        swatch(c1, r2y + 34 + k * 21, f, s_, dash, label)
    ay_ = r2y + 34 + 4 * 21 + 8
    add(
        f'  <line class="flow" x1="{c1:g}" y1="{ay_:g}" x2="{c1 + 34:g}" y2="{ay_:g}" '
        'marker-end="url(#arrow)"/>'
    )
    text(c1 + 42, ay_ + 4.5, "Depends on", "legend")
    text(c2, r2y + 46, "Code today:", "legend", None, "font-weight:700")
    for k, st in enumerate(("built", "partial", "missing")):
        swatch(
            c2, r2y + 55 + k * 21, STATE_FILL[st], "#2b2b2b", STATE_DASH[st], f"{st} {COUNTS[st]}"
        )
    if c1 + 26 + tw(v["legend"][3], 13) > c2 - 8:
        _errors.append("legend columns collide")

    # ------------------------------------------------------------ between: agent APIs
    rect(AB_X, R1Y, AB_W, r2y + R2H - R1Y, CON_F, CON_S, 2.6, 12)
    acx = AB_X + AB_W / 2
    text(acx, R1Y + 24, "contracts/", "mono", "middle", "font-size:12.5px")
    text(acx, R1Y + 44, "AGENT APIs", None, "middle", "font-size:15px;font-weight:800")
    fit("AGENT APIs", 15, "bold", AB_W - 12, "agent API title")
    row1_mid = R1Y + r1h / 2
    row2_mid = r2y + R2H / 2
    ab_block(
        [
            "MCP tools",
            "HTTP + stdio",
            "",
            "MCP skill",
            "resources",
            "",
            "OCI skills",
            "",
            "REST /v1",
            "",
            "scoped",
            "credentials",
        ],
        row1_mid + 20,
    )
    ab_block(["packs add", "tools and skills", "through the", "same APIs"], row2_mid)
    y_core = row1_mid - 60
    arrow(TK_X + TK_W + 2, y_core, AB_X - 2, y_core)
    arrow(OR_X - 2, y_core, AB_X + AB_W + 2, y_core)
    arrow(TK_X + TK_W + 2, row2_mid, AB_X - 2, row2_mid)

    add("</svg>")
    if _errors:
        raise ValueError(f"{mode} concept diagram:\n" + "\n".join(_errors))
    svg = "\n".join(_out) + "\n"
    if recolor:
        keys = sorted(recolor, key=len, reverse=True)
        svg = re.sub("|".join(map(re.escape, keys)), lambda m: recolor[m.group(0)], svg)
    return svg


def main() -> int:
    if not DESIGN.is_dir():
        # A public copy leaves out the maintainers' design folder, where these sheets live.
        print(f"{DESIGN.relative_to(ROOT)} is not in this copy; no concept sheets to draw")
        return 0
    for name, mode in OUTPUTS.items():
        path = DESIGN / name
        path.write_text(render(mode))
        print(f"wrote {path.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
