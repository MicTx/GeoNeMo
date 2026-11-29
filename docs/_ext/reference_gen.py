# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generators for the reference pages: Markdown (MyST) text from the repository's contracts.

Each ``*_pages`` function returns ``{path relative to the output folder: text}``. Nothing
here imports Sphinx or the server, so the repository tests can use it without either:
the server's commands and settings come from the committed snapshots written by
``ci/docs_snapshots.py``, and the client's command line is captured by running it.

PyYAML is needed only for the Compose page.
"""

from __future__ import annotations

import ast
import http
import importlib.util
import json
import os
import re
import subprocess
import sys
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]

OPENAPI_FILES = (
    "contracts/openapi/core-v1.json",
    "contracts/openapi/agent-service-v1.json",
    "packs/maritime/openapi/maritime-v1.json",
    "packs/sentinel/openapi/sentinel-v1.json",
    "reference/application/monitoring/openapi/monitoring-v1.json",
)
MCP_TOOLS = "contracts/mcp/tools-v1.json"
BRIDGE_TOOLS = "reference/orchestration/nemo/contracts/bridge-tools-v1.json"
SNAPSHOT_GLOBS = (
    "core/snapshots/*-v1.json",
    "packs/*/snapshots/*-v1.json",
    "reference/*/*/snapshots/*-v1.json",
)
METHODS = ("get", "put", "post", "delete", "patch", "options", "head", "trace")
# First match wins, as TOOL_TIER in the design diagrams' build script (docs/diagrams/build.py).
TOOL_TIER = (
    ("vessel_detection_", "pack"),
    ("sentinel_", "pack"),
    ("agent_task_", "reforch"),
    ("catalog_", "toolkit"),
    ("collection_layer", "toolkit"),
    ("gkb_", "toolkit"),
    ("ontology_", "toolkit"),
    ("retrieval_", "toolkit"),
)
TIER_TITLES = {
    "toolkit": "Toolkit tools",
    "pack": "Pack tools",
    "reforch": "Reference orchestration tools",
    "other": "Other tools",
}
PER_DEPLOYMENT = "(set per deployment)"


# ------------------------------------------------------------------ text helpers


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-") or "x"


def prose(text: str | None) -> str:
    """Markdown-safe text: paragraphs kept, lines joined, no headings or raw markup."""
    if not text:
        return ""
    paragraphs = []
    for block in re.split(r"\n\s*\n", text.strip()):
        lines = [line.strip().lstrip("#").strip() for line in block.splitlines()]
        paragraphs.append(" ".join(line for line in lines if line))
    return "\n\n".join(p.replace("<", "\\<") for p in paragraphs if p)


def cell(text: object) -> str:
    """Text for a table cell: one line, pipes escaped."""
    return prose(str(text)).replace("\n\n", " ").replace("|", "\\|") if text else ""


def code(text: object) -> str:
    """Inline code that cannot end early on a backtick."""
    return "`" + str(text).replace("`", "'") + "`"


def table(header: list[str], rows: Iterable[Iterable[object]]) -> str:
    rows = [list(row) for row in rows]
    if not rows:
        return ""
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines) + "\n"


def page(title: str, *blocks: str, label: str | None = None) -> str:
    head = f"({label})=\n" if label else ""
    body = "\n".join(block.rstrip() + "\n" for block in blocks if block and block.strip())
    return f"{head}# {title}\n\n{body}"


# ------------------------------------------------------------------ JSON Schema types


def schema_label(name: str) -> str:
    return "schema-" + slug(name)


def ref_name(ref: str) -> str:
    return ref.rsplit("/", 1)[-1]


def link_ref(ref: str) -> str:
    """A link to a schema on the REST schemas page."""
    name = ref_name(ref)
    return f"{{ref}}`{name} <{schema_label(name)}>`"


def plain_ref(ref: str) -> str:
    return code(ref_name(ref))


def type_str(schema: Any, ref: Callable[[str], str] = link_ref) -> str:
    """A short description of a JSON Schema (OpenAPI 3.1), without pipes."""
    if schema is True or schema == {} or schema is None:
        return "any"
    if not isinstance(schema, dict):
        return "any"
    if "$ref" in schema:
        return ref(schema["$ref"])
    if "const" in schema:
        return code(json.dumps(schema["const"]))
    if "enum" in schema:
        return "one of " + ", ".join(code(json.dumps(v)) for v in schema["enum"])
    for key, joiner in (("anyOf", " or "), ("oneOf", " or "), ("allOf", " and ")):
        if key in schema:
            return joiner.join(type_str(item, ref) for item in schema[key])
    kind = schema.get("type")
    if isinstance(kind, list):
        return " or ".join(
            type_str({**schema, "type": item}, ref) if item != "null" else "null" for item in kind
        )
    if kind == "null":
        return "null"
    if kind == "array":
        items = schema.get("items")
        return "array of " + type_str(items, ref) if items else "array"
    if kind == "object":
        extra = schema.get("additionalProperties")
        if isinstance(extra, dict):
            return "map of " + type_str(extra, ref)
        return "object"
    if kind:
        fmt = schema.get("format")
        return f"{kind} ({fmt})" if fmt else str(kind)
    return "any"


def constraints(schema: Any) -> str:
    if not isinstance(schema, dict):
        return ""
    names = (
        "minimum",
        "maximum",
        "exclusiveMinimum",
        "exclusiveMaximum",
        "minLength",
        "maxLength",
        "pattern",
        "minItems",
        "maxItems",
    )
    return ", ".join(f"{name} {code(schema[name])}" for name in names if name in schema)


def default_str(schema: Any) -> str:
    if isinstance(schema, dict) and "default" in schema:
        return code(json.dumps(schema["default"]))
    return ""


def field_rows(
    schema: dict, ref: Callable[[str], str] = link_ref
) -> list[tuple[str, str, str, str, str]]:
    """(name, type, required, default, description) for each property of an object schema."""
    required = set(schema.get("required", ()))
    rows = []
    for name, prop in (schema.get("properties") or {}).items():
        extra = constraints(prop)
        description = cell(prop.get("description") if isinstance(prop, dict) else "")
        if extra:
            description = f"{description} ({extra})" if description else extra
        rows.append(
            (
                code(name),
                type_str(prop, ref).replace("|", "\\|"),
                "yes" if name in required else "",
                default_str(prop).replace("|", "\\|"),
                description,
            )
        )
    return rows


FIELD_HEADER = ["Field", "Type", "Required", "Default", "Description"]


# ------------------------------------------------------------------ REST


def _security_text(security: list | None, schemes: dict) -> str:
    if security is None:
        return ""
    if not security:
        return "none"
    names = []
    for requirement in security:
        for name, scopes in requirement.items():
            scheme = schemes.get(name, {})
            if scheme.get("type") == "http":
                label = f"{scheme.get('scheme', 'http')} token"
            elif scheme.get("type") == "apiKey" and scheme.get("in") == "cookie":
                label = "console session cookie"
            else:
                label = name
            names.append(label + (f" (scopes: {', '.join(scopes)})" if scopes else ""))
    return " or ".join(names)


EXAMPLE_HOST = "https://geonemo.example.com"


def _status_meaning(status: str, description: str | None) -> str:
    """The response description, or the HTTP reason phrase for FastAPI's default text."""
    if description and description != "Successful Response":
        return description
    try:
        return http.HTTPStatus(int(status)).phrase
    except ValueError:
        return description or ""


def curl_example(path: str, method: str, op: dict, secured: bool) -> str:
    """A ``curl`` command for one operation; path parameters become ``<name>`` placeholders."""
    url = EXAMPLE_HOST + re.sub(r"\{([^}]+)\}", r"<\1>", path)
    parts = [f'curl -X {method.upper()} "{url}"']
    if secured:
        parts.append('-H "Authorization: Bearer $TOKEN"')
    for parameter in op.get("parameters") or []:
        if parameter.get("in") == "header" and parameter.get("required"):
            name = parameter["name"]
            parts.append(f'-H "{name}: <{name.lower()}>"')
    content = (op.get("requestBody") or {}).get("content") or {}
    if "application/json" in content:
        parts.append('-H "Content-Type: application/json"')
        parts.append("-d @body.json")
    elif content:
        kind = next(iter(content))
        parts.append(f'-H "Content-Type: {kind}"')
        parts.append("--data-binary @body")
    return "```bash\n" + " \\\n  ".join(parts) + "\n```\n"


def _operation_block(path: str, method: str, op: dict, document: dict) -> str:
    schemes = document.get("components", {}).get("securitySchemes", {})
    security = op.get("security", document.get("security"))
    lines = [f"## {code(method.upper() + ' ' + path)}\n"]
    if op.get("summary"):
        lines.append(f"**{prose(op['summary'])}**\n")
    if op.get("description"):
        lines.append(prose(op["description"]) + "\n")
    facts = [f"- Operation: {code(op.get('operationId', ''))}"]
    access = _security_text(security, schemes)
    if access:
        facts.append(f"- Access: {access}")
    lines.append("\n".join(facts) + "\n")
    lines.append(curl_example(path, method, op, bool(security)))
    parameters = op.get("parameters") or []
    if parameters:
        lines.append("Parameters\n")
        lines.append(
            table(
                ["Name", "In", "Type", "Required", "Description"],
                (
                    (
                        code(p.get("name", "")),
                        p.get("in", ""),
                        type_str(p.get("schema"), link_ref).replace("|", "\\|"),
                        "yes" if p.get("required") else "",
                        cell(p.get("description")),
                    )
                    for p in parameters
                ),
            )
        )
    body = op.get("requestBody")
    if body:
        content = body.get("content", {})
        rows = [
            (
                code(kind),
                type_str(media.get("schema"), link_ref),
                "yes" if body.get("required") else "",
            )
            for kind, media in content.items()
        ]
        lines.append("Request body\n")
        lines.append(table(["Content type", "Schema", "Required"], rows))
    responses = op.get("responses") or {}
    rows = []
    for status, response in responses.items():
        schemas = [
            type_str(media.get("schema"), link_ref)
            for media in (response.get("content") or {}).values()
            if media.get("schema")
        ]
        rows.append(
            (
                code(status),
                cell(_status_meaning(status, response.get("description"))),
                "; ".join(schemas),
            )
        )
    if rows:
        lines.append("Responses\n")
        lines.append(table(["Status", "Meaning", "Body"], rows))
    return "\n".join(lines)


def load_openapi(root: Path = ROOT) -> list[tuple[str, dict]]:
    """(path, document) of each contract file that is present."""
    return [(name, read_json(root / name)) for name in OPENAPI_FILES if (root / name).is_file()]


def tag_title(tag: str) -> str:
    return tag.replace("-", " ").capitalize()


def rest_pages(root: Path = ROOT) -> dict[str, str]:
    """One page per OpenAPI tag, a page of every schema, and the index."""
    documents = load_openapi(root)
    by_tag: dict[str, list[tuple[str, str, dict, dict]]] = {}
    owners: dict[str, str] = {}
    schemas: dict[str, dict] = {}
    for _, document in documents:
        title = document["info"]["title"]
        schemas.update(document.get("components", {}).get("schemas", {}))
        for path, item in document["paths"].items():
            for method in METHODS:
                if method not in item:
                    continue
                operation = item[method]
                for tag in operation.get("tags") or ["untagged"]:
                    by_tag.setdefault(tag, []).append((path, method, operation, document))
                    owners.setdefault(tag, title)
    pages: dict[str, str] = {}
    index_rows = []
    for tag in sorted(by_tag):
        entries = sorted(by_tag[tag], key=lambda e: (e[0], METHODS.index(e[1])))
        title = {d["info"]["title"] for *_, d in entries}
        summary = table(
            ["Method", "Path", "Summary"],
            ((code(m.upper()), code(p), cell(o.get("summary"))) for p, m, o, _ in entries),
        )
        pages[f"rest/{slug(tag)}.md"] = page(
            f"{tag_title(tag)} API",
            f"Served by: {', '.join(sorted(title))}. Schemas are on the "
            "{ref}`schemas page <rest-schemas>`.\n",
            summary,
            *(_operation_block(p, m, o, d) for p, m, o, d in entries),
        )
        index_rows.append(
            (
                f"{{doc}}`{tag_title(tag)} <{slug(tag)}>`",
                ", ".join(sorted(title)),
                len(entries),
            )
        )
    pages.update(_schema_pages(schemas))
    toc = "\n".join(
        ["```{toctree}", ":maxdepth: 1", ":hidden:", "", "schemas"]
        + [slug(tag) for tag in sorted(by_tag)]
        + ["```"]
    )
    pages["rest/index.md"] = page(
        "REST API",
        "One page per API tag, generated from the contract files of the toolkit and of each "
        "optional part that is present. Authentication is by bearer token or console "
        "session cookie unless an operation says otherwise.\n",
        table(["Tag", "Served by", "Operations"], index_rows),
        "{ref}`All schemas <rest-schemas>`\n",
        toc,
    )
    return pages


SCHEMAS_PER_PAGE = 30


def _schema_block(name: str, schema: dict) -> str:
    lines = [f"({schema_label(name)})=", f"## {name}\n"]
    if schema.get("description"):
        lines.append(prose(schema["description"]) + "\n")
    if schema.get("properties"):
        lines.append(table(FIELD_HEADER, field_rows(schema)))
    else:
        lines.append(f"Type: {type_str(schema)}\n")
    return "\n".join(lines)


def _first_sentence(schema: dict) -> str:
    text = " ".join(str(schema.get("description") or "").split())
    return cell(text.split(". ")[0].rstrip("."))


def _schema_chunks(names: list[str]) -> list[list[str]]:
    return [names[i : i + SCHEMAS_PER_PAGE] for i in range(0, len(names), SCHEMAS_PER_PAGE)]


def _schema_pages(schemas: dict[str, dict]) -> dict[str, str]:
    """The REST schemas, a few dozen per page in name order, and an index page.

    Each schema keeps its ``schema-<name>`` label, so a link resolves on whichever page
    holds the schema.
    """
    names = sorted(schemas)
    pages: dict[str, str] = {}
    entries, rows = [], []
    for number, chunk in enumerate(_schema_chunks(names), start=1):
        stem = f"schemas/{number:02d}"
        title = f"REST schemas {chunk[0]} to {chunk[-1]}"
        pages[f"rest/{stem}.md"] = page(
            title,
            "Request and response bodies of the REST API.\n",
            *(_schema_block(name, schemas[name]) for name in chunk),
        )
        entries.append(f"{title} <{stem}>")
        rows.extend(
            (f"{{ref}}`{name} <{schema_label(name)}>`", _first_sentence(schemas[name]))
            for name in chunk
        )
    toc = "\n".join(["```{toctree}", ":maxdepth: 1", "", *entries, "```"])
    pages["rest/schemas.md"] = page(
        "REST schemas",
        "Request and response bodies of the REST API, a few dozen per page in name order. "
        "Each operation page links to the schemas it uses.\n",
        toc,
        table(["Schema", "Description"], rows),
        label="rest-schemas",
    )
    return pages


# ------------------------------------------------------------------ MCP


def tool_tier(name: str) -> str:
    for prefix, tier in TOOL_TIER:
        if name.startswith(prefix):
            return tier
    return "other"


def _tool_block(name: str, schema: dict, level: str = "###", description: str | None = None) -> str:
    lines = [f"{level} {code(name)}\n"]
    description = description or schema.get("description")
    if description:
        lines.append(prose(description) + "\n")
    rows = field_rows(schema, plain_ref)
    lines.append(table(FIELD_HEADER, rows) if rows else "No arguments.\n")
    return "\n".join(lines)


def mcp_pages(root: Path = ROOT) -> dict[str, str]:
    path = root / MCP_TOOLS
    if not path.is_file():
        return {}
    document = read_json(path)
    tools: dict[str, dict] = document["tools"]
    described: dict[str, str] = {}
    resource_text: dict[str, str] = {}
    for snapshot in load_snapshots(root):
        mcp = snapshot.get("mcp") or {}
        described.update(mcp.get("tools", {}))
        resource_text.update(mcp.get("resources", {}))
        resource_text.update(mcp.get("resource_templates", {}))
    tiers: dict[str, list[str]] = {}
    for name in sorted(tools):
        tiers.setdefault(tool_tier(name), []).append(name)
    summary = table(
        ["Tool", "Group", "Required arguments"],
        (
            (
                code(name),
                TIER_TITLES[tool_tier(name)],
                ", ".join(code(r) for r in tools[name].get("required", ())),
            )
            for name in sorted(tools)
        ),
    )
    sections = []
    for tier in ("toolkit", "pack", "reforch", "other"):
        if tier in tiers:
            sections.append(f"## {TIER_TITLES[tier]}\n")
            sections.extend(
                _tool_block(name, tools[name], description=described.get(name))
                for name in tiers[tier]
            )
    resources = table(
        ["Resource", "Description"],
        ((code(r), cell(resource_text.get(r))) for r in document.get("resources", ())),
    )
    templates = table(
        ["Resource template", "Description"],
        ((code(r), cell(resource_text.get(r))) for r in document.get("resource_templates", ())),
    )
    text = page(
        "MCP tools",
        "The tools and resources of the GeoNeMo MCP server."
        + (
            " The agent bridge has its own catalog: {doc}`bridge-tools`.\n"
            if (root / BRIDGE_TOOLS).is_file()
            else "\n"
        ),
        summary,
        *sections,
        "## Resources\n",
        resources,
        "## Resource templates\n",
        templates,
    )
    pages = {"mcp-tools.md": text}
    bridge = root / BRIDGE_TOOLS
    if bridge.is_file():
        pages["bridge-tools.md"] = _bridge_page(read_json(bridge))
    return pages


def _bridge_page(document: dict) -> str:
    blocks = []
    for role in sorted(document["roles"]):
        blocks.append(f"## {role}\n")
        for name in sorted(document["roles"][role]):
            schema = document["roles"][role][name]
            required = set(schema.get("required", ()))
            args = ", ".join(
                code(a) + (" (required)" if a in required else "")
                for a in (schema.get("properties") or {})
            )
            blocks.append(f"- {code(name)}: {args or 'no arguments'}")
        blocks.append("")
    return page(
        "Agent bridge tools",
        "The tools the agent bridge offers each agent role. These are separate from the "
        f"{{doc}}`MCP tools <mcp-tools>`. Catalog schema version {code(document.get('schema_version'))}.\n",
        "\n".join(blocks),
    )


# ------------------------------------------------------------------ server CLI and settings


def load_snapshots(root: Path = ROOT) -> list[dict]:
    """The snapshots present, the toolkit's first, then the parts in name order."""
    found = []
    for pattern in SNAPSHOT_GLOBS:
        found += [read_json(path) for path in sorted(root.glob(pattern))]
    return sorted(found, key=lambda d: (d["owner"] != "core", d["owner"]))


def _owner_title(owner: str) -> str:
    return "Toolkit" if owner == "core" else f"{owner} part"


def _option_names(param: dict) -> str:
    return ", ".join(code(n) for n in param["names"])


def _command_block(command: dict, level: str = "###") -> str:
    lines = [f"{level} {code('geonemo-services ' + command['path'])}\n"]
    if command.get("help"):
        lines.append(prose(command["help"]) + "\n")
    params = command.get("params") or []
    if params:
        rows = []
        for param in params:
            default = param["default"]
            shown = (
                ""
                if default in (None, "", False) and not param["required"]
                else code(json.dumps(default))
            )
            if isinstance(default, str) and default == PER_DEPLOYMENT:
                shown = default
            rows.append(
                (
                    _option_names(param) if param["kind"] == "option" else code(param["names"][0]),
                    param["type"],
                    "yes" if param["required"] else "",
                    shown.replace("|", "\\|"),
                    cell(param.get("help")),
                )
            )
        lines.append(table(["Parameter", "Type", "Required", "Default", "Description"], rows))
    return "\n".join(lines)


def _group_page(name: str, snapshots: list[dict]) -> str:
    """The commands of one top-level command group, by the part that provides them."""
    blocks = []
    for snapshot in snapshots:
        commands = [c for c in snapshot["cli"] if c["path"].split()[0] == name]
        if not commands:
            continue
        blocks.append(f"## {_owner_title(snapshot['owner'])}\n")
        blocks.extend(_command_block(c) for c in commands)
    return page(f"{name} commands", *blocks)


def cli_pages(root: Path = ROOT) -> dict[str, str]:
    """An overview page, one page of the single commands and one page per command group."""
    snapshots = load_snapshots(root)
    if not snapshots:
        return {}
    pages: dict[str, str] = {}
    group_help: dict[str, str] = {}
    single: list[tuple[dict, dict]] = []
    for snapshot in snapshots:
        for command in snapshot["cli"]:
            top = command["path"].split()[0]
            if command["group"] and " " not in command["path"]:
                group_help.setdefault(top, command.get("help") or "")
            elif " " not in command["path"]:
                single.append((snapshot, command))
    for name in sorted(group_help):
        pages[f"server-cli/{slug(name)}.md"] = _group_page(name, snapshots)
    rows = [
        (f"{{doc}}`{name} <server-cli/{slug(name)}>`", "group", cell(group_help[name]))
        for name in sorted(group_help)
    ]
    entries = [f"server-cli/{slug(name)}" for name in sorted(group_help)]
    if single:
        pages["server-cli/commands.md"] = page(
            "Single commands", *(_command_block(command, "##") for _, command in single)
        )
        entries.insert(0, "server-cli/commands")
        rows += [(code(c["path"]), "command", cell(c.get("help"))) for _, c in single]
    intro = (
        "`geonemo-services` runs on the host that runs the server. Commands that change "
        "or remove data are host-local administration and are not available through the "
        "API. Commands of an optional part exist only when that part is in the "
        "deployment's parts list.\n"
    )
    toc = "\n".join(["```{toctree}", ":maxdepth: 1", ":hidden:", "", *entries, "```"])
    pages["server-cli.md"] = page(
        "Server commands",
        intro,
        table(["Command or group", "Kind", "Purpose"], rows),
        "Single commands are on {doc}`the single commands page <server-cli/commands>`; each "
        "group has its own page.\n",
        toc,
    )
    return pages


def _default_text(row: dict) -> str:
    if row["required"]:
        return "required"
    default = row["default"]
    if default == PER_DEPLOYMENT:
        return PER_DEPLOYMENT
    return code(json.dumps(default)).replace("|", "\\|")


def settings_pages(root: Path = ROOT) -> dict[str, str]:
    snapshots = load_snapshots(root)
    if not snapshots:
        return {}
    by_owner: dict[str, list[dict]] = {}
    for snapshot in snapshots:
        for row in snapshot["settings"]:
            by_owner.setdefault(row["owner"], []).append(row)
    order = ["core", "knowledge", "tools"] + [s["owner"] for s in snapshots[1:]]
    blocks = []
    for owner in dict.fromkeys(order):
        rows = by_owner.get(owner)
        if not rows:
            continue
        title = (
            owner.capitalize() if owner in ("core", "knowledge", "tools") else _owner_title(owner)
        )
        blocks.append(f"## {title} settings\n")
        blocks.append(
            table(
                [
                    "Environment variable",
                    "Configuration file key",
                    "Type",
                    "Default",
                    "Description",
                ],
                (
                    (
                        ", ".join(code(e) for e in row["env"]),
                        code(row["yaml"]) if row.get("yaml") else "",
                        code(row["type"].replace(" | ", " or ")),
                        _default_text(row),
                        cell(row.get("description")),
                    )
                    for row in rows
                ),
            )
        )
    return {
        "settings.md": page(
            "Server settings",
            "The server reads these from environment variables with the `GEONEMO_` prefix. "
            "Keys with a configuration file key can also be set in the mounted configuration "
            "file; an environment variable wins. Secrets are never read from that file. "
            "Settings of an optional part apply only when the part is in the deployment's "
            "parts list.\n",
            *blocks,
        )
    }


# ------------------------------------------------------------------ client CLI


def run_command(args: list[str]) -> str:
    env = {**os.environ, "COLUMNS": "80", "NO_COLOR": "1"}
    result = subprocess.run(
        [sys.executable, "-m", "geonemo.client.cli", *args],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    if result.returncode:
        raise RuntimeError(f"geonemo {' '.join(args)} failed: {result.stderr.strip()}")
    return result.stdout


def _subcommands(help_text: str) -> list[str]:
    usage = help_text.split("positional arguments:", 1)[0]
    match = re.search(r"\{([A-Za-z0-9_,-]+)\}", usage)
    return match.group(1).split(",") if match else []


def client_cli_pages(run: Callable[[list[str]], str] = run_command) -> dict[str, str]:
    """The ``geonemo`` command's help, and that of each subcommand, from ``--help``."""
    blocks: list[str] = []

    def visit(prefix: list[str]) -> None:
        text = run([*prefix, "--help"]).rstrip()
        heading = " ".join(["geonemo", *prefix])
        level = "##" if prefix else ""
        if prefix:
            blocks.append(f"{level} {code(heading)}\n\n````text\n{text}\n````\n")
        else:
            blocks.append(f"````text\n{text}\n````\n")
        for name in _subcommands(text):
            visit([*prefix, name])

    visit([])
    return {
        "client-cli.md": page(
            "Client command line",
            "`geonemo` signs in to a GeoNeMo server and lists what it offers. It is "
            "installed with the Python client.\n",
            *blocks,
        )
    }


# ------------------------------------------------------------------ parts and Compose


def _load_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules.setdefault(name, module)
    spec.loader.exec_module(module)
    return module


def providers(root: Path = ROOT) -> dict[str, list[str] | None]:
    """PROVIDERS of core/parts.py, read without importing the server."""
    tree = ast.parse((root / "core/parts.py").read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "PROVIDERS" for t in node.targets
        ):
            found: dict[str, list[str] | None] = {}
            for key, value in zip(node.value.keys, node.value.values, strict=True):
                if isinstance(value, ast.Call) and value.args:
                    found[key.value] = sorted(ast.literal_eval(value.args[0]))
                else:
                    found[key.value] = None
            return found
    raise ValueError("core/parts.py has no PROVIDERS")


def parts_page(root: Path = ROOT) -> str:
    parts_list = _load_module("_docs_parts_list", root / "deploy/parts_list.py")
    lists = {}
    for environment in ("development", "production"):
        path = root / "deploy" / environment / "parts.yaml"
        if path.is_file():
            lists[environment] = parts_list.parse(path.read_text(encoding="utf-8"))
    names: dict[str, dict] = {}
    for environment, document in lists.items():
        for part in document["parts"]:
            names.setdefault(part["name"], {})[environment] = part
    rows = []
    for name, where in names.items():
        part = next(iter(where.values()))
        services = part.get("services")
        rows.append(
            (
                code(name),
                code(part["module"]),
                ", ".join(services) if services else "every process",
                code(part["skills"]) if part.get("skills") else "",
                "yes" if "development" in where else "",
                "yes" if "production" in where else "",
            )
        )
    bound = providers(root)
    provider_rows = []
    for key, supported in bound.items():
        provider_rows.append(
            (
                code(key),
                ", ".join(code(v) for v in supported) if supported else "a file in the deployment",
                *(
                    code(lists[e]["providers"][key]) if e in lists else ""
                    for e in ("development", "production")
                ),
            )
        )
    return page(
        "Parts and providers",
        "A deployment's parts list names the optional parts the server loads and binds each "
        "provider. The list is `deploy/<environment>/parts.yaml`.\n",
        "## Parts\n",
        table(["Part", "Module", "Loaded by", "Skills folder", "Development", "Production"], rows),
        "## Providers\n",
        table(["Provider", "Supported values", "Development", "Production"], provider_rows),
    )


def compose_services(root: Path = ROOT, environment: str = "development") -> list[tuple]:
    """(service, files, profiles) of the stack an environment's Compose files define."""
    import yaml

    class Loader(yaml.SafeLoader):
        """Reads Compose's ``!override`` and ``!reset`` tags as the plain value."""

    Loader.add_multi_constructor("!", lambda loader, suffix, node: None)
    compose_files = _load_module("_docs_compose_files", root / "deploy/compose_files.py")
    overlay = f"deploy/{environment}/compose.yml"
    files = compose_files.stack(
        environment, [overlay] if (root / overlay).is_file() else [], root=root
    )
    services: dict[str, dict] = {}
    for name in files:
        document = yaml.load((root / name).read_text(encoding="utf-8"), Loader) or {}  # noqa: S506
        for service, spec in (document.get("services") or {}).items():
            entry = services.setdefault(service, {"files": [], "profiles": []})
            entry["files"].append(name)
            for profile in (spec or {}).get("profiles") or []:
                if profile not in entry["profiles"]:
                    entry["profiles"].append(profile)
    return [(s, e["files"], e["profiles"]) for s, e in sorted(services.items())]


def compose_page(root: Path = ROOT) -> str:
    blocks = []
    for environment in ("development", "production"):
        if not (root / "deploy" / environment / "parts.yaml").is_file():
            continue
        rows = [
            (
                code(service),
                ", ".join(code(f) for f in files),
                ", ".join(code(p) for p in profiles) or "always",
            )
            for service, files, profiles in compose_services(root, environment)
        ]
        blocks += [
            f"## {environment.capitalize()} stack\n",
            table(["Service", "Defined in", "Profiles"], rows),
        ]
    return page(
        "Compose services",
        "The services of each environment's Compose stack: the toolkit's `deploy/compose.yml`, "
        "the Compose file of each listed part, and the environment's own file. A service "
        "without a profile starts whenever the stack starts.\n",
        *blocks,
    )


# ------------------------------------------------------------------ JSON schemas


def schemas_page(root: Path = ROOT) -> str:
    rows = []
    for path in sorted((root / "contracts/schemas").rglob("*.json")):
        document = read_json(path)
        rows.append(
            (
                code(path.relative_to(root).as_posix()),
                cell(document.get("title")),
                cell(document.get("description")),
            )
        )
    return page(
        "JSON schemas",
        "Schemas of the files that deployments and agents provide, in `contracts/schemas/` of "
        "the repository.\n",
        table(["File", "Title", "Description"], rows),
    )


# ------------------------------------------------------------------ Python client


def _client_names(root: Path) -> tuple[list[str], list[str], list[str], list[str]]:
    """The area clients, the exception classes and the fakes of ``geonemo.client``.

    The exceptions are the classes ``errors.py`` defines (its other names are aliases of
    them), documented at their defining module so that docstring references resolve.
    """
    base = root / "contracts/client/src/geonemo/client"
    tree = ast.parse((base / "__init__.py").read_text(encoding="utf-8"))
    clients, area_errors = [], []
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and node.level == 1:
            for alias in node.names:
                if alias.name.endswith("Client") and alias.name not in (
                    "GeoNeMoClient",
                    "ServicesClient",
                ):
                    clients.append(alias.name)
                elif alias.name.endswith("Error") and node.module != "errors":
                    area_errors.append(alias.name)
    errors = [
        node.name
        for node in ast.parse((base / "errors.py").read_text(encoding="utf-8")).body
        if isinstance(node, ast.ClassDef)
    ]
    fakes = []
    for node in ast.parse((base / "fakes.py").read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "__all__" for t in node.targets
        ):
            fakes = list(ast.literal_eval(node.value))
    return sorted(set(clients)), errors, sorted(set(area_errors)), fakes


def _directives(kind: str, module: str, names: list[str], members: bool) -> str:
    option = "   :members:\n" if members else ""
    return "\n".join(f".. {kind}:: {module}.{name}\n{option}" for name in names)


def _rst(*directives: str) -> str:
    return "```{eval-rst}\n" + "\n".join(d for d in directives if d) + "\n```\n"


def python_client_pages(root: Path = ROOT) -> dict[str, str]:
    """An overview page, then one page for the client, each area client, errors and fakes."""
    clients, errors, area_errors, fakes = _client_names(root)
    # The fakes are documented once, on the fakes page, although the package also exports them.
    clients = [name for name in clients if not name.startswith("Fake")]
    pages: dict[str, str] = {}
    entries = ["python-client/client"]
    pages["python-client/client.md"] = page(
        "Client",
        "`GeoNeMoClient` composes the area clients on one authenticated transport.\n",
        _rst(_directives("autoclass", "geonemo.client", ["GeoNeMoClient"], True)),
    )
    rows = [("{doc}`GeoNeMoClient <python-client/client>`", "The client and its transport")]
    for name in clients:
        area = slug(name.removesuffix("Client"))
        pages[f"python-client/{area}.md"] = page(
            f"{name.removesuffix('Client')} client",
            _rst(_directives("autoclass", "geonemo.client", [name], True)),
        )
        entries.append(f"python-client/{area}")
        rows.append((f"{{doc}}`{name} <python-client/{area}>`", "Area client"))
    pages["python-client/errors.md"] = page(
        "Errors",
        _rst(
            _directives("autoexception", "geonemo.client.errors", errors, False),
            _directives("autoexception", "geonemo.client", area_errors, False),
        ),
    )
    pages["python-client/fakes.md"] = page(
        "Test fakes",
        _rst(_directives("autoclass", "geonemo.client.fakes", fakes, True)),
    )
    entries += ["python-client/errors", "python-client/fakes"]
    rows += [
        ("{doc}`Errors <python-client/errors>`", "Exception classes"),
        ("{doc}`Test fakes <python-client/fakes>`", "In-memory clients for tests"),
    ]
    toc = "\n".join(["```{toctree}", ":maxdepth: 1", ":hidden:", "", *entries, "```"])
    pages["python-client.md"] = page(
        "Python client",
        "`geonemo.client` is the typed client of the REST API. Optional parts ship their own "
        "area clients on the same transport.\n",
        table(["Page", "Holds"], rows),
        toc,
    )
    return pages


# ------------------------------------------------------------------ everything


def generate(
    root: Path = ROOT,
    client_help: Callable[[list[str]], str] | None = run_command,
) -> dict[str, str]:
    """Every reference page, by path below the output folder."""
    pages: dict[str, str] = {}
    pages.update(rest_pages(root))
    pages.update(mcp_pages(root))
    pages.update(cli_pages(root))
    pages.update(settings_pages(root))
    if client_help is not None:
        pages.update(client_cli_pages(client_help))
    pages["parts.md"] = parts_page(root)
    try:
        pages["compose.md"] = compose_page(root)
    except ModuleNotFoundError:  # PyYAML is missing
        pass
    pages["json-schemas.md"] = schemas_page(root)
    pages.update(python_client_pages(root))
    return pages


# The pages the reference index lists, in order, below _generated/reference/.
INDEX_ENTRIES = (
    "rest/index",
    "mcp-tools",
    "bridge-tools",
    "python-client",
    "client-cli",
    "server-cli",
    "settings",
    "parts",
    "compose",
    "json-schemas",
)
