# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Snapshot the server's admin CLI and settings, one file per owner, for the docs site.

The documentation build has no server environment, so the reference pages for the
``geonemo-services`` commands and the ``GEONEMO_`` settings are rendered from committed
snapshots (docs/_ext/geonemo_reference.py). This script writes and checks them, like
``ci/split_openapi.py`` does for the OpenAPI contract files:

- ``core/snapshots/core-v1.json``: the toolkit's commands, and the settings of core,
  knowledge and tools, those the server has with no optional part loaded.
- ``<part folder>/snapshots/<part name>-v1.json``: the commands and settings that one part
  adds, found by loading the server with that part alone (``GEONEMO_PARTS``).

A part that is missing from the checkout is skipped: its file is neither written nor
checked (design section 2.7). A default that names an internal host or registry is
replaced by ``(set per deployment)``, and a secret's default is never written.

Run it in the server's environment, from the repository root:

    python ci/docs_snapshots.py --check
    python ci/docs_snapshots.py --write
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ci"))
sys.path.insert(0, str(ROOT / "deploy"))
import split_openapi  # noqa: E402 - standard library only; the server is imported lazily

CORE = "core/snapshots/core-v1.json"
SCHEMA = "geonemo.docs-snapshot/v1"
PER_DEPLOYMENT = "(set per deployment)"
ENV_PREFIX = "GEONEMO_"
# A default that names an internal host or registry, or carries credentials in a URL.
_INTERNAL = re.compile(r"nvidia\.com|nvcr\.io|gitlab|://[^/\s]*@", re.IGNORECASE)
# Environment variables that change what a process loads or defaults.
_ISOLATED = ("GEONEMO_PARTS", "GEONEMO_PARTS_FILE", "GEONEMO_SERVICES_CONFIG")


def redact(value: object) -> object:
    """``value``, or ``PER_DEPLOYMENT`` when a string in it names an internal host."""
    text = json.dumps(value, sort_keys=True) if not isinstance(value, str) else value
    return PER_DEPLOYMENT if _INTERNAL.search(text) else value


def type_name(annotation: object) -> str:
    """A readable name for a field's type annotation."""
    if isinstance(annotation, type) and not getattr(annotation, "__args__", None):
        return annotation.__name__
    text = re.sub(r"<class '([^']*)'>", r"\1", str(annotation))
    text = re.sub(r"\b(?:typing|pathlib|builtins|collections\.abc)\.", "", text)
    text = re.sub(r"\b(?:[a-z_]+\.)+([A-Z]\w*)", r"\1", text)
    return text.replace("Optional[", "").replace("NoneType", "None")


def _plain(value: object) -> object:
    """A JSON value for a default."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, (list, tuple, set, frozenset)):
        return (
            [_plain(item) for item in sorted(value, key=str)]
            if isinstance(value, (set, frozenset))
            else [_plain(item) for item in value]
        )
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items()}
    if hasattr(value, "value") and not callable(value):  # enum
        return _plain(value.value)
    return str(value)


def _default(field: object) -> tuple[bool, object]:
    """(required, default) of a pydantic field."""
    from pydantic import SecretStr
    from pydantic_core import PydanticUndefined

    if field.is_required():
        return True, None
    if field.default_factory is not None:
        try:
            value = field.default_factory()
        except TypeError:
            return False, "(computed)"
    else:
        value = field.default
    if value is PydanticUndefined:
        return True, None
    if isinstance(value, SecretStr):
        return False, PER_DEPLOYMENT if value.get_secret_value() else ""
    return False, redact(_plain(value))


def _env_names(name: str, field: object) -> list[str]:
    alias = field.validation_alias
    choices = getattr(alias, "choices", None)
    if choices:
        names = [choice for choice in choices if isinstance(choice, str)]
        return [choice for choice in names if choice.startswith(ENV_PREFIX)] or [
            ENV_PREFIX + name.upper()
        ]
    return [ENV_PREFIX + name.upper()]


def _settings_class_rows(cls: type) -> dict:
    """The fields a settings class defines itself, with the keys it names in YAML_KEYS."""
    yaml_keys = {
        field_name: f"{section}.{key}"
        for (section, key), field_name in cls.__dict__.get("YAML_KEYS", {}).items()
    }
    own = set(getattr(cls, "__annotations__", {}))
    rows = []
    for name, field in cls.model_fields.items():
        if name not in own:
            continue
        required, default = _default(field)
        rows.append(
            {
                "env": _env_names(name, field),
                "yaml": yaml_keys.get(name),
                "type": type_name(field.annotation),
                "required": required,
                "default": default,
                "description": field.description,
            }
        )
    return {"class": cls.__name__, "module": cls.__module__, "fields": rows}


def dump_settings() -> list[dict]:
    """The settings classes of the parts this process loaded, core's first."""
    from geonemo.core.config import CoreSettings
    from geonemo.core.parts import environment_parts

    classes = [CoreSettings, *(factory() for factory in environment_parts().settings)]
    return [_settings_class_rows(cls) for cls in classes]


def _param(param: object) -> dict:
    import click

    if isinstance(param, click.Option):
        default = param.default
        if callable(default):
            default = None
        return {
            "kind": "option",
            "names": list(param.opts) + list(param.secondary_opts),
            "type": param.type.name,
            "required": bool(param.required),
            "flag": bool(param.is_flag),
            "default": redact(_plain(default)),
            "envvar": param.envvar if isinstance(param.envvar, str) else None,
            "help": param.help,
        }
    return {
        "kind": "argument",
        "names": [param.name],
        "type": param.type.name,
        "required": bool(param.required),
        "flag": False,
        "default": redact(_plain(param.default)),
        "envvar": None,
        "help": None,
    }


def _walk(command: object, path: tuple[str, ...], found: list[dict]) -> None:
    import click

    for name, child in sorted(getattr(command, "commands", {}).items()):
        if child.hidden:
            continue
        where = (*path, name)
        if isinstance(child, click.Group):
            found.append({"path": " ".join(where), "group": True, "help": child.help})
            _walk(child, where, found)
        else:
            found.append(
                {
                    "path": " ".join(where),
                    "group": False,
                    "help": child.help,
                    "params": [
                        _param(p) for p in child.params if p.name != "help" and not p.hidden
                    ],
                }
            )


def dump_cli() -> list[dict]:
    """Every command and group of the admin CLI the process built, with its parameters."""
    import typer

    from geonemo.core.cli import app

    found: list[dict] = []
    _walk(typer.main.get_command(app), (), found)
    return found


def dump_mcp() -> dict:
    """The MCP server's tool and resource descriptions, with the module that owns each tool.

    The server is built offline over a stand-in skills catalog, as the production MCP
    contract test does; no tool is called and no client is created.
    """
    import asyncio
    import tempfile
    from types import SimpleNamespace

    from geonemo.mcp.catalog import EXPECTED_SKILLS, SkillCatalog
    from geonemo.mcp.families import load_families, tool_names
    from geonemo.mcp.server import create_server

    with tempfile.TemporaryDirectory() as temp:
        for name in EXPECTED_SKILLS:
            (Path(temp) / name).mkdir()
            (Path(temp) / name / "SKILL.md").write_text(
                f"---\nname: {name}\n---\n", encoding="utf-8"
            )
        server = create_server(catalog=SkillCatalog.load(Path(temp)), client_factory=lambda: None)

        async def listing():
            return (
                await server.list_tools(),
                await server.list_resources(),
                await server.list_resource_templates(),
            )

        tools, resources, templates = asyncio.run(listing())
    families = {
        name: family.__name__ for family in load_families() for name in tool_names([family])
    }
    resource_families: dict[str, str] = {}
    for family in load_families():
        for skill in getattr(family, "SKILLS", ()):
            resource_families[f"skill://{skill}/SKILL.md"] = family.__name__
        register_resources = getattr(family, "register_resources", None)
        if register_resources is not None:
            added: dict[str, object] = {}
            holder = SimpleNamespace(_resource_manager=SimpleNamespace(_templates=added))
            register_resources(SimpleNamespace(server=holder, invoke=None, factory=None))
            resource_families.update({uri: family.__name__ for uri in added})
    return {
        "resource_families": resource_families,
        "tools": {
            tool.name: {
                "description": (tool.description or "").strip(),
                "family": families.get(tool.name),
            }
            for tool in sorted(tools, key=lambda item: item.name)
        },
        "resources": {
            str(item.uri): (item.description or "").strip()
            for item in sorted(resources, key=lambda item: str(item.uri))
        },
        "resource_templates": {
            str(item.uri_template): (item.description or "").strip()
            for item in sorted(templates, key=lambda item: str(item.uri_template))
        },
    }


def dump() -> dict:
    return {"cli": dump_cli(), "settings": dump_settings(), "mcp": dump_mcp()}


def _common_prefix(left: str, right: str) -> int:
    count = 0
    for one, other in zip(left.split("."), right.split("."), strict=False):
        if one != other:
            break
        count += 1
    return count


def _part_of(family: str | None, modules: dict[str, str] | None) -> str | None:
    """The part that owns a family: None for the toolkit, the part's name, or "?" for none.

    A family belongs to the part whose module shares its package (at least three dotted
    names); a family with no such part present belongs to no one here.
    """
    if family is None:
        return None
    best = max(
        ((_common_prefix(family, module), part) for part, module in (modules or {}).items()),
        default=(0, None),
    )
    return best[1] if best[0] >= 3 else "?"


def mcp_section(mcp: dict, owner: str | None, modules: dict[str, str] | None = None) -> dict:
    """The tools and resources of ``owner``: the toolkit's (``None``), or a part's.

    ``modules`` maps each present part's name to its module. A family's tool, resource or
    resource template belongs to the part that owns the family; one whose part is not
    present is left out. The toolkit's section holds only what its own code registers, so
    it is the same with or without the parts installed.
    """
    owners = mcp.get("resource_families", {})

    def own(entries: dict[str, str]) -> dict[str, str]:
        return {
            key: text
            for key, text in entries.items()
            if _part_of(owners.get(key), modules) == owner
        }

    tools = {
        name: tool["description"]
        for name, tool in mcp["tools"].items()
        if _part_of(tool["family"], modules) == owner
    }
    return {
        "tools": tools,
        "resources": own(mcp["resources"]),
        "resource_templates": own(mcp["resource_templates"]),
    }


def _load(modules: Sequence[str]) -> dict:
    """The dump of a server process that loads exactly ``modules`` as its optional parts."""
    env = {key: value for key, value in os.environ.items() if key not in _ISOLATED}
    env["GEONEMO_PARTS"] = ",".join(modules)
    env["GEONEMO_TRACING_ENABLED"] = "0"
    result = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), "--dump"],
        env=env,
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode:
        raise RuntimeError(f"loading {list(modules)} failed:\n{result.stderr}")
    return json.loads(result.stdout)


def _toolkit_owner(module: str) -> str:
    """core, knowledge or tools, from a settings class's module (geonemo.<tier>...)."""
    return module.split(".")[1]


def settings_rows(dumped: list[dict], owner: str | None, known: set[str]) -> list[dict]:
    """Flat rows of the classes not in ``known``, each attributed to its owner."""
    rows = []
    for item in dumped:
        if item["module"] + "." + item["class"] in known:
            continue
        who = owner or _toolkit_owner(item["module"])
        for field in item["fields"]:
            rows.append({**field, "owner": who, "class": item["class"]})
    return sorted(rows, key=lambda row: (row["owner"], row["env"][0]))


def build(root: Path = ROOT) -> tuple[dict[str, dict], list[str]]:
    """Each present owner's snapshot, by its path relative to the root, and missing parts."""
    base = _load(())
    known_commands = {command["path"] for command in base["cli"]}
    known_classes = {item["module"] + "." + item["class"] for item in base["settings"]}
    documents = {
        CORE: {
            "schema": SCHEMA,
            "owner": "core",
            "cli": base["cli"],
            "settings": settings_rows(base["settings"], None, set()),
            "mcp": None,
        }
    }
    present = {part.name: part.module for part in split_openapi.listed_parts(root) if part.folder}
    documents[CORE]["mcp"] = mcp_section(base["mcp"], None, present)
    missing = []
    for part in split_openapi.listed_parts(root):
        if part.folder is None:
            missing.append(part.name)
            continue
        loaded = _load((part.module,))
        documents[(part.folder / "snapshots" / f"{part.name}-v1.json").as_posix()] = {
            "schema": SCHEMA,
            "owner": part.name,
            "cli": [c for c in loaded["cli"] if c["path"] not in known_commands],
            "settings": settings_rows(loaded["settings"], part.name, known_classes),
            "mcp": mcp_section(base["mcp"], part.name, present),
        }
    return documents, missing


def render(document: dict) -> str:
    return json.dumps(document, sort_keys=True, indent=2) + "\n"


def main(argv: list[str] | None = None, root: Path = ROOT) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--dump", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.dump:
        print(json.dumps(dump()))
        return 0
    documents, missing = build(root)
    stale = []
    for name, document in documents.items():
        target = root / name
        text = render(document)
        if args.write:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(text, encoding="utf-8")
        elif not target.is_file() or target.read_text(encoding="utf-8") != text:
            stale.append(f"{name} is out of date")
    for problem in stale:
        print(f"{problem}; run python ci/docs_snapshots.py --write", file=sys.stderr)
    if missing:
        print(f"Docs snapshots: skipped the missing parts {', '.join(missing)}")
    if not stale:
        counts = ", ".join(
            f"{name}: {len(d['cli'])} commands, {len(d['settings'])} settings, "
            f"{len(d['mcp']['tools'])} tools"
            for name, d in documents.items()
        )
        print(f"Docs snapshots: {counts}")
    return 1 if stale else 0


if __name__ == "__main__":
    sys.exit(main())
