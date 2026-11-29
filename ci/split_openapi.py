# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Split contracts/openapi/v1.json into one contract file per API owner.

Each contract file holds one owner's operations, with
only the schemas they use, unchanged. All are cut from ``v1.json``, the union of every
process's routes, so an operation is the same in each place. ``v1.json`` stays the document
its readers use; since phase 7 each API process serves only its own routes (decision P97).

- ``contracts/openapi/core-v1.json``: the toolkit's operations, those the server serves
  with no optional part loaded.
- ``contracts/openapi/agent-service-v1.json``: the agent service's (P77).
- ``<part folder>/openapi/<part name>-v1.json``: each other part of the development parts
  list whose routers declare operations, such as monitoring and the maritime and Sentinel
  packs (L21, P180). A part that serves none has no file.

Every operation in ``v1.json`` belongs to exactly one file (P181). A part that is missing
from the checkout is skipped: its file is neither written nor checked, and the operations
no present owner declares are left to it (section 2.7, P182).

Run it in the server's environment, from the repository root:

    python ci/split_openapi.py --check
    python ci/split_openapi.py --write
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import tomllib
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ci"))
sys.path.insert(0, str(ROOT / "deploy"))
import parts_list  # noqa: E402 - deploy/parts_list.py, standard library only
import server_packages  # noqa: E402

# The parts list a source checkout loads (geonemo.core.parts.SOURCE_PARTS_FILE).
PARTS_LIST = Path("deploy/development/parts.yaml")
SOURCE = Path("contracts/openapi/v1.json")
CORE = "contracts/openapi/core-v1.json"
AGENT_SERVICE = "contracts/openapi/agent-service-v1.json"
AGENT_SERVICE_PART = "geonemo.reference.orchestration.agent_service.part"
METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")
CUT_FROM = "Cut from v1.json, the union of every service's routes."
DOCUMENTS = {
    CORE: (
        "GeoNeMo Toolkit API",
        "The toolkit APIs: GKB, catalog, collection layers, media, embeddings, retrieval, "
        "GPU tools, access, health, status and discovery. Cut from v1.json, the union of "
        "every service's routes.",
    ),
    AGENT_SERVICE: (
        "GeoNeMo agent service API",
        "How an application launches, observes and converses with agents: definitions, "
        "releases, deployments, instances, execution tasks, wakes, conversations, runs and "
        "inference connections. The reference orchestration serves it from its own process. "
        "Cut from v1.json, the union of every service's routes.",
    ),
}

Operation = tuple[str, str]


@dataclass(frozen=True)
class Owner:
    """An API owner: its contract file, relative to the root, and its operations."""

    path: str
    title: str
    description: str
    operations: frozenset[Operation]


@dataclass(frozen=True)
class Owners:
    """The present owners, and the names of the parts that are missing from the checkout.

    ``empty`` lists the contract files of present parts that declare no operation.
    """

    present: tuple[Owner, ...]
    missing: tuple[str, ...] = ()
    empty: tuple[str, ...] = ()


class SplitError(ValueError):
    """The owners do not give every operation exactly one contract file."""

    def __init__(self, problems: Sequence[str]) -> None:
        super().__init__("\n".join(problems))
        self.problems = list(problems)


def operations(document: dict) -> set[Operation]:
    """The (path, method) of every operation in an OpenAPI document."""
    return {
        (path, method)
        for path, item in document["paths"].items()
        for method in item
        if method in METHODS
    }


def toolkit_operations() -> set[Operation]:
    """The operations the server serves with no optional part loaded (section 2.7)."""
    from types import SimpleNamespace

    from geonemo.core.api.app import create_app
    from geonemo.core.config import Settings
    from geonemo.core.parts import load_parts

    runtime = SimpleNamespace(settings=Settings(), parts=load_parts(()))
    return operations(create_app(runtime=runtime, role="all").openapi())


def part_operations(registry: object, toolkit_routers: set[int]) -> set[Operation]:
    """The (path, method) of every operation that a part's routers declare."""
    found = set()
    for _, factory in registry.routers:
        router = factory()
        # Every registry holds the toolkit's own routers too (knowledge and tools, P131).
        if id(router) in toolkit_routers:
            continue
        for route in router.routes:
            for method in getattr(route, "methods", ()) or ():
                found.add((route.path, method.lower()))
    return found


@dataclass(frozen=True)
class ListedPart:
    """A part of the development parts list, and where its contract file goes.

    ``folder`` and ``contract`` are relative to the root, and None when the part's folder
    is missing from the checkout.
    """

    name: str
    module: str
    folder: Path | None
    contract: str | None


def listed_parts(root: Path = ROOT) -> list[ListedPart]:
    """Each part of the development parts list, with its folder and contract file.

    A part's folder is that of the server distribution holding its module. The agent
    service's contract is in ``contracts/`` (P77); any other part's is in its own folder.
    Standard library only, so the root tests run without the server's environment.
    """
    layout = server_packages.layout(root)
    listed = parts_list.parse((root / PARTS_LIST).read_text(encoding="utf-8"))["parts"]
    found = []
    for part in listed:
        name, module = part["name"], part["module"]
        holders = [package for package in layout if module.startswith(package + ".")]
        if not holders:
            found.append(ListedPart(name, module, None, None))
            continue
        folder = layout[max(holders, key=len)].relative_to(root.resolve())
        if module == AGENT_SERVICE_PART:
            contract = AGENT_SERVICE
        else:
            contract = (folder / "openapi" / f"{name}-v1.json").as_posix()
        found.append(ListedPart(name, module, folder, contract))
    return found


def part_description(name: str, folder: Path, root: Path = ROOT) -> str:
    """What the file holds, the description in the part's ``pyproject.toml``, and its source."""
    project = tomllib.loads((root / folder / "pyproject.toml").read_text(encoding="utf-8"))
    return f"The operations the {name} part serves. {project['project']['description']} {CUT_FROM}"


def owners(root: Path = ROOT) -> Owners:
    """The toolkit, and each part of the development parts list that is present."""
    from geonemo.core.parts import load_parts

    present = [Owner(CORE, *DOCUMENTS[CORE], frozenset(toolkit_operations()))]
    missing, empty = [], []
    toolkit_routers = {id(factory()) for _, factory in load_parts(()).routers}
    for part in listed_parts(root):
        if part.folder is None or part.contract is None:
            missing.append(part.name)
            continue
        # The folder is here, so the part must load.
        declared = frozenset(part_operations(load_parts((part.module,)), toolkit_routers))
        if not declared:
            empty.append(part.contract)
        elif part.contract == AGENT_SERVICE:
            present.append(Owner(AGENT_SERVICE, *DOCUMENTS[AGENT_SERVICE], declared))
        else:
            title = f"GeoNeMo {part.name} part API"
            description = part_description(part.name, part.folder, root)
            present.append(Owner(part.contract, title, description, declared))
    return Owners(tuple(present), tuple(missing), tuple(empty))


def _refs(node: object) -> Iterable[str]:
    if isinstance(node, dict):
        for key, value in node.items():
            if key == "$ref" and isinstance(value, str):
                yield value
            else:
                yield from _refs(value)
    elif isinstance(node, list):
        for value in node:
            yield from _refs(value)


def _schemas(document: dict, paths: dict) -> dict:
    """The component schemas ``paths`` reference, directly or through other schemas."""
    available = document["components"]["schemas"]
    prefix = "#/components/schemas/"
    wanted, pending = set(), [ref for ref in _refs(paths)]
    while pending:
        ref = pending.pop()
        if not ref.startswith(prefix):
            continue
        name = ref[len(prefix) :]
        if name in wanted:
            continue
        wanted.add(name)
        pending.extend(_refs(available[name]))
    return {name: available[name] for name in sorted(wanted)}


def cut(document: dict, keep: set[Operation], title: str, description: str) -> dict:
    paths = {}
    for path, item in document["paths"].items():
        kept = {
            key: value for key, value in item.items() if key not in METHODS or (path, key) in keep
        }
        if any(key in METHODS for key in kept):
            paths[path] = copy.deepcopy(kept)
    components = {"schemas": _schemas(document, paths)}
    if "securitySchemes" in document["components"]:
        components["securitySchemes"] = document["components"]["securitySchemes"]
    result = {
        "components": components,
        "info": {**document["info"], "title": title, "description": description},
        "openapi": document["openapi"],
        "paths": paths,
    }
    if "security" in document:
        result["security"] = document["security"]
    return result


def assign(every: set[Operation], owners: Owners) -> dict[str, set[Operation]]:
    """Each owner's operations in ``every``; each must have exactly one owner (P181).

    An operation no present owner declares is an error unless a part is missing, which
    may own it.
    """
    claims: dict[Operation, list[str]] = {}
    for owner in owners.present:
        for operation in owner.operations & every:
            claims.setdefault(operation, []).append(owner.path)
    problems = [
        f"{method.upper()} {path} is declared by {' and '.join(paths)}"
        for (path, method), paths in sorted(claims.items())
        if len(paths) > 1
    ]
    if not owners.missing:
        problems += [
            f"{method.upper()} {path} is declared by no owner"
            for path, method in sorted(every - set(claims))
        ]
    if problems:
        raise SplitError(problems)
    return {owner.path: set(owner.operations & every) for owner in owners.present}


def split(document: dict, owners: Owners) -> dict[str, dict]:
    """Each present owner's contract file, by its path relative to the root."""
    selections = assign(operations(document), owners)
    return {
        owner.path: cut(document, selections[owner.path], owner.title, owner.description)
        for owner in owners.present
    }


def render(document: dict) -> str:
    return json.dumps(document, sort_keys=True, indent=2) + "\n"


def main(argv: list[str] | None = None, root: Path = ROOT) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--write", action="store_true")
    args = parser.parse_args(argv)
    found = owners(root)
    try:
        documents = split(json.loads((root / SOURCE).read_text(encoding="utf-8")), found)
    except SplitError as error:
        problems = ["OpenAPI split: each operation needs exactly one owner:", *error.problems]
        print("\n  ".join(problems), file=sys.stderr)
        return 1
    stale = []
    for name, document in documents.items():
        target = root / name
        text = render(document)
        if args.write:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(text, encoding="utf-8")
        elif not target.is_file() or target.read_text(encoding="utf-8") != text:
            stale.append(f"{name} is out of date")
    for name in found.empty:
        if (root / name).is_file():
            if args.write:
                (root / name).unlink()
            else:
                stale.append(f"{name} is left over: its part declares no operation")
    for problem in stale:
        print(f"{problem}; run python ci/split_openapi.py --write", file=sys.stderr)
    if found.missing:
        print(f"OpenAPI split: skipped the missing parts {', '.join(found.missing)}")
    if not stale:
        counts = ", ".join(
            f"{name}: {len(operations(document))}" for name, document in documents.items()
        )
        print(f"OpenAPI split: {counts} operations")
    return 1 if stale else 0


if __name__ == "__main__":
    sys.exit(main())
