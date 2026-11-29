# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A stack's Compose model, assembled statically for offline tests (no Docker).

deploy/compose_files.py chooses the files. Values keep their ${...} interpolation. The
merge follows Compose closely enough for these checks: `extends` from a template file,
mappings merged key by key, lists such as networks and ports joined, volumes merged by
their target, and !override or !reset values replacing what came before.
"""

from __future__ import annotations

import copy
import importlib.util
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
DEPLOY = ROOT / "deploy"

_spec = importlib.util.spec_from_file_location("compose_files", DEPLOY / "compose_files.py")
compose_files = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(compose_files)


class Replace:
    """A value tagged !override or !reset."""

    def __init__(self, value):
        self.value = value


class ComposeLoader(yaml.SafeLoader):
    pass


def _replacing(loader, node):
    if isinstance(node, yaml.SequenceNode):
        return Replace(loader.construct_sequence(node, deep=True))
    if isinstance(node, yaml.MappingNode):
        return Replace(loader.construct_mapping(node, deep=True))
    return Replace(None)


ComposeLoader.add_constructor("!override", _replacing)
ComposeLoader.add_constructor("!reset", _replacing)


def load(path: Path) -> dict:
    return yaml.load(path.read_text(encoding="utf-8"), ComposeLoader) or {}


def _target(volume) -> str:
    if isinstance(volume, dict):
        return volume.get("target", "")
    source, _, rest = str(volume).partition(":/")
    return "/" + rest.split(":")[0] if rest else source


def _plain(value):
    return value.value if isinstance(value, Replace) else value


def merge_service(base: dict, overlay: dict) -> dict:
    merged = copy.deepcopy(base)
    for key, value in overlay.items():
        current = merged.get(key)
        if isinstance(value, Replace) or current is None:
            merged[key] = copy.deepcopy(_plain(value))
        elif isinstance(current, dict) and isinstance(value, dict):
            merged[key] = {**current, **copy.deepcopy(value)}
        elif key == "volumes" and isinstance(current, list):
            targets = {_target(v): i for i, v in enumerate(current)}
            for volume in value:
                if _target(volume) in targets:
                    current[targets[_target(volume)]] = volume
                else:
                    current.append(volume)
        elif key == "networks" and (isinstance(current, dict) or isinstance(value, dict)):
            as_dict = lambda v: v if isinstance(v, dict) else dict.fromkeys(v)  # noqa: E731
            merged[key] = {**as_dict(current), **as_dict(value)}
        elif (
            isinstance(current, list)
            and isinstance(value, list)
            and key
            not in (
                "command",
                "entrypoint",
            )
        ):
            merged[key] = current + [item for item in value if item not in current]
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def resolve(service: dict, file: Path) -> dict:
    """A service with its `extends` template merged in; template files resolve from deploy/."""
    service = dict(service)
    extends = service.pop("extends", None)
    if extends is None:
        return service
    if isinstance(extends, str):
        extends = {"service": extends}
    template_file = DEPLOY / extends["file"] if "file" in extends else file
    template = load(template_file)["services"][extends["service"]]
    return merge_service(resolve(template, template_file), service)


def stack(environment: str = "production", overlays=(), *, require: bool = False) -> dict:
    """The merged model of deploy/compose.yml, the listed parts' overlays and `overlays`."""
    model: dict = {"services": {}, "volumes": {}, "networks": {}}
    for name in compose_files.stack(environment, list(overlays), require=require):
        document = load(ROOT / name)
        model["name"] = document.get("name", model.get("name"))
        for service, settings in (document.get("services") or {}).items():
            resolved = resolve(settings or {}, ROOT / name)
            model["services"][service] = merge_service(model["services"].get(service, {}), resolved)
        for section in ("volumes", "networks"):
            for key, value in (document.get(section) or {}).items():
                model[section][key] = {**model[section].get(key, {}), **(value or {})}
    return model


def shared_environment() -> dict:
    """The environment every server process shares (deploy/templates.yml)."""
    return load(DEPLOY / "templates.yml")["services"]["server"]["environment"]


def owners() -> dict[str, str]:
    """Each optional part's services: the part folder whose compose/compose.yml defines one
    (gives it an image or a template) rather than adding to a service defined elsewhere."""
    found = {}
    for file in sorted(ROOT.glob("*/*/compose/compose.yml")):
        folder = file.parent.parent.relative_to(ROOT).as_posix()
        for service, settings in (load(file).get("services") or {}).items():
            if "image" in (settings or {}) or "extends" in (settings or {}):
                found[service] = folder
    return found
