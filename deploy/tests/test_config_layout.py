# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The shipped configs after the split (L22, P66): same container paths, same bytes.

Defaults moved to the parts that read them and environment values to deploy/<environment>/.
The server image assembles /app/configs from those places, and the NeMo Platform and Clay
gateway images copy their files from theirs. Each process reads its configuration from the
same container path, set by the same Compose and environment values, so equal bytes there
mean an equal effective configuration. These tests compare every file each image and the
local gateway see with its digest from before the split, and load each through its reader.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import re
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from deploy_parts import listed, needs

# The production server image copies files from every production part, so the checks of
# its configs skip when one is not here (design section 2.7).
needs_production = needs(*listed("production"))

ROOT = Path(__file__).resolve().parents[2]
SERVER_DOCKERFILE = ROOT / "deploy/images/server.Dockerfile"
PLATFORM_DOCKERFILE = ROOT / "deploy/images/nemo-platform/Dockerfile"
GATEWAY_DOCKERFILE = ROOT / "packs/clay/images/gateway.Dockerfile"

# /app/configs in the server image before the split, file name -> SHA-256. A reviewed config
# change updates its digest here in the same change. Adding the SPDX header to the YAML
# files changed their digests. A later approval covered the agent runtime
# without the NeMo Agent Toolkit plumbing in agent-inference-transport.json. The name
# GeoNeMo was added to admin.env.example's comments. Another approval covered the agent runtime that requires
# GEONEMO_SERVICES_URL.
IMAGE_CONFIGS = {
    "admin.env.example": "eab2e9c75e68ed3764041cabf2f5630894f9479d98cdba5e1c7dff7c79175cd8",
    "agent-inference-transport.json": (
        "08f7e19313fd996f4d8c2a705eec56e7b194342e5fec0b85c8b09d0a0f8d2aae"
    ),
    "clay-gateway-poc.yaml": "3102f910b345f0f68d27fcf8d2cc0fd94fa3ddaf3b3451dd5656cc18e5638dcc",
    "clay-gateway-production.yaml": (
        "3e01b0a0a20e4b66016c6db6344515a40c1bbb6368a55afd6c85e1300f8ccd1b"
    ),
    # Reviewed change (#91, P114): records the removed collection-workflow routes.
    "direct-inference-api-transition.json": (
        "f4f3cfaaecac0b95a5df758241108ecc300f3e8ca238de9a9d3869a081ccc69f"
    ),
    "embedding-models.yaml": "4894ffba8275b3b64939a39e69b8268021866832660ae4c13482153123de6365",
    "gateway-poc.yaml": "ee41c92bf0297ee6c0ec5a5fcfc5d00c5485cda33acd202303a876337f732bae",
    "inference-gateways.yaml": "2eccf49893feb8fa2f2561e18bc419a78d1dd4eaf79f33ba0a939590ed05aa5b",
    "mcp-production-scope.json": (
        "9b3e4c2ac0deb6efe08820fc2295a9db5d2e20736a5bc8f5bedb7300e0487028"
    ),
    "nemo-platform-job-capabilities.json": (
        "b722dacd33bd11cccffc9e27095e00bbcf95904da7330e05378155cfa3a6615e"
    ),
    "nemo-platform.yaml": "c8073938f7e7fa1a64cfb11125c511be638c89a985e3cbeb3b11eaa0587330d4",
    "production-gpu-controls.json": (
        "315d9851c5013e051527e4c405c3888174a4e13fc2eb739ed67b5a8a08ab52c6"
    ),
    "retrieval.example.json": "33a82fb044b5952d0265a364508d2291ee2fe39172a907ec0892499816088432",
    # Reviewed changes: the removed sweep settings, and the inert one marked so (#91, P113);
    # the agent service's use case roots from main.
    "services.yaml": "635442d3de37b08d1c3de472270cdec62872e21d55b5c0ba7bdef4a9e60c1416",
}

# Where each file lives now.
SOURCES = {
    "admin.env.example": "deploy/configs/admin.env.example",
    "agent-inference-transport.json": "deploy/configs/agent-inference-transport.json",
    "clay-gateway-poc.yaml": "deploy/configs/clay-gateway-poc.yaml",
    "clay-gateway-production.yaml": "packs/clay/configs/clay-gateway-production.yaml",
    "direct-inference-api-transition.json": (
        "contracts/openapi/direct-inference-api-transition.json"
    ),
    "embedding-models.yaml": "deploy/configs/embedding-models.yaml",
    "gateway-poc.yaml": "deploy/configs/gateway-poc.yaml",
    "inference-gateways.yaml": "deploy/configs/inference-gateways.yaml",
    "mcp-production-scope.json": "deploy/production/mcp-scope.json",
    "nemo-platform-job-capabilities.json": (
        "deploy/images/nemo-platform/nemo-platform-job-capabilities.json"
    ),
    "nemo-platform.yaml": "deploy/images/nemo-platform/nemo-platform.yaml",
    "production-gpu-controls.json": "deploy/production/gpu-controls.json",
    "retrieval.example.json": "knowledge/embedding_retrieval/retrieval.example.json",
    "services.yaml": "deploy/configs/services.yaml",
}

# The files that stay in deploy/configs/: every environment shares them, and a reader, the
# parts lists or the local gateway's mount names that folder.
SHARED = {name for name, source in SOURCES.items() if source.startswith("deploy/configs/")}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _copies(dockerfile: Path, target: str) -> dict[str, Path]:
    """The files COPY puts in the folder ``target``, by name, with their sources."""
    text = dockerfile.read_text(encoding="utf-8").replace("\\\n", " ")
    files: dict[str, Path] = {}
    for line in text.splitlines():
        words = line.split()
        if not words or words[0] != "COPY":
            continue
        *sources, destination = [word for word in words[1:] if not word.startswith("--")]
        folder = Path(destination)
        if folder != Path(target) and folder.parent != Path(target):
            continue
        for source in map(ROOT.joinpath, sources):
            if source.is_dir():
                files.update({path.name: path for path in source.iterdir() if path.is_file()})
            elif folder == Path(target):
                files[source.name] = source
            else:
                files[folder.name] = source
    return files


def _pattern(pattern: str) -> re.Pattern[str]:
    """A .dockerignore pattern: ``*`` stays within one folder, ``**/`` spans any."""
    expression = re.escape(pattern.strip("/")).replace(r"\*\*/", "(?:.*/)?")
    return re.compile(expression.replace(r"\*", "[^/]*").replace(r"\?", "[^/]"))


def _ignored(path: Path, dockerignore: Path) -> bool:
    """Whether the build context leaves ``path`` out; the last matching line decides."""
    relative = path.relative_to(ROOT).parts
    candidates = ["/".join(relative[: index + 1]) for index in range(len(relative))]
    ignored = False
    for line in dockerignore.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        pattern = _pattern(line.removeprefix("!"))
        if any(pattern.fullmatch(candidate) for candidate in candidates):
            ignored = not line.startswith("!")
    return ignored


def _image_configs(tmp_path: Path) -> Path:
    """/app/configs as the server image assembles it."""
    configs = tmp_path / "configs"
    configs.mkdir()
    for name, source in _copies(SERVER_DOCKERFILE, "./configs").items():
        shutil.copyfile(source, configs / name)
    return configs


def _load(name: str, path: Path) -> object:
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@needs_production
def test_the_server_image_keeps_its_configs() -> None:
    copies = _copies(SERVER_DOCKERFILE, "./configs")
    assert {name: path.relative_to(ROOT).as_posix() for name, path in copies.items()} == SOURCES
    assert {name: _sha256(path) for name, path in copies.items()} == IMAGE_CONFIGS
    dockerignore = SERVER_DOCKERFILE.with_name("server.Dockerfile.dockerignore")
    assert not [name for name, path in copies.items() if _ignored(path, dockerignore)]
    # A file that the context leaves out is reported (the check above is not vacuous).
    assert _ignored(ROOT / "deploy/disposable/disposable.env", dockerignore)


# Folders that hold copies the repository does not: environments, dependencies, and the
# temporary folders pytest creates (CI keeps them inside the checkout).
_NOT_SOURCES = {".git", ".venv", "node_modules", "build", "dist", "__pycache__"}


def _tracked(names: set[str]) -> dict[str, list[str]]:
    """The repository's own files with these names, as relative paths (CI has no git).

    One walk that never descends into the folders above.
    """
    found: dict[str, list[str]] = {name: [] for name in names}
    for folder, children, files in os.walk(ROOT):
        children[:] = [c for c in children if c not in _NOT_SOURCES and not c.startswith("pytest-")]
        for name in names.intersection(files):
            found[name].append((Path(folder) / name).relative_to(ROOT).as_posix())
    return found


@needs_production
def test_each_config_has_one_home() -> None:
    assert {path.name for path in (ROOT / "deploy/configs").iterdir()} == SHARED
    # Tracked files only: CI keeps pytest's temporary folders inside the checkout.
    tracked = _tracked(set(SOURCES))
    for name, source in SOURCES.items():
        assert (ROOT / source).is_file(), source
        others = [path for path in tracked[name] if path != source]
        assert not others, others
    # The MCP scope and GPU controls are production's (P76 collects them there). The GPU
    # devices are a deployment value; the tree has only an example of their file.
    assert {path.name for path in (ROOT / "deploy/production").glob("*.json")} == {
        "gpu-controls.json",
        "gpu-devices.example.json",
        "mcp-scope.json",
    }


@needs_production
def test_every_named_container_config_is_in_the_image() -> None:
    readers = [
        *ROOT.glob("deploy/**/*.yml"),
        *ROOT.glob("deploy/**/*.env"),
        ROOT / "deploy/toolkit.env.example",
        *ROOT.glob("packs/*/compose/*.yml"),
        ROOT / "deploy/production/live_services_rollout.py",
        ROOT / "deploy/production/deploy-production.sh",
        ROOT / "packs/maritime/scripts/s1_release.py",
        ROOT / "packs/maritime/vessel_detection/settings.py",
        ROOT / "reference/orchestration/agent-service/settings.py",
    ]
    named = {
        match
        for path in readers
        for match in re.findall(r"/app/configs/([A-Za-z0-9._-]+)", path.read_text())
    }
    assert {"services.yaml", "mcp-production-scope.json"} <= named <= set(IMAGE_CONFIGS)
    # The agent service reads its transport approval relative to the image's /app.
    admission = (ROOT / "reference/orchestration/agent-service/admission.py").read_text()
    assert 'Path("configs/agent-inference-transport.json")' in admission
    assert "WORKDIR /app\n" in SERVER_DOCKERFILE.read_text(encoding="utf-8")


@needs_production
def test_the_platform_and_clay_gateway_images_keep_their_files() -> None:
    platform = _copies(PLATFORM_DOCKERFILE, "/etc/geonemo")
    assert {name: _sha256(path) for name, path in platform.items()} == {
        "nemo-platform.yaml": IMAGE_CONFIGS["nemo-platform.yaml"],
        "platform-job-capabilities.json": IMAGE_CONFIGS["nemo-platform-job-capabilities.json"],
    }
    gateway = _copies(GATEWAY_DOCKERFILE, "/app")
    assert {name: _sha256(path) for name, path in gateway.items()} == {
        "clay-gateway-production.yaml": IMAGE_CONFIGS["clay-gateway-production.yaml"],
    }
    for dockerfile, copies in ((PLATFORM_DOCKERFILE, platform), (GATEWAY_DOCKERFILE, gateway)):
        dockerignore = dockerfile.with_name(dockerfile.name + ".dockerignore")
        assert not [path for path in copies.values() if _ignored(path, dockerignore)]
    # The other images that copy the Clay pack leave its gateway config out.
    for dockerignore in (
        ROOT / "packs/clay/images/Dockerfile.dockerignore",
        ROOT / "packs/maritime/images/s1.Dockerfile.dockerignore",
        ROOT / "packs/maritime/images/s2.Dockerfile.dockerignore",
    ):
        assert _ignored(ROOT / SOURCES["clay-gateway-production.yaml"], dockerignore)


@needs_production
def test_the_local_gateway_reads_the_same_files() -> None:
    overlay = yaml.safe_load((ROOT / "deploy/gateway-poc.yml").read_text())["services"]
    gateway = overlay["local-gateway"]
    assert gateway["volumes"] == [
        {"type": "bind", "source": "./configs", "target": "/config", "read_only": True}
    ]
    clay = yaml.safe_load((ROOT / "packs/clay/compose/poc.yml").read_text())["services"]
    commands = {gateway["command"][-1], clay["local-gateway"]["command"][-1]}
    assert commands == {"/config/gateway-poc.yaml", "/config/clay-gateway-poc.yaml"}
    for command in commands:
        name = command.removeprefix("/config/")
        assert _sha256(ROOT / "deploy/configs" / name) == IMAGE_CONFIGS[name]


def test_the_gpu_controls_helper_reads_production_values() -> None:
    controls = _load(
        "production_gpu_controls", ROOT / "deploy/production/production_gpu_controls.py"
    )
    assert controls.MANIFEST == ROOT / SOURCES["production-gpu-controls.json"]
    assert _sha256(controls.MANIFEST) == IMAGE_CONFIGS["production-gpu-controls.json"]


def _services_values(path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, object]:
    """Each value the services configuration sets, as the loaded Settings hold it."""
    from geonemo.core.config import Settings

    for variable in list(os.environ):
        if variable.startswith("GEONEMO_") and variable != "GEONEMO_PARTS":
            monkeypatch.delenv(variable)
    monkeypatch.setenv("GEONEMO_SERVICES_CONFIG", str(path))
    settings = Settings(_env_file=None)
    document = yaml.safe_load(path.read_text())
    mappings: dict[tuple[str, str], str] = {}
    for base in reversed(Settings.__mro__):
        mappings.update(base.__dict__.get("YAML_KEYS", {}))
    values = {}
    for (section, key), field in mappings.items():
        if key in (document.get(section) or {}):
            assert _plain(getattr(settings, field)) == document[section][key], field
            values[field] = getattr(settings, field)
    return values


def _plain(value: object) -> object:
    """A loaded value as YAML spells it: a path is its text, in lists too."""
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, list | tuple):
        return [_plain(item) for item in value]
    return value


@needs_production
@pytest.mark.parametrize("name", sorted(IMAGE_CONFIGS))
def test_each_config_loads_through_its_reader(
    name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = _image_configs(tmp_path) / name
    if name == "services.yaml":
        values = _services_values(path, monkeypatch)
        assert values["gkb_compaction_target_mib"] == 256
        assert values["vessel_report_max_artifact_bytes"] == 402653184
    elif name == "embedding-models.yaml":
        from geonemo.knowledge.embedding_models import load_profiles

        profiles = [profile.id for profile in load_profiles(path)]
        assert profiles == ["clay-s2", "nemotron-vl", "local-fixture"]
    elif name == "inference-gateways.yaml":
        from geonemo.knowledge.inference_gateways import InferenceGateways

        gateways = InferenceGateways.from_file(SimpleNamespace(store=None), path).gateways
        assert set(gateways) == {
            "local-clay",
            "local-embeddings",
            "nvidia-build",
            "nvidia-inference",
        }
    elif name == "mcp-production-scope.json":
        from geonemo.mcp.scope import ToolScope

        assert ToolScope.from_file(path).capabilities == {"gkb.write"}
    elif name == "nemo-platform-job-capabilities.json":
        from geonemo.tools.platform_jobs import PlatformJobCapabilities

        assert PlatformJobCapabilities.from_file(path).platform_version == "0.5.0"
    elif name == "retrieval.example.json":
        from geonemo.knowledge.embedding_retrieval.deployment import load_config

        assert load_config(path).collections == ["imagery"]
    elif name == "agent-inference-transport.json":
        assert json.loads(path.read_text())["contract"] == "geonemo-direct-inference/v1"
    elif name == "direct-inference-api-transition.json":
        assert json.loads(path.read_text())["approved_findings"]
    elif name == "production-gpu-controls.json":
        assert set(json.loads(path.read_text())) == {"operator_access", "operator_user_ids"}
    elif name == "admin.env.example":
        lines = [line for line in path.read_text().splitlines() if line and line[0] != "#"]
        assert lines and all("=" in line for line in lines)
    else:
        assert isinstance(yaml.safe_load(path.read_text()), dict)
