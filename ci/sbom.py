#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generate sbom.cdx.json: every package GeoNeMo uses, from every lock in the repository.

Each Python environment has its own uv.lock (design rule R6 keeps them separate), each
skill script its PEP 723 script lock, and the Console its npm lock. This script reads all
of them and writes one CycloneDX software bill of materials, so a scanner sees every
package and the environments that use it. CI's `sbom` job publishes it as an artifact;
it is not committed. See docs/licensing/sbom.md.

    python3 ci/sbom.py                  # write sbom.cdx.json (offline)
    python3 ci/sbom.py --check-locks    # fail when a uv.lock is out of date

Needs uv and Python 3.11 or later. Writing the SBOM reads only the locks. Checking the
locks may download the Python version a project requires.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import tomllib
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "sbom.cdx.json"
PYPI = "https://pypi.org/simple"
# Folders a checkout may hold that are not part of the repository.
UNTRACKED = {".git", ".venv", "node_modules", ".cache", "artifacts", ".build", "dist"}
UV_TEMPORARY = re.compile(r"^uv-.+\.lock$")
REQUIREMENT = re.compile(
    r"^\s*([A-Za-z0-9][A-Za-z0-9._-]*)(?:\[[^\]]*\])?==([^\s;\\]+)\s*(?:;[^\\]*)?\\?\s*$"
)


@dataclass(frozen=True)
class Source:
    """One locked environment."""

    environment: str
    kind: str  # "project", "script", "platform" or "npm"
    path: str
    note: str = ""


SOURCES = (
    Source("little-engine", "project", "models/LE", "LittleEngine Core and illustration extras"),
    Source("server", "project", ".", "geonemo-server and its parts, all extras"),
    Source("ingest-pipeline", "project", "packs/sentinel/pipelines/ingest", "all extras"),
    Source("docs", "project", "docs", "the documentation site: Sphinx, MyST and the client"),
    Source("skills-tests", "project", "skills/tests/environment"),
    Source("agent-runtime", "project", "reference/orchestration/nemo/platform/runtime"),
    Source("agent-runtime", "platform", "reference/orchestration/nemo/nvidia-platform.lock.toml"),
    Source("s1-worker", "project", "packs/maritime/images/s1-worker"),
    Source("s2-worker", "project", "packs/maritime/images/s2-worker"),
    Source("console", "npm", "reference/application/console/package-lock.json"),
)
SCRIPT_LOCKS = "**/scripts/*.py.lock"


@dataclass(frozen=True)
class Package:
    ecosystem: str  # "pypi", "npm" or "generic"
    name: str
    version: str
    url: str = ""  # a source other than the ecosystem's default registry
    development: bool = False

    @property
    def purl(self) -> str:
        name = quote(self.name, safe="/")
        purl = f"pkg:{self.ecosystem}/{name}@{quote(self.version, safe='')}"
        if self.ecosystem == "generic" and self.url:
            qualifier = "vcs_url" if self.url.startswith("git+") else "download_url"
            purl += f"?{qualifier}=" + quote(self.url, safe=":/@")
        elif self.ecosystem == "pypi" and self.url:
            purl += "?repository_url=" + quote(self.url, safe=":/")
        return purl


def normalize(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def tracked_locks() -> list[Path]:
    """Every lock Git tracks; every one on disk outside UNTRACKED without Git."""
    try:
        listed = subprocess.run(
            ["git", "ls-files", "-z", "--", "*.lock", "*package-lock.json"],
            cwd=ROOT,
            check=True,
            capture_output=True,
        ).stdout
        return sorted(ROOT / name.decode() for name in listed.split(b"\0") if name)
    except (OSError, subprocess.CalledProcessError):
        return sorted(
            path
            for path in ROOT.rglob("*")
            if path.is_file()
            and (path.name.endswith(".lock") or path.name == "package-lock.json")
            # uv's own temporary lock files, such as uv-setuptools-<hash>.lock.
            and not UV_TEMPORARY.match(path.name)
            and not UNTRACKED.intersection(path.relative_to(ROOT).parts)
        )


def script_sources() -> list[Source]:
    sources = []
    for lock in tracked_locks():
        if lock.match(SCRIPT_LOCKS):
            script = lock.with_suffix("").relative_to(ROOT).as_posix()
            sources.append(Source(f"skill-script:{script}", "script", script))
    return sources


def all_sources() -> list[Source]:
    """Every source here; the standalone toolkit check runs without packs/ and reference/."""
    return [
        source
        for source in (*SOURCES, *script_sources())
        if (ROOT / source.path).exists()
    ]


def export(arguments: list[str]) -> str:
    uv = shutil.which("uv")
    if not uv:
        raise SystemExit("uv is required: it exports the locked environments")
    return subprocess.run(
        [uv, "export", "--frozen", "--no-hashes", "--no-header", "--no-annotate", *arguments],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout


def registries(lock: Path) -> dict[tuple[str, str], str]:
    """(package, version) -> registry URL in a uv.lock, for packages not from PyPI."""
    data = tomllib.loads(lock.read_text(encoding="utf-8"))
    return {
        (normalize(package["name"]), package["version"]): package["source"]["registry"]
        for package in data["package"]
        if package.get("source", {}).get("registry", PYPI) != PYPI
    }


def python_packages(text: str, routes: dict[tuple[str, str], str]) -> list[Package]:
    packages = []
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith(("#", "--")):
            continue
        if " @ " in line:
            # A direct reference: a Git commit or an archive, not a package index.
            name, reference = (part.strip() for part in line.split(";")[0].split(" @ ", 1))
            reference = reference.rstrip("\\ ").strip()
            commit = re.search(r"\b([0-9a-f]{40})\b", reference)
            version = commit.group(1) if commit else reference.rsplit("/", 1)[-1]
            packages.append(Package("generic", normalize(name), version, reference))
            continue
        match = REQUIREMENT.match(line)
        if not match:
            raise SystemExit(f"cannot read requirement {line!r}")
        name, version = normalize(match.group(1)), match.group(2)
        packages.append(Package("pypi", name, version, routes.get((name, version), "")))
    return packages


def checkouts(project: Path) -> list[Package]:
    """Packages a project builds from a local cuGeo checkout outside it.

    --no-emit-local leaves them out of the export; they are listed here by the commit
    present in the checkout.
    """
    checkout = project.parent / "cugeo"
    if not (checkout / ".git").exists():
        return []
    revision = subprocess.check_output(
        ["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True,
    ).strip()
    lock = tomllib.loads((project / "uv.lock").read_text(encoding="utf-8"))
    return [
        Package("generic", normalize(package["name"]), revision)
        for package in lock["package"]
        if str(package.get("source", {}).get("directory", "")).startswith("../cugeo/")
    ]


def missing_checkouts(project: Path) -> list[str]:
    """The cuGeo checkout's directory sources that are absent.

    Only the cuGeo checkout may be absent; any other missing directory source is left for
    `uv lock --check` to report.
    """
    lock = project / "uv.lock"
    if not lock.is_file():
        return []
    missing = []
    for package in tomllib.loads(lock.read_text(encoding="utf-8")).get("package", []):
        directory = str(package.get("source", {}).get("directory", ""))
        if directory.startswith("../cugeo/") and not (project / directory).is_dir():
            missing.append(directory)
    return missing


def read(source: Source) -> list[Package]:
    if source.kind == "project":
        arguments = ["--directory", source.path, "--all-extras", "--all-groups"]
        if source.path == ".":
            arguments = ["--all-packages", "--all-extras", "--all-groups", "--no-emit-workspace"]
        else:
            # Not this repository's own packages: the docs environment installs the typed
            # client from the checkout, and the server's lock lists it.
            arguments += ["--no-emit-project", "--no-emit-local"]
        routes = registries(ROOT / source.path / "uv.lock")
        return python_packages(export(arguments), routes) + checkouts(ROOT / source.path)
    if source.kind == "script":
        routes = registries(ROOT / (source.path + ".lock"))
        return python_packages(export(["--script", source.path]), routes)
    if source.kind == "platform":
        # Internal wheels the agent runtime installs from GitLab, outside any index.
        lock = tomllib.loads((ROOT / source.path).read_text(encoding="utf-8"))
        return [
            Package("generic", "nemo-platform", lock["platform_release"]),
            # The client is this repository's own (contracts/client); the lock names its
            # package path on the pipeline's GitLab, not a download URL.
            Package("generic", "geonemo-services-client", lock["services_client_version"]),
        ]
    if source.kind == "npm":
        lock = json.loads((ROOT / source.path).read_text(encoding="utf-8"))
        packages = []
        for path, entry in lock["packages"].items():
            if not path or "version" not in entry or entry.get("link"):
                continue
            name = entry.get("name") or path.rsplit("node_modules/", 1)[-1]
            packages.append(
                Package("npm", name, entry["version"], development=bool(entry.get("dev")))
            )
        return packages
    raise ValueError(source.kind)


def render() -> str:
    found: dict[str, tuple[Package, set[str], bool]] = {}
    for source in all_sources():
        for package in read(source):
            key = package.purl
            entry = found.get(key)
            runtime = not package.development
            if entry:
                entry[1].add(source.environment)
                found[key] = (entry[0], entry[1], entry[2] or runtime)
            else:
                found[key] = (package, {source.environment}, runtime)
    components = []
    for purl in sorted(found):
        package, environments, runtime = found[purl]
        component: dict = {
            "type": "library",
            "bom-ref": purl,
            "name": package.name,
            "version": package.version,
            "purl": purl,
            "properties": [
                {"name": "geonemo:environment", "value": environment}
                for environment in sorted(environments)
            ],
        }
        if package.ecosystem == "npm" and not runtime:
            component["scope"] = "optional"
            component["properties"].append({"name": "geonemo:npm-dev", "value": "true"})
        if package.url and package.ecosystem == "generic":
            kind = "vcs" if package.url.startswith("git+") else "distribution"
            component["externalReferences"] = [{"type": kind, "url": package.url}]
        components.append(component)
    bom = {
        "bomFormat": "CycloneDX",
        "specVersion": "1.5",
        "version": 1,
        "metadata": {
            "tools": {
                "components": [{"type": "application", "name": "ci/sbom.py", "group": "geonemo"}]
            },
            "component": {
                "type": "application",
                "bom-ref": "geonemo",
                "name": "geonemo",
                "licenses": [{"license": {"id": "Apache-2.0"}}],
            },
            "properties": [
                {"name": "geonemo:source", "value": source.path}
                for source in all_sources()
            ],
        },
        "components": components,
    }
    return json.dumps(bom, indent=1, ensure_ascii=False) + "\n"


def check_locks() -> int:
    """`uv lock --check` for every uv project: each lock matches its pyproject.toml."""
    uv = shutil.which("uv")
    if not uv:
        raise SystemExit("uv is required to check the locks")
    failed = []
    for source in all_sources():
        if source.kind == "project":
            missing = missing_checkouts(ROOT / source.path)
            if missing:
                print(
                    f"{source.path}: skipped; the local checkout it builds from is absent "
                    f"({', '.join(missing)}). Its own job checks the lock with uv sync --locked."
                )
                continue
            result = subprocess.run([uv, "lock", "--check", "--project", source.path], cwd=ROOT)
            if result.returncode:
                failed.append(source.path)
    for path in failed:
        print(f"{path}: uv.lock is out of date; run uv lock --project {path}", file=sys.stderr)
    return 1 if failed else 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--check-locks", action="store_true", help="fail when a uv.lock is out of date"
    )
    parser.add_argument("--output", type=Path, default=OUTPUT, help="where to write the SBOM")
    args = parser.parse_args()
    if args.check_locks:
        return check_locks()
    text = render()
    args.output.write_text(text, encoding="utf-8")
    print(f"wrote {args.output} ({text.count('"bom-ref"') - 1} packages)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
