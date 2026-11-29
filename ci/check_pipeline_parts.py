# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check that the pipeline needs no optional part that is not here (design section 2.7).

ci/check_standalone.sh renders the pipeline in a copy of the checkout without packs/ and
reference/ and runs this check there. It reads the root .gitlab-ci.yml, each file
it includes and the rendered ci/pipelines/ files, and fails when:

- an include names a file that is not here and its rules may still select it: a rule
  without `exists`, or one whose `exists` names a file that is here;
- a job needs a job that is not defined and the need is not optional, or depends on one
  that is not defined;
- a job's script names a path in an optional part that is not here (packs/<name> or
  reference/<area>/<name>), and the job never tests that path, or a folder above it from
  the pack or reference area down (packs/<name>, reference/<area>), is here.

A job tests a path with `[ -d PATH ]`, `[ -f PATH ]` or `[ -e PATH ]`, negated or not, or
with the same test of a loop variable in `for VARIABLE in PATH ...; do`. The test must be
in the same job, but the check does not follow the script's order or branches: a job that
tests a part anywhere passes (decision P172). It reads only the jobs' own scripts, not the
helper scripts they run; the jobs that build or run the server image still need the parts
the image installs (decision P173).

    python3 ci/check_pipeline_parts.py
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import yaml

try:
    from ci.render_pipelines import resolve
except ModuleNotFoundError:  # run as a script
    from render_pipelines import resolve

ROOT = Path(__file__).resolve().parents[1]
# Top-level keys of a GitLab CI file that are not jobs.
KEYWORDS = {"default", "include", "stages", "variables", "workflow"}
SCRIPTS = ("before_script", "script", "after_script")
# A path in an optional part's folder, or the folder itself.
PART_PATH = re.compile(r"(?<![\w.$-])((?:packs|reference)(?:/[\w.*-]+)*)(?![\w-])")
# A presence test of one path: [ -d PATH ], [ ! -f "PATH" ], test -e PATH.
TEST = re.compile(r"(?:\[|\btest)\s+(?:!\s+)?-[def]\s+\"?([^\"\s\]]+)\"?")
LOOP = re.compile(r"\bfor\s+(\w+)\s+in\s+(.*?)\s*;?\s*\bdo\b", re.S)


def _present(root: Path, path: str) -> bool:
    path = path.lstrip("/")
    return any(root.glob(path)) if "*" in path else (root / path).exists()


def may_include(root: Path, include: str | dict) -> bool:
    """Whether GitLab may select a local include, by its rules' first match.

    A rule whose `exists` names only files that are not here cannot match. Any other rule
    may match; one that can only be `exists` and `when: never` excludes the file for sure.
    """
    if isinstance(include, str) or "rules" not in include:
        return True
    for rule in include["rules"]:
        exists = rule.get("exists")
        if exists is not None:
            paths = exists.get("paths", []) if isinstance(exists, dict) else exists
            paths = [paths] if isinstance(paths, str) else paths
            if not any(_present(root, path) for path in paths):
                continue
        if rule.get("when") == "never":
            if set(rule) <= {"exists", "when"}:
                return False
            continue
        return True
    return False


def load_pipeline(root: Path) -> tuple[dict[str, dict], list[str]]:
    """The jobs of the root pipeline and its includes that are here, and include problems."""
    config = yaml.safe_load((root / ".gitlab-ci.yml").read_text())
    problems = []
    merged = dict(config)
    includes = config.get("include", [])
    for include in [includes] if isinstance(includes, (str, dict)) else includes:
        local = include if isinstance(include, str) else include.get("local")
        if local is None:
            continue
        path = root / local.lstrip("/")
        if not may_include(root, include):
            continue
        if not path.is_file():
            problems.append(f"the root pipeline may include {local}, which is not here")
            continue
        merged.update(yaml.safe_load(path.read_text()) or {})
    jobs = {
        name: resolve(merged, name)
        for name, value in merged.items()
        if name not in KEYWORDS and not name.startswith(".") and isinstance(value, dict)
    }
    return jobs, problems


def _lines(job: dict) -> str:
    """A job's script text without its comment lines."""
    commands = []
    for key in SCRIPTS:
        value = job.get(key, [])
        for command in [value] if isinstance(value, str) else value:
            commands.extend(
                line for line in str(command).splitlines() if not line.lstrip().startswith("#")
            )
    # Continued lines belong to one command.
    return "\n".join(commands).replace("\\\n", " ")


def _tested(text: str) -> set[str]:
    """The paths a job's script tests for presence, directly or through a loop variable."""
    tested = set()
    operands = set(TEST.findall(text))
    for operand in operands:
        tested.add(operand.rstrip("/"))
    for variable, values in LOOP.findall(text):
        if {f"${variable}", f"${{{variable}}}"} & operands:
            tested.update(value.strip("'\"").rstrip("/") for value in values.split())
    return tested


def _covered(path: str, tested: set[str]) -> bool:
    """Whether a tested path shows the part holding this path is here.

    A test of packs/ or reference/ alone covers only itself: it does not show that a given
    pack or reference area is here.
    """
    parts = path.rstrip("/").split("/")
    for test in tested:
        above = test.split("/")
        if above == parts or (len(above) >= 2 and parts[: len(above)] == above):
            return True
    return False


def part_folder(path: str) -> str:
    """The optional part a path is in: packs/<name> or reference/<area>/<name>.

    A shorter path (packs, reference/<area>) is its own folder. Paths a job writes, such as
    a build's output, need not exist; their part's folder must.
    """
    parts = path.rstrip("/").split("/")
    return "/".join(parts[: {"packs": 2, "reference": 3}[parts[0]]])


def _here(root: Path, path: str) -> bool:
    folder = part_folder(path)
    if "*" in folder:
        return any(root.glob(folder))
    return (root / folder).exists()


def problems(root: Path = ROOT) -> list[str]:
    jobs, found = load_pipeline(root)
    for name, job in jobs.items():
        for need in job.get("needs", []):
            if isinstance(need, dict) and ("pipeline" in need or "project" in need):
                continue
            target, optional = (
                (need, False) if isinstance(need, str) else (need["job"], need.get("optional"))
            )
            if target not in jobs and not optional:
                found.append(f"{name} needs {target}, which is not defined")
        for target in job.get("dependencies", []):
            if target not in jobs:
                found.append(f"{name} depends on {target}, which is not defined")
        text = _lines(job)
        tested = _tested(text)
        for path in sorted(set(PART_PATH.findall(text))):
            if not _here(root, path) and not _covered(path, tested):
                found.append(f"{name} names {path}, which is not here, without testing for it")
    return found


def main() -> None:
    found = problems()
    for problem in found:
        print(problem, file=sys.stderr)
    if found:
        raise SystemExit(1)
    print("pipeline: no job needs a missing optional part")


if __name__ == "__main__":
    main()
