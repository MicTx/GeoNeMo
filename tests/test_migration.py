# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Regression checks for the migration's authority and archive boundaries."""

import copy
import io
import json
import os
import re
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import yaml
from optional_parts import AGENT_TEMPLATES, MARITIME_AGENTS, NEMO_RUNTIME, missing
from optional_parts import needs as needs_parts

from ci.fetch_release_inputs import source_tree
from ci.render_pipelines import (
    COMPONENT_CONFIGS,
    COMPONENT_DIRS,
    DELIVERY,
    DIAGNOSTIC,
    PART_CONFIGS,
    PART_PIPELINES,
    PART_TEMPLATES,
    PREPARATION,
    component_config,
    component_pipeline,
    job_name,
    part_jobs,
    render,
    resolve,
    rewrite,
)

ROOT = Path(__file__).resolve().parents[1]
NEMO = ROOT / "reference/orchestration/nemo"
SENTINEL_CI = ROOT / "packs/sentinel/ci/server.yml"


def target(need):
    return need if isinstance(need, str) else need["job"]


def present_parts():
    """The server CI files of the parts present (a checkout may leave any part out)."""
    return [relative for relative in PART_CONFIGS["server"] if (ROOT / relative).is_file()]


def part_job_names(relative):
    """The server jobs of a part's ci/server.yml, by their rendered names."""
    config = yaml.safe_load((ROOT / relative).read_text())
    return {job_name("server", name) for name in config if not name.startswith(".")}


class MigrationTests(unittest.TestCase):
    @staticmethod
    def selected_rule(job, environment):
        for rule in job["rules"]:
            expression = rule.get("if")
            if expression is None:
                return rule
            expression = (
                re.sub(r"\$([A-Z_]+)", lambda match: repr(environment.get(match[1])), expression)
                .replace("&&", " and ")
                .replace("||", " or ")
            )
            expression = re.sub(r"\bnull\b", "None", expression)
            if eval(expression, {"__builtins__": {}}, {}):
                return rule
        return {"when": "never"}

    @staticmethod
    def runs(job, environment):
        """Whether the job's rules add it to a pipeline in this environment."""

        def match(value, pattern):
            return value is not None and re.search(pattern, value) is not None

        for rule in job["rules"]:
            expression = rule.get("if")
            if expression is not None:
                expression = re.sub(
                    r"\$([A-Z_]+) =~ /((?:[^/\\]|\\.)*)/",
                    lambda m: f"match({environment.get(m[1])!r}, {m[2]!r})",
                    expression,
                )
                expression = re.sub(
                    r"\$([A-Z_]+)", lambda m: repr(environment.get(m[1])), expression
                )
                expression = expression.replace("&&", " and ").replace("||", " or ")
                expression = re.sub(r"\bnull\b", "None", expression)
                if not eval(expression, {"__builtins__": {}, "match": match}, {}):
                    continue
            return rule.get("when", "on_success") != "never"
        return False

    @staticmethod
    def server_and_part_jobs():
        # Image jobs live in the server pipeline or in their parts' CI files.
        jobs, _ = component_pipeline("server")
        return {**jobs, **part_jobs()}

    @staticmethod
    def present_jobs(by_part):
        """The job names of the parts that are here (design section 2.7)."""
        return {name for part, names in by_part.items() if not missing(part) for name in names}

    @staticmethod
    def lease_scripts():
        # The server's and the parts' scripts that take or release image build leases.
        names = set()
        for base in ("ci/server", "packs", "reference/application"):
            for directory, subdirectories, files in os.walk(ROOT / base):
                subdirectories[:] = [
                    d for d in subdirectories if not d.startswith(".") and d != "node_modules"
                ]
                for file in files:
                    if file.endswith(".sh"):
                        text = (Path(directory) / file).read_text(errors="replace")
                        if "reuse-image.sh" in text or "image-control.sh" in text:
                            names.add(file)
        return names

    @needs_parts(MARITIME_AGENTS, AGENT_TEMPLATES)
    def test_native_roles_exclude_wildfire_drafts(self):
        orchestration = NEMO.parent
        names = {
            path.parent.name
            for root in ("templates/agents", "maritime/agents")
            for path in (orchestration / root).glob("*/agent.yaml")
        }
        self.assertEqual(len(names), 7)
        self.assertFalse(any("fire" in name for name in names))
        self.assertFalse((orchestration / "templates/examples/wildfire-dashboard").exists())

    def test_archive_cannot_escape_target(self):
        for name, kind in (
            ("source/../../escape", tarfile.REGTYPE),
            ("source/link", tarfile.SYMTYPE),
        ):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as temp:
                data = io.BytesIO()
                with tarfile.open(fileobj=data, mode="w:gz") as archive:
                    entry = tarfile.TarInfo("source")
                    entry.type = tarfile.DIRTYPE
                    archive.addfile(entry)
                    entry = tarfile.TarInfo(name)
                    entry.type = kind
                    entry.linkname = "/etc/passwd" if kind == tarfile.SYMTYPE else ""
                    archive.addfile(entry)
                with self.assertRaises((ValueError, tarfile.FilterError)):
                    source_tree(data.getvalue(), Path(temp) / "input", "a" * 40)
                self.assertFalse((Path(temp).parent / "escape").exists())

    def test_archive_records_exact_revision_without_overwriting(self):
        data = io.BytesIO()
        with tarfile.open(fileobj=data, mode="w:gz") as archive:
            entry = tarfile.TarInfo("source/SKILL.md")
            entry.size = 5
            archive.addfile(entry, io.BytesIO(b"skill"))
        with tempfile.TemporaryDirectory() as temp:
            target = Path(temp) / "input"
            source_tree(data.getvalue(), target, "a" * 40)
            self.assertEqual((target / "SKILL.md").read_bytes(), b"skill")
            self.assertEqual((target / "REVISION").read_text().strip(), "a" * 40)
            with self.assertRaises(ValueError):
                source_tree(data.getvalue(), target, "b" * 40)

if __name__ == "__main__":
    unittest.main()
