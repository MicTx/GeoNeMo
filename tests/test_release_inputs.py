# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Monorepo source selection preserves component boundaries and exact revisions."""

import hashlib
import io
import shutil
import subprocess
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from ci.fetch_release_inputs import (
    build_locked_client,
    checkout_source,
    client_source,
    fetch,
    fetch_source,
    services_client,
    source_tree,
)

# The pipeline names the GitLab and the project; these stand in for its variables.
_GITLAB = patch.multiple(
    "ci.fetch_release_inputs",
    HOST="gitlab.example.test",
    PROJECT_PATH="group/project",
    PROJECT_ID="1",
)


def setUpModule():
    _GITLAB.start()


def tearDownModule():
    _GITLAB.stop()


def archive(files):
    data = io.BytesIO()
    with tarfile.open(fileobj=data, mode="w:gz") as bundle:
        for name, content in files.items():
            member = tarfile.TarInfo("source/" + name)
            member.size = len(content)
            bundle.addfile(member, io.BytesIO(content))
    return data.getvalue()


class ReleaseInputTests(unittest.TestCase):
    def test_monorepo_materializes_only_skills_component_and_revision(self):
        data = archive(
            {
                "skills/skills/geonemo-test/SKILL.md": b"canonical skill",
                "skills/README.md": b"skills package",
                "services/private.txt": b"not a Skills input",
                "agents/README.md": b"not a Skills input",
            }
        )
        with tempfile.TemporaryDirectory() as temporary:
            target = Path(temporary) / "skills-source"
            source_tree(data, target, "a" * 40, component="skills")
            self.assertEqual(
                (target / "skills/geonemo-test/SKILL.md").read_bytes(), b"canonical skill"
            )
            self.assertEqual((target / "REVISION").read_text(), "a" * 40 + "\n")
            self.assertFalse((target / "services").exists())
            self.assertFalse((target / "agents").exists())

    def test_monorepo_without_component_or_with_escape_is_rejected(self):
        for files in (
            {"services/file": b"wrong component"},
            {"skills/skills/../../../../escape": b"unsafe"},
        ):
            with self.subTest(files=files), tempfile.TemporaryDirectory() as temporary:
                with self.assertRaises((ValueError, tarfile.FilterError)):
                    source_tree(
                        archive(files), Path(temporary) / "input", "a" * 40, component="skills"
                    )

    def test_source_endpoint_uses_explicit_reviewed_project_without_fallback(self):
        with patch("ci.fetch_release_inputs.fetch", return_value=b"reviewed snapshot") as fetch:
            self.assertEqual(fetch_source("a" * 40, glab=True), b"reviewed snapshot")
            fetch.assert_called_once_with(
                "projects/1/repository/archive.tar.gz?sha=" + "a" * 40, glab=True
            )
        with self.assertRaises(ValueError):
            fetch_source("main", glab=True)

    def test_service_fixture_uses_the_same_monorepo_source_authority(self):
        with patch("ci.fetch_release_inputs.fetch", return_value=b"monorepo snapshot") as fetch:
            fetch_source("b" * 40, glab=True)
            fetch.assert_called_once_with(
                "projects/1/repository/archive.tar.gz?sha=" + "b" * 40, glab=True
            )


class ServicesClientTests(unittest.TestCase):
    LOCK = {
        "services_client_package": (
            "projects/1/packages/generic/"
            "geonemo-services-client/sha256-x/geonemo_services_client-0.3.0-py3-none-any.whl"
        ),
        "services_client_sha256": hashlib.sha256(b"reviewed wheel").hexdigest(),
    }

    def test_published_artifact_with_the_locked_digest_is_used(self):
        with (
            patch("ci.fetch_release_inputs.fetch", return_value=b"reviewed wheel"),
            patch("ci.fetch_release_inputs.build_locked_client") as build,
        ):
            self.assertEqual(services_client(self.LOCK, glab=True), b"reviewed wheel")
            build.assert_not_called()

    def test_missing_or_different_artifact_falls_back_to_the_locked_source(self):
        for outcome in (LookupError("404"), b"other bytes"):
            with (
                self.subTest(outcome=outcome),
                patch("ci.fetch_release_inputs.fetch", side_effect=[outcome]),
                patch(
                    "ci.fetch_release_inputs.build_locked_client", return_value=b"reviewed wheel"
                ),
            ):
                self.assertEqual(services_client(self.LOCK, glab=True), b"reviewed wheel")

    def test_locked_source_build_must_still_match_the_lock(self):
        with (
            patch("ci.fetch_release_inputs.fetch", side_effect=LookupError("404")),
            patch("ci.fetch_release_inputs.build_locked_client", return_value=b"drifted"),
            self.assertRaises(ValueError),
        ):
            services_client(self.LOCK, glab=True)

    def test_glab_error_body_is_not_treated_as_data(self):
        with (
            patch("subprocess.check_output", return_value=b'{"message":"404 Not found"}'),
            self.assertRaises(LookupError),
        ):
            fetch("projects/1/packages/generic/x", glab=True)

    def test_client_source_expands_only_the_client_package(self):
        data = archive(
            {
                "services/client/pyproject.toml": b"[project]",
                "services/client/src/geonemo_services_client/__init__.py": b"",
                "services/private.txt": b"not the client",
                "skills/README.md": b"not the client",
            }
        )
        with tempfile.TemporaryDirectory() as temporary:
            client = client_source(data, Path(temporary))
            self.assertEqual((client / "pyproject.toml").read_bytes(), b"[project]")
            self.assertEqual(sorted(p.name for p in Path(temporary).iterdir()), ["client"])
        with tempfile.TemporaryDirectory() as temporary, self.assertRaises(ValueError):
            client_source(archive({"services/private.txt": b"x"}), Path(temporary))


class LockedClientBuildTests(unittest.TestCase):
    LOCK = {
        "services_client_revision": "c" * 40,
        "services_client_version": "0.3.0",
        "services_client_source_date_epoch": 1791590400,
    }
    SOURCE = archive({"services/client/pyproject.toml": b'[project]\nversion = "0.3.0"\n'})

    def test_build_uses_pinned_tools_without_isolation_at_the_locked_epoch(self):
        calls = []

        def runner(command, *, check, env=None):
            calls.append((command, env))
            if "build" in command and "--outdir" in command:
                output = Path(command[command.index("--outdir") + 1])
                output.mkdir(parents=True)
                (output / "geonemo_services_client-0.3.0-py3-none-any.whl").write_bytes(b"wheel")

        with patch("ci.fetch_release_inputs.fetch_source", return_value=self.SOURCE) as fetch:
            self.assertEqual(build_locked_client(self.LOCK, glab=True, runner=runner), b"wheel")
            fetch.assert_called_once_with("c" * 40, glab=True, checkout=False)
        venv, install, build = (command for command, _ in calls)
        self.assertEqual(venv[1:3], ["-m", "venv"])
        self.assertEqual(install[-2:], ["build==1.5.0", "hatchling==1.32.4"])
        self.assertIn("--no-isolation", build)
        self.assertTrue(build[-1].endswith("client"))
        self.assertEqual(calls[2][1]["SOURCE_DATE_EPOCH"], "1791590400")

    def test_build_refuses_a_source_of_another_version_or_no_epoch(self):
        with patch("ci.fetch_release_inputs.fetch_source", return_value=self.SOURCE):
            for change in (
                {"services_client_version": "0.3.1"},
                {"services_client_source_date_epoch": 0},
            ):
                with self.subTest(change=change), self.assertRaises(ValueError):
                    build_locked_client(
                        {**self.LOCK, **change}, glab=True, runner=lambda *a, **k: None
                    )


@unittest.skipUnless(shutil.which("git"), "needs git to build a throwaway clone")
class CheckoutSourceTests(unittest.TestCase):
    """--from-checkout archives a locked revision from the clone's own objects."""

    def repository(self, root):
        def git(*arguments):
            return (
                subprocess.check_output(
                    ["git", "-C", str(root), *arguments],
                    env={
                        "GIT_CONFIG_GLOBAL": "/dev/null",
                        "GIT_CONFIG_SYSTEM": "/dev/null",
                        "GIT_AUTHOR_NAME": "t",
                        "GIT_AUTHOR_EMAIL": "t@example.invalid",
                        "GIT_COMMITTER_NAME": "t",
                        "GIT_COMMITTER_EMAIL": "t@example.invalid",
                        "PATH": "/usr/bin:/bin",
                    },
                )
                .decode()
                .strip()
            )

        git("init", "-q")
        (root / "skills/skills/geonemo-test").mkdir(parents=True)
        (root / "skills/skills/geonemo-test/SKILL.md").write_bytes(b"locked skill")
        (root / "services/client").mkdir(parents=True)
        (root / "services/client/pyproject.toml").write_bytes(b"[project]")
        git("add", "-A")
        git("commit", "-qm", "locked")
        return git("rev-parse", "HEAD")

    def test_locked_revision_comes_from_the_clone_without_gitlab(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "clone"
            root.mkdir()
            revision = self.repository(root)
            with (
                patch("ci.fetch_release_inputs.ROOT", root),
                patch("ci.fetch_release_inputs.fetch") as network,
            ):
                data = fetch_source(revision, glab=False, checkout=True)
                network.assert_not_called()
            target = Path(temporary) / "skills-source"
            source_tree(data, target, revision, component="skills")
            self.assertEqual(
                (target / "skills/geonemo-test/SKILL.md").read_bytes(), b"locked skill"
            )
            client = client_source(data, Path(temporary) / "client-input")
            self.assertEqual((client / "pyproject.toml").read_bytes(), b"[project]")

    def test_a_revision_missing_from_the_clone_is_refused(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.repository(root)
            with patch("ci.fetch_release_inputs.ROOT", root), self.assertRaises(LookupError):
                checkout_source("d" * 40)

    def test_checkout_mode_builds_the_client_without_the_published_artifact(self):
        lock = {
            "services_client_package": ServicesClientTests.LOCK["services_client_package"],
            "services_client_sha256": hashlib.sha256(b"reviewed wheel").hexdigest(),
        }
        with (
            patch("ci.fetch_release_inputs.fetch") as network,
            patch(
                "ci.fetch_release_inputs.build_locked_client", return_value=b"reviewed wheel"
            ) as build,
        ):
            self.assertEqual(services_client(lock, glab=False, checkout=True), b"reviewed wheel")
            network.assert_not_called()
            build.assert_called_once_with(lock, glab=False, checkout=True)
