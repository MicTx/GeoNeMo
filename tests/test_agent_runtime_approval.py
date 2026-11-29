# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Catch runtime changes that would publish releases rejected by Services."""

import hashlib
import json
import unittest
from pathlib import Path

from optional_parts import NEMO_RUNTIME, needs

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "deploy/configs/agent-inference-transport.json"
# Runtimes that published agent releases bundle: source revision -> SHA-256 of the set's
# file hashes (JSON, sorted keys). Services admits a release only while its complete set
# stays approved byte for byte, so a published set's hashes never change.
PUBLISHED_RUNTIMES = {
    "defa3593d8a29b71136c5dae677c13313d4bc27a": (
        "452346e19aea7940887de38216e20c32e9f0b500f6b6bd4187150c79fcb16268"
    ),
    "56e1ff5400ec238b72fb793a06fc30a87c8301e9": (
        "a79326608a9532d05a86ebaafb50e289c0e67a1af3a41c0cdfc98c55e40385e6"
    ),
    "8af65d89975618bbef94c6878dfe4bfc2c6db1d8": (
        "6c837976a57c8e7a94c374ad3b4df1fb5a87f63c28fed483755887453201c338"
    ),
    "888c5a3640b3604e8f72ca9773fd824fd7b739dd": (
        "e70c15d85baa421fddd4b0da48998c59d751f2a5e03ab025b97815c4ba4562c6"
    ),
    "c7da63a4c4c0cb27a0b871fa50fae49e405eaec6": (
        "e6fdb6a5afc9bd261417d615c5fe030c45ec6487027558093e35d823f686204e"
    ),
}


def fingerprint(files):
    return hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()


class RuntimeApprovalTests(unittest.TestCase):
    def test_every_approved_set_is_complete_and_published_sets_stay_approved(self):
        manifest = json.loads(MANIFEST.read_text())
        approved = [manifest, *manifest.get("additional_runtimes", [])]
        revisions = [runtime["source_revision"] for runtime in approved]
        self.assertEqual(len(revisions), len(set(revisions)))
        self.assertLessEqual(set(PUBLISHED_RUNTIMES), set(revisions[1:]))
        fingerprints = [fingerprint(runtime["files"]) for runtime in approved]
        # A set copied under a second revision approves nothing new and hides a lost set.
        self.assertEqual(len(fingerprints), len(set(fingerprints)))
        for runtime, digest in zip(approved, fingerprints, strict=True):
            with self.subTest(revision=runtime["source_revision"]):
                self.assertEqual(runtime["contract"], manifest["contract"])
                self.assertEqual(set(runtime["files"]), set(manifest["files"]))
                published = PUBLISHED_RUNTIMES.get(runtime["source_revision"])
                if published is not None:
                    self.assertEqual(digest, published, "a published runtime set changed")

    @needs(NEMO_RUNTIME)
    def test_current_agent_sources_match_the_primary_services_approval(self):
        manifest = json.loads(MANIFEST.read_text())
        sources = ROOT / "reference/orchestration/nemo"
        paths = {
            path.relative_to(sources).as_posix()
            for path in (sources / "src/geonemo_agents").rglob("*.py")
        } | {"src/sitecustomize.py"}
        self.assertEqual(set(manifest["files"]), paths)
        for path, expected in manifest["files"].items():
            with self.subTest(path=path):
                self.assertEqual(
                    hashlib.sha256((sources / path).read_bytes()).hexdigest(),
                    expected,
                    "Review runtime changes and update the Services approval before publishing",
                )
