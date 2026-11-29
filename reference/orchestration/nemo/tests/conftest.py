# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
from pathlib import Path

import pytest

from geonemo_agents.skills import EXPECTED_SKILLS

TEST_COMMIT = "a" * 40

COMPARISON_SCHEMA = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "type": "object",
    "additionalProperties": False,
    "required": [
        "protocol_revision",
        "answer",
        "observations",
        "interpretations",
        "uncertainties",
        "limitations",
    ],
    "properties": {
        "protocol_revision": {"const": "geonemo-change-vision/v1"},
        "answer": {"type": "string", "maxLength": 2000},
        **{
            name: {
                "type": "array",
                "maxItems": 20,
                "items": {"type": "string", "maxLength": 500},
            }
            for name in ("observations", "interpretations", "uncertainties", "limitations")
        },
    },
}

DETECTOR_SCHEMA = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "type": "object",
    "additionalProperties": False,
    "required": ["protocol_revision", "detections", "limitations"],
    "properties": {
        "protocol_revision": {"const": "geonemo-ship-detector/v2"},
        "detections": {
            "type": "array",
            "maxItems": 256,
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["box", "confidence"],
                "properties": {
                    "box": {
                        "type": "array",
                        "minItems": 4,
                        "maxItems": 4,
                        "items": {"type": "number", "minimum": 0, "maximum": 1},
                    },
                    "confidence": {"type": "number", "minimum": 0, "maximum": 1},
                    "length_m": {"type": "number", "exclusiveMinimum": 0},
                    "width_m": {"type": "number", "exclusiveMinimum": 0},
                    "orientation_deg": {
                        "type": "number",
                        "minimum": 0,
                        "exclusiveMaximum": 360,
                    },
                    "uncertainty_m": {"type": "number", "minimum": 0},
                },
            },
        },
        "limitations": {
            "type": "array",
            "maxItems": 20,
            "items": {"type": "string", "maxLength": 500},
        },
    },
}


@pytest.fixture
def skills_root(tmp_path: Path) -> Path:
    root = tmp_path / "bundle" / "skills"
    root.mkdir(parents=True)
    (root.parent / "REVISION").write_text(f"{TEST_COMMIT}\n", encoding="utf-8")
    for name in EXPECTED_SKILLS:
        skill = root / name
        (skill / "references").mkdir(parents=True)
        (skill / "SKILL.md").write_text(
            "---\n"
            f"name: {name}\n"
            f"description: Procedures for {name}.\n"
            "---\n"
            f"# {name}\n\nUse only exposed capabilities.\n",
            encoding="utf-8",
        )
        (skill / "references" / "provider-guidance.md").write_text(
            f"Versioned provider guidance for {name}.\n", encoding="utf-8"
        )
        if name == "geonemo-change-analysis":
            (skill / "references" / "vision-comparison-provider.md").write_text(
                "# Comparison provider\n\n"
                "Protocol revision: `geonemo-change-vision/v1`\n\n"
                "## System prompt (verbatim)\n\n"
                "```text\nComparison system prompt.\n```\n\n"
                "## Response JSON Schema\n\n"
                f"```jsonschema\n{json.dumps(COMPARISON_SCHEMA)}\n```\n",
                encoding="utf-8",
            )
        if name == "geonemo-ship-analysis":
            (skill / "references" / "ship-detector-provider.md").write_text(
                "# Detector provider\n\n"
                "Protocol revision: `geonemo-ship-detector/v2`\n\n"
                "## System prompt (verbatim)\n\n"
                "```text\nDetector system prompt.\n```\n\n"
                "## Response JSON Schema\n\n"
                f"```jsonschema\n{json.dumps(DETECTOR_SCHEMA)}\n```\n",
                encoding="utf-8",
            )
    return root
