# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The deployment's Nemotron profile, for the pack's tests.

deploy/configs/embedding-models.yaml also holds profiles of other packs (Clay's Sentinel-2
input type), so the Nemotron entry is read alone and validated as a profile.
"""

from pathlib import Path

import yaml

from geonemo.knowledge.embedding_models import EmbeddingProfile

PROFILES = Path(__file__).resolve().parents[3] / "deploy/configs/embedding-models.yaml"


def configured_profile(profile_id="nemotron-vl"):
    raw = yaml.safe_load(PROFILES.read_text())
    return EmbeddingProfile.model_validate(
        next(item for item in raw["profiles"] if item["id"] == profile_id)
    )
