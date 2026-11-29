# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Static model contracts, independent of gateway addresses and credentials."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from geonemo.client.embedding import EmbeddingSelection

__all__ = ["TOOLKIT_INPUT_TYPES", "EmbeddingProfile", "EmbeddingSelection", "load_profiles"]

# Inputs every deployment can embed. Packs add their own, such as Sentinel-2 chips
# (``PartRegistry.add_input_type``).
TOOLKIT_INPUT_TYPES = frozenset({"text", "image"})


def _input_types() -> frozenset[str]:
    from geonemo.core.parts import environment_parts

    return TOOLKIT_INPUT_TYPES | frozenset(environment_parts().input_types)


class EmbeddingProfile(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str = Field(min_length=1, max_length=128)
    name: str = Field(min_length=1, max_length=256)
    model_id: str = Field(min_length=1, max_length=256)
    model_identity: str = Field(min_length=1, max_length=256)
    model_revision: str = Field(min_length=1, max_length=256)
    preprocessing_revision: str = Field(min_length=1, max_length=256)
    dimension: int = Field(ge=1, le=4000)
    input_types: list[str] = Field(min_length=1)
    adapter: str = Field(min_length=1, max_length=128)
    distance: Literal["cosine", "dot", "euclid"] = "cosine"
    gateway_id: str | None = None
    # Operator-only configuration, never supplied by callers or private gateways.
    service_credential_env: str | None = Field(default=None, pattern=r"^GEONEMO_[A-Z0-9_]+$")
    max_batch_size: int = Field(default=16, ge=1, le=16)
    max_input_bytes: int = Field(default=8_000_000, ge=1, le=16_000_000)

    @model_validator(mode="after")
    def unique_inputs(self):
        if len(set(self.input_types)) != len(self.input_types):
            raise ValueError("duplicate embedding input types")
        unknown = sorted(set(self.input_types) - _input_types())
        if unknown:
            raise ValueError(f"unsupported embedding input types: {', '.join(unknown)}")
        if self.service_credential_env and not self.gateway_id:
            raise ValueError("service-hosted embeddings require a registered gateway")
        return self

    @property
    def space_id(self) -> str:
        contract = {
            "model": self.model_identity,
            "revision": self.model_revision,
            "preprocessing": self.preprocessing_revision,
            "input_types": sorted(self.input_types),
            "adapter": self.adapter,
            "dimension": self.dimension,
            "distance": self.distance,
        }
        return (
            "emb-"
            + hashlib.sha256(
                json.dumps(contract, sort_keys=True, separators=(",", ":")).encode()
            ).hexdigest()
        )

    def public(self):
        return {
            k: getattr(self, k)
            for k in (
                "id",
                "name",
                "model_id",
                "model_revision",
                "preprocessing_revision",
                "dimension",
                "input_types",
                "adapter",
                "gateway_id",
            )
        } | {"embedding_space_id": self.space_id}


def load_profiles(path: Path) -> list[EmbeddingProfile]:
    raw = yaml.safe_load(path.read_text())
    if not isinstance(raw, dict) or not isinstance(raw.get("profiles"), list):
        raise ValueError("embedding model configuration requires profiles")
    profiles = [EmbeddingProfile.model_validate(item) for item in raw["profiles"]]
    if len({profile.id for profile in profiles}) != len(profiles):
        raise ValueError("duplicate embedding profile identifiers")
    return profiles
