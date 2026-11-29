# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Nemotron's keys in the shared-retrieval configuration file (decision P133).

Retrieval composes these fields into its ``DeploymentConfig`` when the Nemotron part is
loaded, so the keys, their values and their checks are the same as before.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator


class RasterImageConfig(BaseModel):
    """Opt-in native TIFF display policy; no guessed bands, calibration or contrast."""

    model_config = ConfigDict(extra="forbid", strict=True)

    package_digest: str = Field(
        pattern=r"^cugeo-raster@sha256:[0-9a-f]{64}$",
        description=(
            "Digest of the raster image recipe package, in the form cugeo-raster@sha256:<64 "
            "hex digits>."
        ),
    )
    bands: list[int] = Field(
        min_length=1,
        max_length=3,
        description="Raster bands, numbered from 1, drawn into the image; one to three.",
    )
    windows: list[list[int]] = Field(
        min_length=1,
        max_length=256,
        description="Pixel windows to render, each a list of integers; up to 256.",
    )
    ranges: list[list[float]] = Field(
        min_length=1,
        max_length=3,
        description="Display range per band, each a list of numbers; one to three.",
    )

    @model_validator(mode="after")
    def qualified_recipe(self):
        self.contract()
        return self

    def contract(self):
        from .retrieval import raster_image_recipe

        return raster_image_recipe(self.package_digest, self.bands, self.windows, self.ranges)


def check_arguments(*, profile_id=None, text_chunk_chars=None, raster_recipe=None) -> None:
    """Text chunks and raster images need an enabled Nemotron profile."""
    if text_chunk_chars is not None and not profile_id:
        raise ValueError("text chunks require an enabled Nemotron profile")
    if raster_recipe is not None and not profile_id:
        raise ValueError("raster images require an enabled Nemotron profile")


class NemotronRetrievalSettings(BaseModel):
    nemotron_profile_id: str | None = Field(
        default=None,
        description=(
            "ID of the enabled Nemotron retrieval profile. Text chunks and raster images need it."
        ),
    )
    nemotron_text_chunk_chars: int | None = Field(
        default=None,
        ge=64,
        le=16384,
        strict=True,
        description=(
            "Characters per text chunk sent to the Nemotron model (64-16384). Needs a profile."
        ),
    )
    nemotron_raster: RasterImageConfig | None = Field(
        default=None,
        description=(
            "Native TIFF display policy for raster images: bands, windows and display ranges."
            " Needs a profile; unset, rasters are not embedded as images."
        ),
    )

    @model_validator(mode="after")
    def enabled_nemotron(self):
        check_arguments(
            profile_id=self.nemotron_profile_id,
            text_chunk_chars=self.nemotron_text_chunk_chars,
            raster_recipe=self.nemotron_raster,
        )
        return self

    def retrieval_arguments(self) -> dict[str, Any]:
        """The Nemotron model's arguments to ``composition.create_model_host``."""
        return {
            "nemotron_profile_id": self.nemotron_profile_id,
            "nemotron_text_chunk_chars": self.nemotron_text_chunk_chars,
            "nemotron_raster_recipe": (
                self.nemotron_raster.contract() if self.nemotron_raster else None
            ),
        }
