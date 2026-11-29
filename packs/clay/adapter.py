# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Typed Triton HTTP adapter; never represents multispectral chips as JPEGs."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import httpx
import numpy as np

from .preparation import PreparedChip
from .profile import (
    CHECKPOINT_SHA256,
    DIMENSION,
    MAX_BATCH,
    MODEL_NAME,
    SPACE_ID,
    validate_batch,
)


class ClayTritonAdapter:
    name = "clay-v1.5-s2-l2a-10band-256"
    dim = DIMENSION
    space_id = SPACE_ID

    def __init__(
        self,
        *,
        client: httpx.Client | None = None,
        request: Callable[[dict], httpx.Response] | None = None,
        max_batch_size: int = MAX_BATCH,
    ) -> None:
        """Client base URL, auth, and TLS are configured by the hosting service."""
        self.client = client
        self.request = request
        if (client is None) == (request is None):
            raise ValueError("provide exactly one Clay transport")
        if not 1 <= max_batch_size <= MAX_BATCH:
            raise ValueError("invalid Clay batch limit")
        self.max_batch_size = max_batch_size

    def embed_chips(self, chips: Sequence[PreparedChip]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for offset in range(0, len(chips), self.max_batch_size):
            batch = chips[offset : offset + self.max_batch_size]
            pixels = np.stack([chip.pixels for chip in batch])
            time = np.stack([chip.time for chip in batch])
            latlon = np.stack([chip.latlon for chip in batch])
            validate_batch(pixels, time, latlon)
            inputs = [
                {
                    "name": name,
                    "shape": list(array.shape),
                    "datatype": "FP32",
                    "data": array.ravel().tolist(),
                }
                for name, array in (("PIXELS", pixels), ("TIME", time), ("LATLON", latlon))
            ]
            body = {"inputs": inputs, "outputs": [{"name": "EMBEDDINGS"}]}
            if self.request is not None:
                response = self.request(body)
            else:
                assert self.client is not None
                response = self.client.post(f"/v2/models/{MODEL_NAME}/infer", json=body)
            response.raise_for_status()
            try:
                body = response.json()
            except ValueError:
                raise RuntimeError("invalid Clay response encoding") from None
            if not isinstance(body, dict):
                raise RuntimeError("invalid Clay response object")
            outputs = body.get("outputs", [])
            if (
                body.get("model_name") != MODEL_NAME
                or not isinstance(outputs, list)
                or len(outputs) != 1
            ):
                raise RuntimeError("unexpected Clay response model or outputs")
            output = outputs[0]
            if not isinstance(output, dict):
                raise RuntimeError("invalid Clay output object")
            if (
                output.get("name") != "EMBEDDINGS"
                or output.get("datatype") != "FP32"
                or output.get("shape") != [len(batch), DIMENSION]
            ):
                raise RuntimeError("unexpected Clay output contract")
            data = output.get("data", [])
            if not isinstance(data, list) or any(type(value) not in {float, int} for value in data):
                raise RuntimeError("invalid Clay output values")
            values = np.asarray(data, dtype=np.float32)
            if values.size != len(batch) * DIMENSION or not np.isfinite(values).all():
                raise RuntimeError("invalid Clay embedding values")
            vectors.extend(values.reshape(len(batch), DIMENSION).tolist())
        return vectors


class ClayEmbeddingAdapter:
    """Installed tensor codec used by the shared profile/connection service."""

    protocol = "triton-v2"
    path = f"/v2/models/{MODEL_NAME}/infer"
    timeout = 300.0
    # GPU admission for the locally hosted model (EmbeddingService.gpu_admission).
    gpu_model = "clay-v1.5"
    gpu_label = "Clay"
    # The Sentinel pack's input type that this adapter embeds (EmbeddingService.embed_chips).
    chip_input_type = "sentinel2"
    chip_label = "Sentinel-2"

    @staticmethod
    def unavailable_reason(settings) -> str | None:
        """Why the operator has not enabled locally hosted Clay, or None."""
        if settings.clay_enabled:
            return None
        return "Locally hosted Clay is not enabled by the service operator"

    @staticmethod
    def validate_profile(profile) -> None:
        if (
            profile.model_id != MODEL_NAME
            or profile.model_identity != "clay-v1.5"
            or profile.model_revision != CHECKPOINT_SHA256
            or profile.preprocessing_revision != SPACE_ID
            or profile.dimension != DIMENSION
            or profile.input_types != ["sentinel2"]
            or profile.max_batch_size > MAX_BATCH
        ):
            raise ValueError("Clay profile does not match the pinned tensor contract")

    @staticmethod
    def body(profile, values, *, is_query, images):
        from fastapi import HTTPException

        raise HTTPException(
            422, "Clay requires a verified Sentinel-2 SAFE source through /v1/retrieval"
        )

    def embed_chips(self, profile, chips, request):
        self.validate_profile(profile)
        for chip in chips:
            if chip.pixels.nbytes + chip.time.nbytes + chip.latlon.nbytes > profile.max_input_bytes:
                raise ValueError("Clay input exceeds the profile contract")
            if chip.provenance.get("space_id") != SPACE_ID:
                raise ValueError("Clay input preprocessing identity is invalid")
        return ClayTritonAdapter(
            request=request, max_batch_size=profile.max_batch_size
        ).embed_chips(chips)
