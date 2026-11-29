# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Triton Python backend for the pinned Clay Sentinel-2 profile."""

import os
from pathlib import Path

import triton_python_backend_utils as pb_utils

from geonemo.packs.clay.encoder import ClayEncoder


class TritonPythonModel:
    def initialize(self, args):
        self.encoder = ClayEncoder(
            Path(os.environ.get("CLAY_CHECKPOINT", "/weights/clay-v1.5.ckpt")),
            device=f"cuda:{args['model_instance_device_id']}",
        )

    def execute(self, requests):
        responses = []
        for request in requests:
            try:
                arrays = [
                    pb_utils.get_input_tensor_by_name(request, name).as_numpy()
                    for name in ("PIXELS", "TIME", "LATLON")
                ]
                result = self.encoder.encode(*arrays)
                responses.append(
                    pb_utils.InferenceResponse(
                        output_tensors=[pb_utils.Tensor("EMBEDDINGS", result)]
                    )
                )
            except (ValueError, AttributeError):
                responses.append(
                    pb_utils.InferenceResponse(
                        error=pb_utils.TritonError("invalid Clay input tensors")
                    )
                )
            except Exception:
                responses.append(
                    pb_utils.InferenceResponse(error=pb_utils.TritonError("Clay inference failed"))
                )
        return responses

    def finalize(self):
        del self.encoder
