# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

FROM nvcr.io/nvidia/tritonserver:26.09-py3@sha256:350820308a0e62efbb22f9d4e5b29c970b7c7a54f7b275674e457e5fd8bab1a5

RUN python3 -m pip install --no-cache-dir torch==2.8.0 torchvision==0.23.0 \
      --index-url https://download.pytorch.org/whl/cu128 \
    && python3 -m pip install --no-cache-dir timm==1.0.22 einops==0.8.1 numpy==1.26.4
# Only the pinned source is installed; training dependencies are unnecessary.
RUN git clone https://github.com/Clay-foundation/model.git /opt/clay-source \
    && git -C /opt/clay-source checkout f14e698f3c237cabf8d28dec669a362d66625381 \
    && python3 -m pip install --no-cache-dir --no-deps /opt/clay-source
# The Clay pack's source as its import package (phase 5, #88); the Triton model imports
# geonemo.packs.clay.encoder.
COPY packs/clay /opt/geonemo/geonemo/packs/clay
COPY packs/clay/images/model_repository /models
COPY LICENSE NOTICE /opt/geonemo/
ENV PYTHONPATH=/opt/geonemo:/opt/tritonserver/backends/dali/wheel/dali CLAY_CHECKPOINT=/weights/clay-v1.5.ckpt
CMD ["tritonserver", "--model-repository=/models", "--strict-model-config=true", "--exit-on-error=true"]
