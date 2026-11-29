# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

FROM milvusdb/milvus@sha256:b9a5b6383c841d4b835ec348893f0d576df90066d7383b49939a50582ffa4aee
USER root
ENV NVIDIA_VISIBLE_DEVICES=void LD_PRELOAD="" DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends gcc-12 g++-12 pkg-config ca-certificates git && rm -rf /var/lib/apt/lists/*
RUN chmod -R a+rX /milvus/lib
