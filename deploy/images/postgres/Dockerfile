# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# PostgreSQL 16.15 with PostGIS 3.4.3. Historical embedding stores must be
# migrated and their typed objects retired by reviewed host-local administration
# before an existing database volume can use this image.
ARG GEONEMO_POSTGRES_BASE_IMAGE=imresamu/postgis:16-3.4@sha256:6da75969915039b7356058b4310d43fde88c275ada982c2dfee29da68445ff4d
FROM ${GEONEMO_POSTGRES_BASE_IMAGE}

# The PostGIS base carries PostgreSQL 16.4. Upgrade the core packages explicitly;
# removing an unrelated extension package must never downgrade the server binary.
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        postgresql-16=16.15-1.pgdg12+2 \
        postgresql-client-16=16.15-1.pgdg12+2 \
    && test "$(dpkg-query -W -f='${Version}' postgresql-16)" = '16.15-1.pgdg12+2' \
    && test "$(dpkg-query -W -f='${Version}' postgresql-client-16)" = '16.15-1.pgdg12+2' \
    && rm -rf /var/lib/apt/lists/*

COPY initdb/ /docker-entrypoint-initdb.d/
RUN chmod 0755 \
    /docker-entrypoint-initdb.d/01-service-databases.sh
