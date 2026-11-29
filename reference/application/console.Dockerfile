# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

ARG GEONEMO_NODE_IMAGE=node:22.22.0-alpine3.23
FROM ${GEONEMO_NODE_IMAGE} AS dependencies
WORKDIR /app
COPY console/package.json console/package-lock.json ./
RUN npm ci

FROM ${GEONEMO_NODE_IMAGE} AS builder
WORKDIR /app
ENV NEXT_TELEMETRY_DISABLED=1
COPY --from=dependencies /app/node_modules ./node_modules
COPY console/ ./
RUN node scripts/collect-attribution.mjs /app /attribution
RUN npm run build

FROM ${GEONEMO_NODE_IMAGE} AS runtime
WORKDIR /app
ENV NODE_ENV=production \
    NEXT_TELEMETRY_DISABLED=1 \
    PORT=3100 \
    HOSTNAME=0.0.0.0
RUN addgroup -S geonemo && adduser -S -G geonemo geonemo
COPY --from=builder --chown=geonemo:geonemo /app/.next/standalone ./
COPY --from=builder --chown=geonemo:geonemo /app/.next/static ./.next/static
COPY --from=builder --chown=geonemo:geonemo /app/public ./public
COPY --from=builder --chown=geonemo:geonemo /app/LICENSE /app/NOTICE ./
COPY --from=builder --chown=geonemo:geonemo /attribution /usr/share/geonemo/console-attribution
USER geonemo
EXPOSE 3100
CMD ["node", "server.js"]
