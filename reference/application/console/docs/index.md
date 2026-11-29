<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Console

The console (`reference/application/console/`) is the reference web application: a Next.js
interface over the versioned API. It has pages for the catalog, embeddings, the knowledge
base, agents, runs, vessel reports, ingest, telemetry, status and settings. It is not a
Python part: it has no registration in the server and reaches data only through the API,
using TypeScript types generated from `contracts/openapi/v1.json`
({doc}`/contribute/contracts`). See {doc}`/architecture/applications` for how it fits.

```{toctree}
:maxdepth: 1

embedding-workspace
```
