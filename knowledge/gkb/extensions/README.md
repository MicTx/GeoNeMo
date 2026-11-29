<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# GKB extension schemas

This data-only registry pins the JSON Schemas that the GeoNeMo server recognizes in the
`extensions` of canonical GKB artifacts. It holds the Toolkit's own schema, `gkb.review/v1`.
Each pack pins its own in a manifest in the pack, such as `packs/maritime/schemas/`, and the
server image lists every installed part's manifest beside this one.

A promoted entry declares a namespaced key, a schema version, the schema file next to the
manifest and the SHA-256 of the schema's canonical compact JSON (sorted keys, no spaces),
which the loader recomputes:

```yaml
schema_registry: "1.0"
extensions:
  - namespace: example.geonemo/v1
    version: "1.0.0"
    schema: example.geonemo-v1.schema.json
    sha256: <lowercase-sha256>
```

Skills may propose schemas through review, but the server pins them here and never imports
skill packages, tool implementations or executable validators. Unknown namespaces are kept
and reported as unverified. To add a schema in a pack, see `docs/extend/gkb-extension.md`.
