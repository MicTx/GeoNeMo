---
name: geonemo-gkb-publish
description: Publish or assess durable GeoNeMo observations, inferences, assertions, corrections, superseding results, relationships, and evidence-backed measures. Use for explicitly authorized immutable GKB writes with stable idempotency or for deterministic historical baseline assessment. Do not use for transient notes, unauthenticated writes, or mutable replacement.
metadata:
  author: NVIDIA
---

<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# GeoNeMo GKB publishing

Publish only knowledge worth preserving. Contributions are immutable; corrections append an
artifact with `supersedes`.

## Workflow

1. Confirm the user requested durable publication and the run has explicit `gkb.write` authority.
   Research and reporting alone never imply write permission.
2. Exact-read consequential sources and any superseded target.
3. Choose `observation`, `inference`, or `assertion`. Preserve evidence, limitations, units,
   methods, confidence, valid time, geometry, `derived_from`, and opaque extensions.
4. For historical comparison, assemble finite compatible measures from exact-read artifacts and
   run `scripts/assess_measurements.py assess`. Treat incomplete history as an incomplete baseline.
5. Supply a stable idempotency key to the host's `gkb_publish` capability. Identical retries reuse
   it; conflicts fail closed. Never invent a new key to hide changed content.
6. Report the durable ID, content hash, idempotency disposition, indexing warnings, and any
   relations created. Never claim persistence after a failure.

Read [tool contracts](references/tool-contracts.md) before assessment or publication.

Read the [worked example](references/examples.md) to see deterministic assessment and an
explicitly authorized, idempotent publication while keeping draft and committed states distinct.

## Safety boundary

The assessment script is offline and accepts complete JSON values only. The host owns identity,
authorization, artifact validation/rendering, service access, and commits. Never place credentials
or service locations in a skill argument. Never synthesize trusted project identity or execution
provenance.
