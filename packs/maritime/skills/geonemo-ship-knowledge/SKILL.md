---
name: geonemo-ship-knowledge
description: Construct, validate, research, report, or explicitly publish durable GKB Ship observations from exact Sentinel vessel-detection runs and every exact result page. Use for durable observations, historical or campaign reports, exact lineage, and authorized publication. Route ordinary single-scene Sentinel-2 ship-finding reports to the sensor skill. Do not run detection, inspect imagery, track AIS, or publish without explicit gkb.write authority.
metadata:
  author: NVIDIA
---

<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# GeoNeMo Ship knowledge

Keep detector execution separate from deterministic knowledge construction.

An ordinary ship-finding report for one Sentinel-2 scene belongs to
`geonemo-sentinel-2-vessel-detection`, which defaults to a local image-overlay report. Hand it the
exact run and all unchanged result pages when already available; do not build an observation or
campaign report merely to present single-scene findings. If that skill is unavailable, report
the missing capability. Use this skill when durable observations, validation, historical analysis,
campaign reports, or publication are requested.

## Durable tasks

When the task envelope uses `geonemo-agent-execution/v1`, read the assigned
`geonemo-agent-execution` skill first. Use authoritative task context, atomically save discovery
with admitted tasks, wait on owned operation IDs, and commit an explicit execution outcome.
The former managed collection scheduler is retired; old `work_id`/workflow stages cannot resume.
Use exact domain tools within immutable scope and keep mission sequencing in task checkpoints.

## Workflow

For a regional acquisition-time assessment, follow
[regional missions](references/regional-missions.md). The regional procedure accepts exact saved
findings, preserves zero counts, compares identical footprints and detector profiles, and keeps
missing observations explicit. Its ordering differs from the campaign report below, whose
watermark describes processing completion.

1. Require one exact terminal `vessel-detection-run/v1` and every unchanged
   `vessel-detection-result/v1` page. Require cursor exhaustion, immutable page metadata, unique
   candidate IDs, and an aggregate length equal to `total`.
2. For a standalone durable finding, follow [saved findings](references/saved-findings.md) and run
   `scripts/build_ship_observation.py build-finding` without campaign identities. For campaigns,
   run `scripts/build_ship_observation.py build` with the exact bundle, campaign/work/region
   identities, additive limitations, and unchanged GKB idempotency key. Supply acquisition time or
   source geometry only from an authoritative exact catalog read for the same collection record.
3. Run `scripts/validate_ship_artifact.py validate` on a draft before publication, or
   `validate-exact-read` with `{artifact_id, artifact}` on a host exact read. Interpret only known
   namespaces and preserve unknown namespaces unchanged and opaque. Search is discovery only.
4. Run `scripts/build_ship_report.py build` over exact-read observations. Let the script derive the
   series, processing-time watermark, candidate sums, provenance strata, coverage qualification,
   exact lineage, and no-write commit plan. Never describe candidate sums as unique vessels.
5. Run `scripts/validate_ship_artifact.py validate-commit-plan` on the whole generated plan before
   publishing it. This recomputes report totals, content IDs, inline or chunked lineage, and plan
   integrity.
6. Publish a draft or commit-plan item only through the host GKB capability after confirming
   explicit `gkb.write` authority. Keep every idempotency key unchanged and report the receipt.
   Never claim persistence from a draft or commit plan.

The GeoNeMo server v1 result does not report acquisition time, analyzed footprint, observable coverage,
or partial analytical output. Do not invent these fields or substitute processing completion time
for acquisition time. Failed or cancelled detector runs are failures, not zero-count observations.

Read [Ship schemas](references/ship-schemas.md), [GKB contracts](references/gkb-contracts.md), and
[status semantics](references/status-semantics.md) before constructing durable knowledge. Read the
[worked example](references/examples.md) for an exact result-to-report workflow.

## Safety boundary

All scripts are offline, standard-library-only, bounded, one-shot JSON processors. GKB search,
exact read, authentication, conflict handling, and writes remain host-owned. Do not use search
snippets, prose, arbitrary files, or reconstructed detector output as authoritative input.
