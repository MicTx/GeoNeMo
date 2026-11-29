---
name: geonemo-report-generation
description: Render an exact, bounded GeoNeMo result into deterministic Markdown and standalone HTML while preserving evidence hashes, provenance, limitations, warnings, uncertainty, and status. Use for general analysis reports or an explicitly requested generic format. Route default single-scene Sentinel-2 vessel reports to the sensor skill's local image-overlay workflow. Do not rerun analysis, fetch evidence, publish knowledge, or invent missing fields.
metadata:
  author: NVIDIA
---

<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# GeoNeMo report generation

Render the exact supplied result; do not reconstruct it from conversational memory.

## Route vessel reports

For an ordinary ship-finding or vessel report from one Sentinel-2 scene, use
`geonemo-sentinel-2-vessel-detection` and its bundled local image-overlay renderer. Pass the exact
run reference and all unchanged result pages; reuse completed detection rather than rerunning it.
The sensor workflow retrieves verified RGB source bands and produces hollow candidate circles,
a complete searchable table, row navigation, provenance, and a working local link. Do not replace
that report with this generic renderer if imagery or rendering fails; report visualization as
incomplete. If the sensor skill is unavailable, report that missing capability.

Use this generic renderer when the user explicitly requests generic Markdown/HTML and supplies
its bounded input manifest. A table-only or CSV request belongs to the producing workflow.
Durable Ship observations, historical analysis, and campaign reports belong to
`geonemo-ship-knowledge`; generic presentation may follow its exact output when requested.

## Workflow

1. Obtain one bounded result manifest and any authorized evidence files from the producing run.
   Materialize them in a new run-scoped staging directory beneath the user's current workspace.
2. Run `scripts/render_report.py render` locally with an explicit staging directory and existing,
   empty output directory beneath it. Pass the manifest and evidence descriptors through stdin.
3. Preserve source references, acquisition times, method/provider revisions, status, measurements
   and units, alternatives, confounders, limitations, warnings, truncation, and uncertainty.
4. Keep the staging and output directories under the agent user's ownership. Return the
   Markdown/HTML staging-relative paths, manifest hash, evidence hashes, and report hashes, and
   always give the user a client-native clickable link to the absolute local `report.html`. Do not
   upload, remotely host, or publish the report. State that rendering did not independently
   validate or publish the result.

Read [rendering policy](references/rendering-policy.md) and
[tool contracts](references/tool-contracts.md) before rendering.
For a complete bounded input, deterministic outputs, and replay command, read the
[worked example](references/examples.md).

## Safety boundary

The renderer is offline, follows no links, and only hashes explicitly listed regular files beneath
the staging directory. It writes fixed filenames beneath the supplied output directory. Never ask
it to read a service response, URL, secret, or arbitrary local path.
