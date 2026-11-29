<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# GeoNeMo Skills repository instructions

## Authoritative skill source

For GeoNeMo workflows, use the canonical skills under this repository's `skills/`
directory, or an optional part's `skills/` folder: the vessel and Ship skills are in
`packs/maritime/skills/` and the agent-execution skill in
`reference/orchestration/templates/skills/`. Read the applicable `<skill-name>/SKILL.md`
before using its tools or scripts, and resolve its supporting references relative to that
skill directory.

The repository's skill files govern the workflow. Installed copies under
`.agents/skills` and MCP-published skill resources may describe older workflows;
do not substitute their instructions for the canonical repository skill. Do not
recreate `.agents` or install copied GeoNeMo skills here unless the user requests it.

## Service capabilities and local reports

Use the published GeoNeMo Services MCP tools for authoritative catalog reads,
detector execution, status, and complete result retrieval. Use the documented
Services media API for source-image retrieval when the local skill requires it.
Respect the actual service contracts and preserve exact result pages and provenance.

A single-scene Sentinel-2 ship-finding report defaults to the local visual report:
verified source imagery, hollow candidate circles, and a complete searchable table
with row-to-image navigation. Follow the canonical Sentinel-2 skill's local-rendering
workflow and use its bundled renderer. Keep generic reports and durable Ship knowledge
workflows for requests that specifically need those outputs.

If local visualization cannot complete, preserve the detector result and clearly
report the visualization as incomplete. A candidate count or table alone does not
complete an image-overlay report request.
