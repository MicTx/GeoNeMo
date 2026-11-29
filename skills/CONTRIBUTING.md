<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Internal development

GeoNeMo welcomes ideas, bug reports, and feature requests as issues; maintainers
implement changes. See the [contribution policy](../CONTRIBUTING.md). The
instructions below are for maintainers.

Keep every skill independently understandable and installable. Skills own procedures, references,
evaluation inputs, and narrowly scoped deterministic utilities; the agent runtime owns model and
service access.

The contributor reference is [Write a skill](../docs/extend/write-a-skill.md).

## Repository contract

- Name each skill `geonemo-<name>`. Do not add compatibility aliases.
- Keep `SKILL.md` concise and trigger-rich. Move exact domain guidance into `references/`.
- Use `scripts/` only for deterministic, repeatedly useful work. Scripts are one-shot,
  noninteractive, bounded, network-free, and independently runnable from an installed package.
- Do not add model calls, service clients, credentials, agent/runtime composition, resident
  servers, FastMCP tool registration, persistent state, or imports between skills.
- Add positive activation, relevant safe-failure or missing-capability, and negative/decoy evals.
- Keep implementation tests under repository-level `script_tests/`, not inside installable skills.
- Update `skill-card.md` when permissions, dependencies, outputs, or risks change.
- Never add placeholder benchmarks or signatures.

## Verify and submit

Run the pinned validators from the README, affected script and subprocess tests, root contract
tests, and the strict documentation build. Refresh an adjacent PEP 723 lock whenever a
script dependency changes.

Use a concise issue, `<username>/<issue>-slug` branch, early draft merge request, and
`Closes #<issue>`. Describe activation changes, external capability assumptions, security impact,
evaluation coverage, and exact verification evidence.
