<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Writing docs

This page is the guidance for anyone, human or agent, who writes or changes the GeoNeMo
Toolkit documentation. The delivery process is in
`CONTRIBUTING.md` and `AGENTS.md`, not here.

## Requirements

- The reader is a developer. Say what a thing is, how to use it and what to expect.
- One topic per page. Keep pages short. Use exact names, paths and commands.
- Architecture pages open with a diagram and explain what it shows.
- Task pages give prerequisites, steps and the expected result.
- Describe current behavior only. Leave out history, decision ids and plans. Planned work
  belongs on the Roadmap page.
- Write for an external reader: use placeholder hosts such as `services.example.com`, and
  never include credentials, internal hostnames or host paths.
- Use the names GeoNeMo, GeoNeMo Toolkit and GeoNeMo server. Use a retired name only where
  it is a literal command, import or variable.
- Prefer a generated table to a hand-written list. Reference pages are generated from the
  contracts, the settings and the parts lists; do not copy their values into prose.

## Where pages go

| Folder | Holds |
|---|---|
| `docs/get-started/` | Install from a checkout and make a first call |
| `docs/architecture/` | The parts, the runtime and the flows, each page opening with a diagram |
| `docs/use/` | Guides for integrators |
| `docs/deploy/` | Guides for operators |
| `docs/extend/` | Guides for extenders |
| `docs/contribute/` | Engineering guides for core contributors |
| `docs/reference/` | Generated reference pages |
| `<part>/docs/` | An optional part's own pages |
| `skills/skills/<skill>/` | A skill's pages |

Add every new page to the `toctree` of its section's `index.md`. How pages are collected
and built is in {doc}`docs`.

## Check before you push

- The strict build in {doc}`docs` passes with no warnings.
- `ci/marking/add_headers.py --dry-run` finds no missing SPDX header on a new `.md` or `.py`.
- Search the built HTML for internal hostnames and retired names.
