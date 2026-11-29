<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Maritime pack

The maritime pack (`pack:maritime`, requires the Sentinel pack) of the
GeoNeMo Toolkit. It is the
`geonemo-pack-maritime` distribution, imported as `geonemo.packs.maritime`.

| Path | Contents |
| --- | --- |
| `vessel_detection/`, `api/`, `gkb/` | The vessel tool family, its routes and the Ship GKB modules |
| `images/` | The S1 and S2 vessel worker images |
| `scripts/` | Release, acceptance and benchmark scripts |
| `compose/` | The pack's Compose overlay (`vessel-controller`, `vessel-storage-init`) and its mirrors of `deploy/` |
| `ci/` | The pack's server pipeline jobs (`ci/server.yml`), merged into the server pipeline while the pack is here |
| `docs/` | The pack's published pages, starting at [docs/index.md](docs/index.md) |
| `skills/` | `geonemo-sentinel-1-vessel-detection`, `geonemo-sentinel-2-vessel-detection` and `geonemo-ship-knowledge` |
| `tests/` | The pack's tests. `tests/skills/` applies the toolkit's skill package and contract checks to these skills, with their own contract tests and script smokes |
| `script_tests/` | Offline tests of each skill's scripts |
| `.gitlab-ci.yml` | The pack's skills CI, included by the root pipeline only when this file exists |

Install the skills from this folder's path, for example
`npx --yes skills@1.5.22 add <checkout>/packs/maritime --list`; `npx skills add <repository>`
installs only the toolkit's skills. The skills catalog image and the docs site include them
through the `skills:` key of its entry in the deployment's parts list. The docs site also
publishes the pack's `docs/`.
