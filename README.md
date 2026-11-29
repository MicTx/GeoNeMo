<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# GeoNeMo Toolkit

The GeoNeMo Toolkit gives agents and applications governed access to geospatial knowledge, tools and skills through a versioned REST API and an MCP server. Optional packs add sensors and models, and a reference agent orchestration and a reference application show how to build on it.

| Folder | Holds |
|---|---|
| `core/` | The server core: API, access, events and the MCP server (`core/mcp`) |
| `knowledge/` | The geospatial knowledge: catalog, GKB, collection layers and retrieval |
| `tools/` | The tool-run engine and GPU job control |
| `packs/` | Optional packs: `clay`, `maritime`, `nemotron`, `sentinel` |
| `skills/` | Portable skills and their catalog |
| `reference/orchestration/` | The reference agent orchestration: `nemo`, `agent-service`, `maritime`, `templates` |
| `reference/application/` | The reference application: `console` and `monitoring` |
| `contracts/` | The typed client (`contracts/client`), the OpenAPI documents and the schemas |
| `deploy/` | Compose files, images, configs and the local development stack |
| `ci/` | Pipeline definitions and checks |
| `docs/` | The documentation site |

## Get started

The quickest way to see the Toolkit work is the tutorial,
[Find ships off a port](docs/get-started/similar-chips.md). On one NVIDIA GPU it takes
five days of public Sentinel-2 scenes of a port from pixels to an agent's answer: starting
from one example, the agent finds the image chips that show ships.

| Step | Command |
|---|---|
| Set up the repository | Clone, `uv sync`, prepare the release inputs |
| Build the pipeline image | `packs/sentinel/examples/similar-chips/build-pipeline-image.sh` |
| Download the scenes | `packs/sentinel/examples/similar-chips/fetch-scenes.py` |
| Embed the harbor on the GPU | `packs/sentinel/examples/similar-chips/embed-scenes.sh` |
| Serve it on the local stack | `packs/sentinel/examples/similar-chips/serve-table.sh` |
| Ask the question over MCP | `docs/examples/similar_chips_tour.py` |
| See the matches | `packs/sentinel/examples/similar-chips/show-matches.sh` |

It needs a CUDA 13 driver, Docker with the NVIDIA Container Toolkit, and read access to
the cuGeo repository. The tutorial starts from a fresh clone and holds every setup
command. The full path, with what each step needs, starts at
[docs/get-started/index.md](docs/get-started/index.md).

## Documentation

Build the site with `uv run --project docs sphinx-build -W --keep-going -n -b html docs docs/_build/html`
and open `docs/_build/html/index.html`. See `docs/contribute/docs.md`.

## Contributing and security

See [CONTRIBUTING.md](CONTRIBUTING.md). Report security vulnerabilities as described in [SECURITY.md](SECURITY.md).

## License

Licensed under the [Apache License 2.0](LICENSE); see also [NOTICE](NOTICE). [LICENSING.md](LICENSING.md) lists the licenses and notices of vendored third-party material.
