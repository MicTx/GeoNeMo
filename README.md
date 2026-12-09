<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# GeoNeMo Toolkit

English · [简体中文](README.zh-CN.md)

**Make your agent a Geospatial Agent.**

The GeoNeMo Toolkit turns general-purpose AI agents into Geospatial Agents. It gives them
the skills, knowledge, tools and agent designs to understand and act on geospatial data.
Compute-heavy workloads run on NVIDIA GPUs, so Geospatial Agents answer with low latency
and work at scale.

## Explore the documentation

<p>
  <a href="https://nvidia.github.io/GeoNeMo/"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/_static/buttons/documentation-dark.svg"><img src="docs/_static/buttons/documentation.svg" height="30" alt="Documentation"></picture></a>
  <a href="https://nvidia.github.io/GeoNeMo/get-started/index.html"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/_static/buttons/get-started-dark.svg"><img src="docs/_static/buttons/get-started.svg" height="30" alt="Get started"></picture></a>
  <a href="https://nvidia.github.io/GeoNeMo/get-started/similar-chips.html"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/_static/buttons/tutorial-dark.svg"><img src="docs/_static/buttons/tutorial.svg" height="30" alt="Tutorial"></picture></a>
  <a href="https://nvidia.github.io/GeoNeMo/architecture/index.html"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/_static/buttons/architecture-dark.svg"><img src="docs/_static/buttons/architecture.svg" height="30" alt="Architecture"></picture></a>
  <a href="https://nvidia.github.io/GeoNeMo/roadmap.html"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/_static/buttons/roadmap-dark.svg"><img src="docs/_static/buttons/roadmap.svg" height="30" alt="Roadmap"></picture></a>
</p>

## See it in the Agent Console

The Agent Console is the reference application for working with Geospatial Agents: launch
and observe agents, and browse the knowledge and reports they produce. Use the language selector in the
sidebar on desktop or in the header on mobile to switch between English and Simplified
Chinese. Your choice is saved in the browser; it does not translate records or change
requests in progress.

<p align="center">
  <a href="https://nvidia.github.io/GeoNeMo/use/gkb.html"><img src="docs/_static/screenshots/console-gkb-map.png" width="100%" alt="The Agent Console's GKB map: the footprints of findings over the San Francisco Bay Area, colored by the agent that produced them"></a>
</p>

Agents share what they find in the Geospatial Knowledge Base (GKB). Above, the Agent Console
maps findings over the San Francisco Bay Area, colored by the agent that produced them
(sample data). Each agent starts from a definition, below: its instructions, skills and
tools, ready to specialize and launch.

<p align="center">
  <a href="https://nvidia.github.io/GeoNeMo/architecture/orchestration.html"><img src="docs/_static/screenshots/console-agent-definitions.png" width="100%" alt="The Agent Console's agent definitions page, listing the vessel observer, fusion analyst and report generator definitions with their skills and tools"></a>
</p>

## What your agent gets

| It provides | What that is |
|---|---|
| **Skills** | Procedures that teach an agent to navigate large data corpora with complex analytical tools, loaded over MCP |
| **Knowledge** | A catalog with spatial and temporal search, map layers, georeferenced media and retrieval over embeddings. Agents collaborate through the Geospatial Knowledge Base (GKB): each publishes findings with evidence, and others read them and are notified of changes |
| **Tools** | GPU-accelerated tool runs as durable jobs, with admission and GPU time sharing across agents |
| **Agent designs** | A reference agent service on NeMo Platform, example agents, agent templates and the Agent Console |

Packs add sensors and models: Sentinel, Maritime (vessel detection), Clay and Nemotron.
Every call is limited by the caller's scopes, and agents never reach the stores behind the
API.

## From raw imagery to an answer

> This chip shows a ship. Which chips of these scenes look most like it? Record the answer as a finding.

<table>
  <tr>
    <td width="60%" align="center"><a href="https://nvidia.github.io/GeoNeMo/get-started/similar-chips.html"><img src="docs/_static/screenshots/similar-chips-port.jpg" width="480" alt="The harbor of Los Angeles and Long Beach on 4 October 2026, with the reference chip outlined in yellow"></a></td>
    <td><b>Raw imagery.</b> A Sentinel-2 image: large data showing a port and many ships. One reference chip, outlined in yellow, shows a ship.</td>
  </tr>
  <tr>
    <td width="60%" align="center"><a href="https://nvidia.github.io/GeoNeMo/get-started/similar-chips.html"><img src="docs/_static/screenshots/similar-chips-port-matches.jpg" width="480" alt="The same scene with the reference chip outlined in yellow and the similar chips outlined in blue"></a></td>
    <td><b>Search.</b> Geospatial Agents use the GeoNeMo MCP to search generated embeddings and find similar ships over multiple days. The similar chips are outlined in blue, on the scene of the first day.</td>
  </tr>
  <tr>
    <td width="60%" align="center"><a href="https://nvidia.github.io/GeoNeMo/get-started/similar-chips.html"><img src="docs/_static/screenshots/similar-chips-matches.png" width="480" alt="The reference chip and the fourteen chips most similar to it, each showing one or more ships"></a></td>
    <td><b>Answer.</b> The reference chip and the 14 most similar chips. Every one shows a ship.</td>
  </tr>
</table>

The agent records the answer as a finding in the GKB, with the chips as evidence. This is
the tutorial, [Find ships off a port](https://nvidia.github.io/GeoNeMo/get-started/similar-chips.html), and it runs
on one NVIDIA GPU. Contains modified Copernicus Sentinel data 2026.

## Connect to it

| Interface | Use it when | Guide |
|---|---|---|
| MCP server | An agent harness such as Codex, Cursor or Claude Code calls tools | [MCP](https://nvidia.github.io/GeoNeMo/use/mcp.html) |
| Skills | An agent needs the reviewed procedures for those tools | [Skills](https://nvidia.github.io/GeoNeMo/use/skills.html) |
| Python client (`geonemo-client`) | You write Python; includes integration test points | [Python client](https://nvidia.github.io/GeoNeMo/use/python-client.html) |
| REST API (`/v1`) | Your client is not Python, or you want the contract directly | [REST](https://nvidia.github.io/GeoNeMo/use/rest.html) |

## Get started

Start with the tutorial, [Find ships off a port](https://nvidia.github.io/GeoNeMo/get-started/similar-chips.html).
It starts from a fresh clone and holds every setup command.

It needs an NVIDIA GPU with a CUDA 13 driver, Docker with the NVIDIA Container Toolkit,
and read access to the [cuGeo repository](https://github.com/NVIDIA/cuGeo).
[Requirements](https://nvidia.github.io/GeoNeMo/get-started/requirements.html) lists what
each step needs.

Then pick a guide by goal:

| Goal | Guide |
|---|---|
| Call the REST API, connect an MCP harness, or use the Python client | [Use the Toolkit](https://nvidia.github.io/GeoNeMo/use/index.html) |
| Run, configure and secure the server | [Deploy](https://nvidia.github.io/GeoNeMo/deploy/index.html) |
| Write a pack, an MCP tool family, a skill or an agent | [Extend](https://nvidia.github.io/GeoNeMo/extend/index.html) |
| Look up a route, tool, setting or CLI command | [Reference](https://nvidia.github.io/GeoNeMo/reference/index.html) |

## How it fits together

Applications and agents connect to GeoNeMo through the Toolkit and services APIs. Packs
(optional plugins) can be built and loaded to enhance the default GeoNeMo functionality.

<img src="docs/diagrams/overview-dark.svg" width="100%" alt="GeoNeMo Toolkit overview: applications on top, the Toolkit and the agent orchestration side by side, each with its own API, and packs below the Toolkit">

## Find your way around the repository

| To work on | Open |
|---|---|
| The server (`geonemo-server`) | [`core/`](core/), [`knowledge/`](knowledge/), [`tools/`](tools/); the MCP server is in [`core/mcp/`](core/mcp/) |
| A sensor or model pack | [`packs/`](packs/): `clay`, `maritime`, `nemotron`, `sentinel` |
| A skill | [`skills/`](skills/) |
| Agents and how they run | [`reference/orchestration/`](reference/orchestration/) |
| The Agent Console and Monitoring | [`reference/application/`](reference/application/) |
| A client of the API | [`contracts/`](contracts/): the typed client, the OpenAPI documents and the schemas |
| A deployment or the local stack | [`deploy/`](deploy/) |
| The documentation | [`docs/`](docs/); [build it locally](docs/contribute/docs.md) |

## Contributing and security

See [CONTRIBUTING.md](CONTRIBUTING.md). Report security vulnerabilities as described in [SECURITY.md](SECURITY.md).

## License

The upstream GeoNeMo Toolkit remains licensed under the [Apache License 2.0](LICENSE);
see [NOTICE](NOTICE). [LICENSING.md](LICENSING.md) explains the separate
[PolyForm Noncommercial 1.0.0](LICENSE-PolyForm-Noncommercial-1.0.0.txt) grant for the
publisher’s original localization additions and lists third-party notices.
