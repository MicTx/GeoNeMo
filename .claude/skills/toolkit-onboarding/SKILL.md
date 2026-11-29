---
name: toolkit-onboarding
description: Set up a fresh clone of the GeoNeMo Toolkit for development. Checks prerequisites, creates the workspace environment, assembles the local skills catalog, checks out and builds cuGeo for the Sentinel ingest pipeline when it is wanted, and verifies the result. Use when someone asks to set up, onboard to, or start developing in this repository. Do not use for deploying production, administering a running service, or using a deployed GeoNeMo service.
metadata:
  author: NVIDIA
---

<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# GeoNeMo Toolkit onboarding

Set up this repository on the user's machine, one step at a time. Run every command from the
repository root. Report each step's result before the next, and stop at the first failure
with its output and the likely cause.

## Rules

- Change nothing outside the repository and its ignored build folders. Do not install system
  packages, toolchains or global tools yourself: tell the user the command and let them run it.
- Do not commit, push, deploy, or start a stack on a shared host.
- Never print or store a credential. cuGeo is fetched with the user's own Git credentials;
  never put a token in `CUGEO_REPOSITORY`.
- Do not edit the cuGeo checkout. Both images verify the checkout selected for the build.

## 1. Ask what the user wants

Ask which of these they need, and do only those:

| Choice | Needs |
|---|---|
| Toolkit development (server, client, packs, tests) | Steps 2 to 4 |
| The local development stack | Steps 2 to 5 |
| The Sentinel ingest pipeline (cuGeo) | Steps 2 to 3, then 6 |
| The console | Steps 2 to 3, then 7 |

## 2. Check the prerequisites

```bash
git --version
python3.12 --version
uv --version
```

uv must be 0.12.5 or later. For the local stack, also `docker compose version` (Compose v2).
For the console, `node --version` (22). If one is missing, give the user the install link from
`docs/get-started/install.md` and wait.

## 3. Create the workspace environment

```bash
uv sync --locked --all-packages --extra dev --python 3.12
.venv/bin/geonemo-services --help
.venv/bin/python ci/import_rules.py
```

Use Python 3.12 even if uv offers a newer one. See `docs/contribute/dev-environment.md` for
the components that keep their own environments.

## 4. Verify toolkit development

A quick check, then the full offline suite CI runs for the server and its parts:

```bash
python3 -m unittest discover -s tests
.venv/bin/pytest -q core/tests
sh ci/validate.sh services
```

`docs/contribute/testing.md` lists the other suites. No test contacts a live service.

## 5. Prepare and start the local stack

```bash
sh ci/prepare-public-skills.sh
deploy/development/dev.sh up --build
deploy/development/dev.sh urls
```

Before `up`, ask whether other people's stacks run on this Docker host. If they do, the user
must choose a separate `COMPOSE_PROJECT_NAME`, ports and image tag first
(`docs/deploy/local-stack.md`). Stop the stack with `deploy/development/dev.sh down`.

## 6. Set up the Sentinel ingest pipeline

The local image builders fetch the latest cuGeo `main` from
`https://github.com/NVIDIA/cugeo.git`. Set `CUGEO_REPOSITORY` when using a
mirror. To build the L2A image for the port tutorial:

```bash
packs/sentinel/examples/similar-chips/build-pipeline-image.sh
```

For the L1B example, run
`packs/sentinel/examples/l1b-similarity/build-l1b-image.sh`. It fetches cuGeo
once, uses the same checkout for both images, and records the resolved
revision. Both image builds check their installed libraries. The tutorials
explain how to run the images on a CUDA 13 host.

For pipeline development, fetch the same public source into the local path
used by uv:

```bash
sh packs/sentinel/scripts/fetch-cugeo.sh
```

The default destination is `packs/sentinel/pipelines/cugeo/`. Use an existing
clean checkout for ongoing work. To fetch a fresh one, move the existing
checkout aside after checking for changes and confirming with the user.

Install the C toolchain, PROJ and libtiff headers, and the Rust toolchain
required by the fetched cuGeo source. Then run the CPU development checks:

```bash
sh ci/setup.sh pipeline
sh ci/validate.sh pipeline
```

For a native GPU development environment, follow the installation steps in
`packs/sentinel/pipelines/ingest/README.md`. They select the SDK required by
that cuGeo checkout.

## 7. Set up the console

```bash
(cd reference/application/console && npm ci)
sh ci/validate.sh console
```

## Finish

Summarize what was set up, what was skipped and why, and the commands that verified it.
Point the user to `AGENTS.md` and `CONTRIBUTING.md` for how changes are delivered.
