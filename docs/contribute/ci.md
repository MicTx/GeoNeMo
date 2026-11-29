<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Continuous integration

What the CI checks, by component, and how to change it. The jobs are defined in each
component's `.gitlab-ci.yml`; this page describes what they verify.

CI protects a small set of outcomes while features change: startup and readiness,
authentication, API and MCP usability, durable jobs, canonical knowledge and a compatible
upgrade. Update a feature's synthetic fixtures in the same change as the feature. There is
no coverage percentage and no wall-clock gate.

## Repository checks (root)

| Job | Checks |
|---|---|
| `migration_contract` | The rendered pipelines are current, every lock matches its `pyproject.toml`, every tracked source file has an SPDX header, Ruff on `ci/` and `tests/`, and the root unit tests |
| `toolkit_standalone` | In a copy without `packs/` and `reference/`: import rules, the pipeline rendered without parts, the Toolkit's lint, tests, OpenAPI command, contract files and wheel builds |
| `docs_build` | The strict documentation build |
| `published_diagrams` | `docs/diagrams/published.py --check` |
| `design_diagrams` | `docs/diagrams/build.py --check` |
| `dependency_approval` | Every package in every lock is listed in `ci/dependencies.toml`, and a merge request does not grow its baseline; `delivery_ready` needs it |
| `sbom` | The software bill of materials from the lock files |

## Server (`server:` jobs)

| Job | Checks |
|---|---|
| `python_lint`, `python_unit` | Ruff, and the complete offline Python suite of the server and parts, from `uv.lock` |
| `client_python311` | The typed client on Python 3.11 |
| `openapi_contract`, `compose_contract` | The OpenAPI byte check and compatibility policy, and rendered Compose for every stack |
| `python_packages` | Wheel builds for the server, parts, client and MCP server |
| `skills_release_contract` | The skills catalog the MCP wheel and server image embed |
| `console_validate`, `console_browser` | The console's checks, and browser tests against its packaged image |
| `container_smoke` | A disposable stack with PostgreSQL and the NeMo Platform, and the integration tests that need them |
| `upgrade_rehearsal` | An upgrade from the last qualified release image, with rollback |
| `pipeline_contract` | The Sentinel ingest pipeline's CPU suite |

Image builds for the Clay runtime and the S2 worker run when runtime, dependency, shared
configuration, CI or unclassified paths change; they check imports, CUDA build support and
gateway configuration without GPUs or providers. `GEONEMO_CI_FULL_CHECKS=1` forces them.

Required integration tests fail the job on a missing report, zero collected tests or a
skipped required case. Setup failures are reported apart from test failures.

## Skills (`skills:` jobs)

| Job | Checks |
|---|---|
| `skills_spec`, `skillspector` | Agent Skills specification validation and a static security scan |
| `skills_install` | A clean install with the Skills CLI matches the canonical packages |
| `package_contracts`, `skill_scripts` | Package layout, runtime-boundary guards, script tests and smoke runs |
| `skill_contracts` | Scenario scoring, mutation checks and tool-call validation against the pinned catalog |
| `catalog_artifact_image` | The data-only catalog image |

A scheduled or manual live-agent signal exists but never blocks. Optional parts add the same
jobs for their own skills from `skills/ci/part-skills.yml`.

## Native agents (`nemo:` jobs)

Present only while `reference/orchestration/nemo/` is. They check the Python contract, build the
toolchain and runtime images, package every discovered agent against the shared runtime, and
enforce image size limits. They make no model call.

## Change the pipeline

Edit the job definitions in a component's `.gitlab-ci.yml` or an optional part's
`ci/server.yml`, then render the includes and keep them with the change:

```bash
python ci/render_pipelines.py
python ci/render_pipelines.py --check
python -m unittest discover -s tests
```

`ci/pipelines/*.yml` are generated; `migration_contract` rejects stale ones. A job that
needs a part runs only while the part's folder exists, tested with `[ -d <folder> ]` in its
script, and the renderer adds a part's jobs only while its file exists. After adding or
removing a part, render again.

## Run the checks locally

`sh ci/validate.sh <target>` runs a component's offline checks. See {doc}`testing`.
`ci/server/select_checks.py` decides which expensive image checks a change needs;
unknown or empty diffs select them.
