<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Dependency locks and the software bill of materials

License and security scanners read GeoNeMo's locks. Every Python environment has its own
`uv.lock`, each skill script its own uv script lock, and the Console its
`package-lock.json`. These are the committed record of every package GeoNeMo installs.

CI also builds a CycloneDX 1.5 software bill of materials, `sbom.cdx.json`, from the same
locks: one file listing every package and the environments that use it. It is a job
artifact, not a committed file, so it cannot fall behind the locks.

## Locks

| Environment | Lock | Installed by |
|---|---|---|
| `server` | `uv.lock` | `uv sync` (the server and its parts, all extras) |
| `ingest-pipeline` | `packs/sentinel/pipelines/ingest/uv.lock` | `uv sync` |
| `docs` | `docs/uv.lock` | `uv run --project docs` |
| `skills-tests` | `skills/tests/environment/uv.lock` | `ci/setup.sh skills` |
| `agent-runtime` | `reference/orchestration/nemo/platform/runtime/uv.lock`, and `nvidia-platform.lock.toml` for the internal wheels | The runtime image |
| `s1-worker` | `packs/maritime/images/s1-worker/uv.lock` | `s1.Dockerfile` and the `s1_model_artifact` job |
| `s2-worker` | `packs/maritime/images/s2-worker/uv.lock` | `s2.Dockerfile` (the GPU wheels) |
| `skill-script:<path>` | Each `scripts/<script>.py.lock` | `uv run --locked --script` |
| `console` | `reference/application/console/package-lock.json` | `npm ci`. Development-only packages have `scope: optional` and `geonemo:npm-dev` in the SBOM |

The images install with pip's hash checking. Each Dockerfile runs `uv export` on its lock
to write the hashed requirements pip reads, so the lock is the only list of versions.

A skill script's lock is a uv lock named for its script, the name `uv run --script`
reads. Skills are deployed on their own, so their scripts keep this form.

The root `uv.lock` stays the server workspace's own lock. Holding every environment in it
needs uv's conflict declarations, and the result (9.6 MB) is over the project's 5 MB file
size push rule.

## Update a lock

Edit the environment's `pyproject.toml`, then relock it from the repository root:

```bash
uv lock --project packs/maritime/images/s1-worker
```

For a skill script, edit its inline metadata and run `uv lock --script <path>`.

CI's `migration_contract` job runs `ci/sbom.py --check-locks`, which fails when a
`uv.lock` no longer matches its `pyproject.toml`. `tests/test_sbom.py` fails when a
tracked lock is not one of the SBOM's sources, or when a Python lock is not a uv lock.

## The SBOM

The `sbom` CI job runs `ci/sbom.py`, offline, on every pipeline. Download it from the
job, or the latest from `main`:

```text
<project URL>/-/jobs/artifacts/main/raw/sbom.cdx.json?job=sbom
```

GitLab keeps the newest successful artifact on `main` past its 90-day expiry. To build it
locally, run `python3 ci/sbom.py`; the file is ignored by Git.

| Kind | Purl |
|---|---|
| PyPI package | `pkg:pypi/<name>@<version>`, with `repository_url` when from another index, such as PyTorch's CUDA wheels |
| npm package | `pkg:npm/<name>@<version>` |
| Git or archive source | `pkg:generic/<name>@<commit>`, with `vcs_url` or `download_url` (`claymodel`, `pytorch-toolbelt`) |
| Local cuGeo checkout | `pkg:generic/<name>@<commit>` records the cuGeo revision when a checkout is present. The worker image also records its revision. |
| Internal wheel | `pkg:generic/<name>@<version>` (`nemo-platform`, `geonemo-services-client`) |

The SBOM records no licenses: they come from each package's metadata, which scanners
read. [LICENSING.md](../../LICENSING.md) covers the license files in the repository.

## Not listed

| What | Why |
|---|---|
| The S2 worker's other Python packages | Installed into the AllenAI base image from ranges in `packs/maritime/images/requirements.txt`, so their versions come from the image |
| The NeMo agents' development environment | Installed from ranges in `reference/orchestration/nemo/pyproject.toml` |
| CI tool installs, such as the Skills CI jobs' pinned `pip install` lines | Tools that run the checks, not part of what GeoNeMo ships |
| Container base images and their OS and preinstalled packages | Pinned by digest in each `Dockerfile`'s `FROM` |
| The Milvus backend's Go build | `deploy/images/milvus-etcd-startup/` |
| Vendored code: the AllenAI detector, MapLibre | Listed in [LICENSING.md](../../LICENSING.md) |
