<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# AGENTS.md — GeoNeMo Toolkit

This monorepo is the GeoNeMo Toolkit. Read the component's AGENTS.md before editing it.
The server (geonemo-server) is built from core/, knowledge/ and tools/, each folder its
import package (geonemo.core, ...). packs/<name>/, reference/application/monitoring/ and
reference/orchestration/agent-service/ hold the optional parts it mounts. Each of those
folders keeps its tests in tests/ and its scripts in scripts/. The shipped configs and
deployment tooling are in deploy/.

The documentation site is built from docs/ (start at docs/index.md). Published sections
are listed in docs/conf.py. Each optional part keeps its pages in its own docs/ folder,
published when it has docs/index.md. The typed client is in contracts/client/ and the MCP
server is in core/mcp/. Portable procedures belong under skills/. Native agent behavior
and producer tools belong under reference/orchestration/nemo/. The console is in
reference/application/console/. Co-location does not broaden runtime permissions or make
backend implementation details public.

## Repository conventions

- Keep component Python environments and existing package/runtime contracts separate.
- Canonical GKB Markdown remains authoritative with one writer set per canonical root.
- Keep backing stores, host paths, credentials, and destructive administration private.
- Run tests offline by default.

## Server

- GKB projections in PostgreSQL are rebuildable from the canonical Markdown.
- Ordinary clients use the versioned API or the client package, never the backing stores.
- Destructive reset, migration, restore, reconciliation and deletion stay host-local
  administration commands, never remote tool APIs.
- The v1 deployment assumes a trusted network. It must not imply tenant isolation or
  expose destructive administration.
- Live service and production access, in tests or otherwise, needs explicit authorization.

## Dependencies

- Do not add third-party dependencies. That covers a new package in any `pyproject.toml`,
  `package.json` or requirements file, a new PEP 723 script dependency, and an upgrade or
  lock refresh that pulls in a package the lock did not hold.
- When a task seems to need one, stop and ask the user, naming the package and why. Use
  only what `ci/dependencies.toml` already lists until the user approves it.
- Keep the frozen baseline in `ci/dependencies.toml`. Add an `[[approved]]` entry
  only after the user approves the package and an issue records the approval.
  See docs/contribute/dependencies.md.

## Verification

Run focused checks, complete component offline suites, Ruff, package builds, Services
OpenAPI generation, and rendered Compose validation. Record unavailable integration
fixtures honestly; no skipped required check constitutes a pass.

## Documentation

Follow docs/contribute/writing-docs.md when writing or changing documentation. It states the
rules and how to build the site locally (strict Sphinx build, `uv run --project docs`).
