<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Internal development

GeoNeMo welcomes ideas, bug reports, and feature requests as issues; maintainers
implement changes. See the [contribution policy](../../../CONTRIBUTING.md). The
instructions below are for maintainers.

Keep agent roles narrow and preserve the boundaries in `AGENTS.md`. Behavioral procedures belong in
the skills; catalog, media, detector, renderer, and GKB implementations belong behind the
`geonemo-tools` MCP entrypoint.

Before review:

1. Discover every `*/agent.yaml` in the agent roots (`ci/validate_agent_catalog.py`); never add a hard-coded role switch or matrix.
2. Validate each native definition with the exact locked NeMo Platform loader.
3. Materialize an endpoint-free release tree from the exact commit in `skills.commit` and confirm it
   contains only assigned skills.
4. Export the bounded deterministic archive and run `nemo agents package` through the locked
   compatibility projection.
5. Run the unit/contract tests and, when relevant, direct local invocation with a fake provider.

Use `./scripts/geonemo-dev` in this checkout, or install the project and use `geonemo-agent` from an
independent producer repository. The portable `package` and `release` commands accept that
repository's `--pyproject`, pinned skills, registry, and optional digest-pinned Platform toolchain
image; contributors do not need a host `nemo` install when the toolchain image is supplied. These
are producer interfaces around the native packager and agent service API, not product APIs.
Persistent hosting and the console belong to the agent service.

Never commit generated `.build/` bundles, credentials, production tokens, mutable skill checkouts,
or captured model/tool payloads.

The protected default-branch publication job needs a masked catalog-synchronization token that
matches the agent service's; it is a catalog secret, not a user or provider credential, and is
rotated on both sides together.

Successful protected default-branch pipelines automatically publish every validated agent release
and synchronize the production catalog. Publication uses the checked archives and immutable image
references, runs serially, and records a complete or partial receipt in
`.build/package-results/releases.json`. Superseded source revisions do not publish. MR and
unprotected pipelines validate locally without production writes. Publishing does not replace
running instances; The agent service continues to own that lifecycle.

