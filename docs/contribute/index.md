<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Contribute

Engineering guides for working on the Toolkit itself: set up an environment, run the
tests, keep the dependency rules, regenerate contracts and diagrams, and write docs.
The contribution policy and delivery process are in
`CONTRIBUTING.md` and `AGENTS.md` at the repository root.

| Task | Page |
|---|---|
| Install the environments | {doc}`dev-environment` |
| Run each component's tests | {doc}`testing` |
| Keep imports inside the tier rules | {doc}`import-rules` |
| Add a third-party dependency | {doc}`dependencies` |
| Regenerate OpenAPI, MCP and schema contracts | {doc}`contracts` |
| Regenerate the diagrams | {doc}`diagrams` |
| Build and change these docs | {doc}`docs`, {doc}`writing-docs` |
| Know what CI runs | {doc}`ci` |

To add a pack, tool family, skill or agent, see {doc}`/extend/index`.

```{toctree}
:maxdepth: 1

dev-environment
testing
import-rules
dependencies
contracts
diagrams
docs
writing-docs
ci
```
