<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Security

:::{warning}
Version 1 assumes a trusted network. It has no tenant isolation, and the server must not be
exposed to untrusted networks.
:::

## Trust model

| Topic | Behavior |
|---|---|
| Sign-in | Required outside `isolated-development`. With `GEONEMO_AUTH_ENABLED` off, the server refuses to start in a production environment |
| Scopes | A caller sees only what its credential's scopes grant: `services:read`, `tools:execute`, `gkb:publish`, `agents:control`, `connections:manage` |
| Audiences | API and MCP credentials are separate and cannot be interchanged |
| Shared data | Ordinary shared data is visible to all users; authentication does not establish tenant isolation |
| Project | `project_id` is organizational metadata, not an authorization boundary |
| Scope file | The stdio MCP bridge refuses any call outside the collections, tools and GKB projects in its scope file |
| TLS | Put TLS and ingress in front of the server |

## Boundaries

| Boundary | Rule |
|---|---|
| Destructive administration | Reset, migration, restore, reconciliation and deletion are host-local commands, never remote tool APIs |
| Backing stores | Clients use the versioned API or the client package, never the databases or stores |
| Credentials | Keep protected configuration in a secret store or private env file, not in the repository or an image |
| Provider keys | Appear only in private connection requests, not in tool configuration, files or prompts |
| Images | Deploy by digest, not by tag |

See {doc}`/deploy/production` and {doc}`/use/credentials`.

## Report a vulnerability

Report a vulnerability as described in `SECURITY.md` at the repository root. Do not report it
in a public issue.
