<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Deploy

How the GeoNeMo Toolkit is composed and deployed. The operator guides are the Deploy section
of the documentation site (`docs/deploy/`): the local stack, Compose files, configuration, the
parts list, API roles, models, host-local administration and a production checklist.

This folder is a support folder. It may name an optional part, but a stack must still render
when the part is missing.

| Path | Contents |
| --- | --- |
| `compose.yml` | The toolkit stack: the server, the MCP server, PostgreSQL, the workers, the health monitor, database admin and NeMo Platform |
| `templates.yml` | Templates server processes extend; never passed with `-f` |
| `compose_files.py` | Prints a stack's `-f` files from its environment's parts list |
| `parts_list.py` | Dependency-free reader of a parts list for the deploy scripts |
| `media.yml` | Overlay that mounts an approved media source |
| `gateway-poc.yml`, `embedding-fixture.yml` | Opt-in local gateway and synthetic embedding fixture |
| `configs/` | Config files every environment shares |
| `images/` | Images for shared infrastructure |
| `development/` | Development overlay, `dev.sh` and `development.env` |
| `disposable/` | Throwaway CI and drill stack |
| `production/` | The protected production overlay, deploy scripts and ingress template |
| `<environment>/parts.yaml` | The environment's parts list and provider bindings |

Optional parts keep their overlays in `<part>/compose/`, mirroring this folder.

```bash
python3 deploy/compose_files.py development \
  deploy/development/compose.yml
```

`ci/validate.sh compose` renders every stack offline. Production deployment runs from CI on
the protected branch; its runbooks are kept by the maintainers.
