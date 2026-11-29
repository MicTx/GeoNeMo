<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Choose the parts

A deployment loads the optional parts its parts list names. Required parts (core, knowledge,
tools) are always present and are not listed.

## The parts list

Each environment keeps `deploy/<environment>/parts.yaml`:

```yaml
schema: geonemo.parts/v1
parts:
  - name: maritime
    module: geonemo.packs.maritime.vessel_detection.part
    skills: packs/maritime/skills
  - name: agent-service
    module: geonemo.reference.orchestration.agent_service.part
    services: [agent-service]
providers:
  agent_orchestration: nemo
  gpu_job_backend: nemo-platform-jobs
  detector_runtime: nemo-platform-jobs
  model_gateways: deploy/configs/inference-gateways.yaml
  embedding_profiles: deploy/configs/embedding-models.yaml
```

| Field | Meaning |
|---|---|
| `parts[].name` | A unique label |
| `parts[].module` | The module whose `register(registry)` function core calls; parts load in list order |
| `parts[].services` | Optional. The API roles whose processes load the part: `toolkit`, `agent-service`, `monitoring`. Without it every process loads the part. Processes that serve no API load every part |
| `parts[].skills` | Optional. The part's skills folder, added to the skills catalog |
| `providers` | Which implementation serves each replaceable capability, and the two registry files |

The schema is `contracts/schemas/configuration/parts-v1.schema.json`. The generated
{doc}`/_generated/reference/parts` lists the parts and the supported provider values.

## How a process finds its list

| Setting | Effect |
|---|---|
| `GEONEMO_PARTS_FILE` | Path of the list. The server image sets it to `/app/parts.yaml`, copied from `deploy/production/parts.yaml`; every listed part must be installed |
| `GEONEMO_PARTS` | Comma-separated modules; overrides the list, for tests and one-off commands |
| neither | A source checkout loads `deploy/development/parts.yaml` and skips a missing part; an installed server loads no optional part |

## Check a list

```bash
python3 ci/check_parts.py
geonemo-services parts check --file deploy/production/parts.yaml
```

`ci/check_parts.py` validates every file against the schema and the code: each part must
exist and be optional, a pack's required packs must be listed, providers must agree with the
parts, and each embedding profile must name a registered gateway. `parts check` runs inside
an image and refuses a list whose parts or providers that installation lacks; production
deployment runs it before changing anything. The list also decides the Compose overlays; see
{doc}`compose`.
