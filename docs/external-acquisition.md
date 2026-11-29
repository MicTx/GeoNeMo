<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# External acquisition and interaction inventory

This inventory identifies GeoNeMo paths that retrieve external materials or send
materials to external services. It distinguishes end-user workflows from development
and deployment downloads. It is based on repository sources and documentation.

The notice below accompanies applicable acquisition instructions. Linked guides
provide additional context for each workflow.

## Runtime and user workflows

| Workflow | What crosses the boundary | Source paths and user guidance |
| --- | --- | --- |
| Host-local Sentinel collection | The collector queries the Copernicus Data Space Ecosystem (CDSE) STAC API, lists expanded SAFE objects in CDSE S3, and downloads selected objects to an operator-configured local destination. | `packs/sentinel/cdse.py`, `packs/sentinel/workflow.py`, `packs/sentinel/operations.py`; [the Sentinel pack](architecture/packs.md). |
| Sentinel vessel report media | The skill client retrieves selected original scene assets from the configured GeoNeMo Services media API into a user workspace. Services reads catalog-backed files from configured storage; this skill path does not fetch arbitrary source URLs. | [Sentinel-1 media retrieval](../packs/maritime/skills/geonemo-sentinel-1-vessel-detection/references/media-retrieval.md) and [Sentinel-2 media retrieval](../packs/maritime/skills/geonemo-sentinel-2-vessel-detection/references/media-retrieval.md). |
| Clay embedding checkpoint | The batch pipeline downloads the Clay v1.5 checkpoint from Hugging Face revision `70200ebcccdf67bf2a0cb9984c77ddee26c10ed2` on first use when it is not already cached locally, and checks its SHA-256. | `packs/sentinel/pipelines/ingest/clay_embed.py`; [batch pipeline guide](../packs/sentinel/pipelines/ingest/README.md). |
| Hosted embedding inference | The batch pipeline sends image inputs to NVIDIA's hosted embedding endpoint by default, or to an explicitly configured compatible endpoint. This is external processing of user imagery, not a download workflow. | `packs/sentinel/pipelines/ingest/ingest.py`; [batch pipeline guide](../packs/sentinel/pipelines/ingest/README.md). |
| Shared retrieval embeddings | When a preparation job or query needs a new embedding, Services sends the selected text, image, or Sentinel-2 chip input to the provider configured by the selected embedding profile and private connection. Providers may be externally hosted. Reading retained original vectors does not contact the provider. | `knowledge/embedding_service.py`, `packs/clay/adapter.py`; [models and gateways](deploy/models.md), [embeddings](use/embeddings.md). |
| Native agent and chat inference | Native agents send conversation prompts and relevant turn context to the exact owner-selected model and gateway, then receive generated responses. The destination may be an external provider; endpoint and credential bindings are supplied at invocation/deployment. | `reference/orchestration/nemo/src/geonemo_agents/direct_inference.py`; [direct local invocation](../reference/orchestration/nemo/docs/direct-local-invocation.md), [models and gateways](deploy/models.md). |
| Native ship vision inference | When ship analysis runs with a configured vision provider, the native agent may send prepared image tiles and request context to that provider for detection. The configured endpoint may be externally hosted. | `reference/orchestration/nemo/src/geonemo_agents/mcp_server.py`, `reference/orchestration/nemo/src/geonemo_agents/bridge.py`, `reference/orchestration/nemo/src/geonemo_agents/providers.py`. |
| Console artifact basemap | When an artifact has supported geometry, its map can load OpenStreetMap tiles in the browser. The basemap is enabled by default and can be hidden; tile requests reveal the requested tile coordinates and approximate viewed area to the tile provider. | `reference/application/console/components/gkb/GkbArtifactWorkspace.tsx`, `reference/application/console/components/gkb/GeoJsonMap.tsx`, `reference/application/console/lib/geo-map.ts`. |
| Console location links | When location coordinates are available, the Console offers links to Google Maps satellite and Street View. Following a link opens Google Maps with the inspected point or bounds center in the destination URL. | `reference/application/console/components/catalog/CollectionInspector.tsx`, `reference/application/console/lib/collection-adapter.ts`. |
| Private Auto Ontology import | An operator-supplied authenticated client retrieves requested glossary term metadata from NVIDIA Auto Ontology. The private importer creates proposals with explicit GeoNeMo mappings; it does not publish them. | `knowledge/collection_layers/auto_ontology.py`; [collection layers](extend/collection-layer.md). |
| Operator-configured S3 recovery | Services can write backup objects to an operator-configured external S3-compatible store and read them during restore. This is an administrative recovery workflow, not ordinary user-facing retrieval. | `knowledge/gkb/backup.py`; [administration](deploy/administration.md). |

## Build and deployment inputs

Developer setup and CI resolve Python and JavaScript dependencies and container
images from their registries. The Sentinel image builder fetches the latest cuGeo
`main` once for both builds. The root [README](../README.md) describes setup
commands and their network requirements.

## Notice text

Use this notice verbatim:

> NOTICE AND DISCLAIMER: This software automatically retrieves, accesses or interacts with external materials. Those retrieved materials are not distributed with this software and are governed solely by separate terms, conditions and licenses. You are solely responsible for finding, reviewing and complying with all applicable terms, conditions, and licenses, and for verifying the security, integrity and suitability of any retrieved materials for your specific use case. This software is provided "AS IS", without warranty of any kind. The author makes no representations or warranties regarding any retrieved materials, and assumes no liability for any losses, damages, liabilities or legal consequences from your use or inability to use this software or any retrieved materials. Use this software and the retrieved materials at your own risk.
