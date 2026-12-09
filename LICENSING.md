<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Licensing

GeoNeMo's original code, documentation and test data are licensed under
Apache-2.0; see [LICENSE](LICENSE) and [NOTICE](NOTICE). Material from other projects
keeps its own license, recorded in the files below. This page lists every license and
notice file in the repository and what each covers.

Every GeoNeMo source file carries an SPDX header naming NVIDIA and Apache-2.0.
[`ci/marking/`](ci/marking/README.md) adds the header and CI checks it. Its
[`headers.yaml`](ci/marking/headers.yaml) lists the files left unmarked and why.
[Third-party provenance](docs/licensing/third-party-provenance.md) gives each
third-party item's upstream identity, license, modifications, and where it ships with its
notice.

## Localization additions in this distribution

The publisher’s independently authored additions for the English and Simplified Chinese
Console localization are offered under the
[PolyForm Noncommercial License 1.0.0](LICENSE-PolyForm-Noncommercial-1.0.0.txt)
to the extent the publisher controls those rights. Commercial use under this grant
requires separate written permission. This notice does not relicense any upstream or
third-party material and does not limit rights granted under Apache-2.0 or another
existing license. The original license and attribution notices are retained.

## GeoNeMo license copies

Each published package and each skill carries a copy of the root `LICENSE` and
`NOTICE`. A skill is deployed on its own, so it carries its own copies.
`tests/test_marking.py` checks that every copy matches the root.

| Directory | Package or use |
| --- | --- |
| `.` | `geonemo-server` and the repository |
| `contracts/client` | `geonemo-client` |
| `core/mcp` | `geonemo-mcp` |
| `models/LE` | LittleEngine Core, the model components package |
| `packs/clay`, `packs/maritime`, `packs/nemotron`, `packs/sentinel` | The packs' packages |
| `packs/sentinel/pipelines/ingest` | `cugeo-pipeline`, the batch ingestion pipeline |
| `reference/application/monitoring` | `geonemo-monitoring` |
| `reference/application/console` | The Console and its image |
| `reference/orchestration/agent-service` | `geonemo-agent-service` |
| `reference/orchestration/nemo` | `geonemo-agents` and the agent images |
| `skills` | The Skills component and its catalog |
| `skills/skills/*`, `packs/maritime/skills/*`, `reference/orchestration/templates/skills/*` | Each of the 11 skills |

The Skills component and each skill are licensed under Apache-2.0, with the copies of
`LICENSE` and `NOTICE` listed above.

## Third-party license and notice files

The License column gives SPDX identifiers.

| Directory | License | Files | Covers |
| --- | --- | --- | --- |
| `packs/maritime/vessel_detection/vendor/allenai_s2` | Apache-2.0 | `LICENSE`, `NOTICE.md` | The vendored AllenAI Sentinel-2 vessel detector |
| `packs/maritime/images/vendor/pytorch-toolbelt` | MIT | `LICENSE` | pytorch-toolbelt, installed in the S1 worker image |
| `packs/sentinel/pipelines/ingest/data` | Apache-2.0 | `CLAY-LICENSE`, `CLAY-NOTICE.md` | Clay Sentinel-2 metadata in `clay_metadata.yaml` |
| `packs/sentinel/pipelines/ingest/tests/data` | Apache-2.0 | `README.md` | `bilinear_edges.json`, a stored output of cuGeo's generator copied from cuGeo; the "Test data" section of cuGeo's `LICENSING.md` at revision `d680592cf81fc90a22ace58dce9fcdb55e77db68` licenses it as cuGeo-authored data |
| `reference/application/console/public/vendor/maplibre` | BSD-3-Clause | `LICENSE.txt` | The vendored MapLibre GL JS |
| `reference/application/console/public/vendor/maplibre` | ISC | `WHOOTS-LICENSE.txt`, `WHOOTS-NOTICE.md` | whoots-js code bundled in MapLibre |
| `reference/application/console/third-party/bufbuild-protobuf` | Apache-2.0; BSD-3-Clause | `APACHE-LICENSE`, `BSD-NOTICE`, `README.md` | `@bufbuild/protobuf` and the Google protobuf code it includes |
| `reference/application/console/third-party/change-case` | MIT | `LICENSE`, `README.md` | change-case |
| `reference/application/console/third-party/edge-runtime-primitives` | MIT | `LICENSE.md`, `README.md` | `@edge-runtime/primitives` |
| `reference/application/console/third-party/murmurhash-js` | MIT | `PACKAGE-README`, `README.md` | murmurhash-js |
| `reference/application/console/third-party/next` | MIT | `LICENSE`, `README.md` | Next.js, which generates `next-env.d.ts` |
| `reference/application/console/third-party/next-bundled` | MIT | `PUNYCODE-LICENSE`, `SETIMMEDIATE-LICENSE`, `README.md` | punycode and setImmediate, bundled in Next.js |
| `reference/application/console/third-party/next-constants-browserify` | MIT | `PACKAGE-README`, `README.md` | constants-browserify, bundled in Next.js |
| `reference/application/console/third-party/next-env` | BSD-2-Clause | `DOTENV-LICENSE`, `DOTENV-EXPAND-LICENSE`, `README.md` | dotenv and dotenv-expand, bundled in `@next/env` |
| `reference/application/console/third-party/next-network-notices` | MIT | `DATA-URI-TO-BUFFER-README`, `HTTP-PROXY-AGENT-README`, `HTTPS-PROXY-AGENT-README`, `README.md` | Network packages bundled in Next.js |
| `reference/application/console/third-party/protobuf-ts-protoc` | Apache-2.0 | `LICENSE`, `README.md` | `@protobuf-ts/protoc` |
| `reference/application/console/third-party/redocly-openapi-core` | MIT | `LICENSE.md`, `README.md` | `@redocly/openapi-core` |
| `reference/application/console/third-party/rolldown` | MIT | `LICENSE`, `THIRD-PARTY-LICENSE`, `README.md` | Rolldown and the code it bundles |
| `reference/application/console/third-party/saxes` | ISC | `LICENSE`, `README.md` | saxes |
| `reference/application/console/third-party/stackback` | BSD-3-Clause | `FORMATSTACK-SOURCE`, `README.md` | The V8 notice embedded in stackback |
| `deploy/images/third-party/ngcsdk` | Apache-2.0 | `LICENSE`, `README.md` | ngcsdk, whose wheel ships no license file; copied into the server image |
| `deploy/images/third-party/nvidia-ml-py` | BSD-3-Clause | `PYNVML-NOTICE`, `EXAMPLE-NOTICE`, `README.md` | nvidia-ml-py's inline notices; copied into the server image |
| `deploy/images/third-party/opentelemetry-util-http` | Apache-2.0 | `LICENSE`, `README.md` | opentelemetry-util-http, whose wheel ships no license file; copied into the server image |
| `knowledge/tests/fixtures/auto-ontology` | Apache-2.0 | `LICENSE`, `OPEN_SOURCE_NOTICE` | The NVIDIA Auto Ontology schema fixture |

Each `README.md` in these folders records the source of the files it covers.

## Attributions

`models/LE/src/little_engine_core/position.py` adapts the N-dimensional
Golden Gate RoPE (GGRoPE) reference implementation from Jerry Xiong,
["On N-dimensional Rotary Positional Embeddings"](https://jerryxio.ng/posts/nd-rope/),
2025, with credit to Kevin Yin for the golden-ratio direction construction. No
license is stated for the reference implementation; the author gives a BibTeX
citation.

Little Engine builds on the sliding tile attention (STA) concept from Peiyuan Zhang,
Yongqi Chen, Runlong Su, Hangliang Ding, Ion Stoica, Zhengzhong Liu and Hao Zhang,
["Fast Video Generation with Sliding Tile Attention"](https://arxiv.org/abs/2502.04507),
ICML 2025. It uses the concept only; it contains no code from the paper or its
codebase.

## In images

| Image | License and notice files |
| --- | --- |
| Server | `/app/LICENSE`, `/app/NOTICE`, and `deploy/images/third-party/` under `/usr/share/geonemo/third-party/` |
| Console | `/app/LICENSE`, `/app/NOTICE`, and an npm attribution inventory under `/usr/share/geonemo/console-attribution/` |
| S1 and S2 workers | `/opt/geonemo-vessel/LICENSE` and `NOTICE`; S1 also has `/usr/share/licenses/pytorch-toolbelt/LICENSE` and the xView3 `LICENSE` at `/opt/geonemo-vessel/models/xview3/LICENSE` |
| Clay | `/opt/geonemo/LICENSE` and `NOTICE` |
| NeMo Platform | `/usr/share/doc/geonemo-platform/LICENSE` and `NOTICE` |
| Milvus backend | Milvus's upstream `LICENSE` under `/usr/share/doc/geonemo-milvus-source/` |

The S1 and S2 worker images hold model checkpoints, and the Clay image loads one from
a mount. [Model checkpoints](docs/licensing/third-party-provenance.md#model-checkpoints)
gives each checkpoint's source, byte hash, license terms and image.

The Console attribution inventory lists the installed npm build dependencies and keeps
their license and notice files; see
[docs/licensing/dependency-notices.md](docs/licensing/dependency-notices.md).

## Dependencies

Every Python environment has its own `uv.lock`, each skill script a uv script lock, and
the Console a `package-lock.json`. CI builds a CycloneDX software bill of materials from
them as a job artifact. See [docs/licensing/sbom.md](docs/licensing/sbom.md).

The documentation site's environment (`docs/pyproject.toml`) uses Sphinx and MyST under
open source licenses and the `nvidia-sphinx-theme` package under the NVIDIA License
Agreement, which is not an open source license. Only that environment installs the theme;
no distributed package or image contains it. The published site contains the theme's
assets; see [third-party provenance](docs/licensing/third-party-provenance.md).

## External materials

GeoNeMo retrieves data from, and sends data to, external services. The
[external acquisition inventory](docs/external-acquisition.md) lists each case and
carries the notice that accompanies them.
