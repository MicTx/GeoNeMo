<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Dependency notices in images

The Console image includes an npm attribution inventory at
`/usr/share/geonemo/console-attribution/inventory.json`, with the license and notice files of
the installed build dependencies beside it. Package-root README files and libvips package
version inventories are kept beside them. The inventory covers the installed npm packages and
counts as `unresolved` each problem it records, such as a package without an adjacent license
or notice file, or a skipped symlink. From the repository root, run
`node reference/application/console/scripts/collect-attribution.mjs reference/application/console <output> --strict`
to fail when that count is not zero. The image build writes the inventory without `--strict`.

The server image carries the notices that three Python dependencies (ngcsdk, nvidia-ml-py,
opentelemetry-util-http) do not ship in their wheels, from `deploy/images/third-party/`;
`deploy/images/verify_dependency_notices.py` checks them against `uv.lock` during the build.

