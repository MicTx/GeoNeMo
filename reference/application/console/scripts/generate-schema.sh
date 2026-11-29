#!/bin/sh
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Generate lib/generated/schema.ts from the OpenAPI contract with the SPDX header that
# ci/marking/add_headers.py requires. With --check, compare instead of writing.
set -eu
temporary=$(mktemp -d)
trap 'rm -rf "$temporary"' EXIT
openapi-typescript ../../../contracts/openapi/v1.json -o "$temporary/schema.ts"
{
  printf '%s\n' \
    '// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.' \
    '// SPDX-License-Identifier: Apache-2.0' \
    ''
  cat "$temporary/schema.ts"
} > "$temporary/output.ts"
if [ "${1:-}" = "--check" ]; then
  cmp lib/generated/schema.ts "$temporary/output.ts"
else
  cp "$temporary/output.ts" lib/generated/schema.ts
fi
