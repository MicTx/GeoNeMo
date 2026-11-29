<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Next.js generator license

`LICENSE` is the unmodified `package/license.md` from the [Next.js 16.4.6 npm
archive](https://registry.npmjs.org/next/-/next-16.4.6.tgz), SHA-256
`ee765244e2d59f5234d474f62e0766fa0c8b99af967fdd4c0cb8dcb0c76ea224`.
The archive matches the Console lockfile's SHA-512 integrity value. Its
`package/dist/esm/lib/typescript/writeAppTypeDeclarations.js` has SHA-256
`6550acf277c12a10b79858fbbe9d075cea486a45d5d4a10aad9bf96a36a7575f`.
With `distDir=.next`, App Router and image imports enabled, and Pages Router,
strict route types, and typed routes disabled, that generator emits
`next-env.d.ts` byte for byte (SHA-256
`1862ac4bbbc5192d4bf562161df66ea547ed3e67173100656ab606ae9797db2b`).

The Next.js generator rewrites the declaration; do not edit the generated file.
