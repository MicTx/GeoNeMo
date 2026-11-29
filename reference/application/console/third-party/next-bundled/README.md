<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Next.js bundled licenses

`SETIMMEDIATE-LICENSE` is the unmodified license from the published
[`setimmediate@1.0.5` archive](https://registry.npmjs.org/setimmediate/-/setimmediate-1.0.5.tgz),
SHA-256 `c4b4ad3a5746f1f5249a6dd90396ec519264e1bb02e01e48a6522c48a3a97cb4`.
`PUNYCODE-LICENSE` is the unmodified license from the published
[`punycode@2.1.1` archive](https://registry.npmjs.org/punycode/-/punycode-2.1.1.tgz),
SHA-256 `483acb265f182907d1caf6cff9c16c96f31325ed23792832cc5d8b12d5f88c8a`.

The locked `next@16.4.6` archive contains compiled package metadata naming
`setimmediate` and `punycode` without versions. The versions above are the ones
the [Next.js source manifest](https://github.com/vercel/next.js/blob/54b876b6b161b0ecda19562eb264bec637e60d6d/packages/next/package.json)
at that revision declares. The Next lockfile identifies the parent archive by URL and
integrity.
