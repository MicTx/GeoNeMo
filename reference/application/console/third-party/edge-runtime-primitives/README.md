<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Edge Runtime licenses

`LICENSE.md` is the unmodified license from the published
[`@edge-runtime/primitives@6.0.0` npm archive](https://registry.npmjs.org/@edge-runtime/primitives/-/primitives-6.0.0.tgz),
SHA-256 `e4f76a7a19ef2989dd79339bd3abf8afcf1d6f065e5a10c76c19415ffd727eb3`.
The archive has SHA-256 `92878e3cfa4d42010c760449210ab4ca6d71435d71db8ee97b7ecbf4fd75c6e2`
and npm integrity `sha512-FqoxaBT+prPBHBwE1WXS1ocnu/VLTQyZ6NMUBAdbP7N2hsFTTxMC/jMu2D/8GAlMQfxeuppcPuCUk/HO3fpIvA==`.
All 20 JavaScript files and legal sidecars in that archive's `dist/` match the
corresponding compiled files in the lockfile's `next@16.4.6` npm archive byte
for byte. Next's compiled package metadata names `@edge-runtime/primitives`
version `6.0.0`; the locked Next archive has SHA-256
`954cc114e2e4f57464f6d2f6640ec9b7a8e493ad4373c692b2d37d135da2806a`.

The published [`@edge-runtime/cookies@6.0.0`](https://registry.npmjs.org/@edge-runtime/cookies/-/cookies-6.0.0.tgz)
and [`@edge-runtime/ponyfill@4.0.0`](https://registry.npmjs.org/@edge-runtime/ponyfill/-/ponyfill-4.0.0.tgz)
archives contain the same `LICENSE.md` bytes. Their npm archive integrity values
are `sha512-VVO/8AwC2qVbygLb2IOkX1zWFx2yWIHzFv4D602CTnoRffd/+cdcXqpSydKaedFrk7a1dRYXbWwjzfV/gwZ2Gw==`
and `sha512-JZdDyYUqweSbhMgSxxL8QuquNuanVw+gMK8RfFq1LHMQHxzXPVvAf9aw6M7MSuyhnCBtFhqtSTr682rf8U5eyA==`,
respectively. The locked Next compiled cookies `index.js` matches the cookies
archive's `dist/index.js` byte for byte (SHA-256
`078a208032232fcedaa17a3471421688e4be15f5cb71cb1f189d0514b393ed94`).
Next's compiled ponyfill `index.js` has SHA-256
`2947a158434e3de30291ea1d0b888fe57d6ef4fc84125096e12fb3a4370d8579`
and differs from the ponyfill archive's `src/index.js` only in the rewritten
primitives import. Their compiled metadata names these versions.
