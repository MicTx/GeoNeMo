<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Discovery and recovery

For exhaustive work use authoritative `catalog_scan`, never ranked search or a 500-record
cutoff. Copy its opaque `next_cursor` unchanged; only null means exhaustion. An empty spatially
selected page may have a next page. Preserve unresolved footprints as unknown and request
attention rather than treating them as excluded. Never infer filenames or private source paths.

Services retains an issued catalog page per activation for retry recovery. Atomically commit
that page's cursor with all keyed processing tasks selected from it. Keep continuation pages
bounded and do not advance the cursor before the children are admitted. Mission stage names
are opaque checkpoint/input data, not Services scheduler branches.

Start an exact source/version detector once through the sensor tool, retain its `operation_id`,
and commit wait. On resumption use the same run and all unchanged result pages. Zero detections
are a complete result; failed or unresolved observations are not zero. Publish through the Ship
builder only with explicit user intent and the immutable `gkb.write` grant. Services freezes
canonical bytes before writing and retains canonical receipts. On retries preserve publication
identity and frozen bytes. Wait on the returned visualization operation before claiming retained
report completion. Saved report URLs remain readable after source eviction.

Regional assessments belong to the Ship skill. Exact-read committed findings, preserve
acquisition-time qualification, and use bounded groups without truncating the discovered
mission evidence. Wake activations reuse confirmed mission inputs and start a fresh sweep;
unchanged source/version detector identities reuse results. Do not invent source inventories,
missing polygon inputs, analyzed coverage or unique vessel counts.
