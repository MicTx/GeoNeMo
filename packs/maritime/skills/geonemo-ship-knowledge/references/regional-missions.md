<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Generic durable regional missions

Read the assigned geonemo-agent-execution skill. Confirm the user polygon and mission inputs
in prompts or chat; missing inputs require a request for input. Use catalog_scan with the
confirmed region and exhaust opaque cursors. Save each page with admitted child tasks atomically.
Unknown footprints remain unresolved. Process full-image detection including zero candidates,
publish exact saved findings and wait for retained visualization.

Call regional_assessment_publish with 1-200 exact scoped committed finding IDs, confirmed
criteria, checkpointed created_at, checkpoint_epoch and a stable idempotency key. Include bounded
`outcomes` from checkpointed failed or unresolved sources; these are unknown observations, not zero
detections. Split large missing-source sets into disclosed report groups alongside the finding sets. The pinned
build_regional_ship_report procedure computes acquisition-time comparisons. Additional findings
require additional bounded reports with disclosed scope; never silently truncate candidates.
Use no private workflow IDs or old stage tokens.
