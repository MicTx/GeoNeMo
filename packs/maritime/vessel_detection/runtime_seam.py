# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Greedy crop suppression with cached geometry and a conservative spatial index."""

from __future__ import annotations

import math
from collections import defaultdict


def box_iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    area_a = max(0, a[2] - a[0]) * max(0, a[3] - a[1])
    area_b = max(0, b[2] - b[0]) * max(0, b[3] - b[1])
    union = area_a + area_b - intersection
    return intersection / union if union else 0.0


def merge_crop_predictions(outputs, *, seam_tolerance_px: float, iou_threshold: float):
    proposals = [
        (crop_index, feature, feature.geometry.shp.bounds)
        for crop_index, pending in enumerate(outputs)
        for feature in pending.output
    ]
    proposals.sort(key=lambda item: -float(item[1].properties["score"]))
    # Overlapping boxes have centers separated by at most the largest box extent.
    # The same bound covers distance suppression, so only nine cells can match.
    cell_size = max(
        1.0,
        seam_tolerance_px,
        max((max(box[2] - box[0], box[3] - box[1]) for _, _, box in proposals), default=0),
    )
    cells = defaultdict(list)
    kept = []
    for crop_index, feature, box in proposals:
        center = ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)
        cell = (math.floor(center[0] / cell_size), math.floor(center[1] / cell_size))
        if iou_threshold <= 0:
            # A zero IoU threshold also matches disjoint boxes; preserve that policy.
            neighbors = iter(kept)
        else:
            neighbors = (
                old
                for dx in (-1, 0, 1)
                for dy in (-1, 0, 1)
                for old in cells.get((cell[0] + dx, cell[1] + dy), ())
            )
        duplicate = any(
            old_crop != crop_index
            and (
                math.hypot(center[0] - old_center[0], center[1] - old_center[1])
                <= seam_tolerance_px
                or box_iou(box, old_box) >= iou_threshold
            )
            for old_crop, _, old_box, old_center in neighbors
        )
        if not duplicate:
            value = (crop_index, feature, box, center)
            kept.append(value)
            cells[cell].append(value)
    return [feature for _, feature, _, _ in kept]
