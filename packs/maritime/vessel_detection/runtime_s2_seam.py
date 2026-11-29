# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Crop merger for the rslearn Faster R-CNN detector that removes only cross-crop duplicates."""

from __future__ import annotations

from rslearn.models.faster_rcnn import FasterRCNN
from rslearn.train.prediction_writer import CropPredictionMerger

from .runtime_seam import box_iou, merge_crop_predictions


class Cap300FasterRCNN(FasterRCNN):
    def __init__(
        self,
        downsample_factors: list[int],
        num_channels: int,
        num_classes: int,
        anchor_sizes: list[list[int]],
        instance_segmentation: bool = False,
        box_score_thresh: float = 0.05,
    ) -> None:
        super().__init__(
            downsample_factors=downsample_factors,
            num_channels=num_channels,
            num_classes=num_classes,
            anchor_sizes=anchor_sizes,
            instance_segmentation=instance_segmentation,
            box_score_thresh=box_score_thresh,
        )
        self.roi_heads.detections_per_img = 300


class SeamOnlyMerger(CropPredictionMerger):
    def __init__(self, seam_tolerance_px: float = 3.0, iou_threshold: float = 0.5):
        self.seam_tolerance_px = seam_tolerance_px
        self.iou_threshold = iou_threshold

    _iou = staticmethod(box_iou)

    def merge(self, window, outputs, layer_config):  # noqa: ANN001
        return merge_crop_predictions(
            outputs,
            seam_tolerance_px=self.seam_tolerance_px,
            iou_threshold=self.iou_threshold,
        )
