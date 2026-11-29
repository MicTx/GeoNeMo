# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pinned graph prediction using prepared bands without ingest/materialize copies."""

from __future__ import annotations

from .runtime_contract import RuntimeContractError
from .runtime_s2_grid import padded_scene_bounds


def predict_prepared_bands(pipeline, dataset_root, scene_data):  # noqa: ANN001
    if len(scene_data) != 1:
        raise RuntimeContractError("prepared S2 prediction requires exactly one scene")
    scene = scene_data[0]
    dataset = pipeline.Dataset(dataset_root)
    window = pipeline.Window(
        storage=dataset.storage,
        group="detector_predict",
        name="0",
        projection=scene.projection,
        bounds=padded_scene_bounds(scene.bounds),
        time_range=scene.time_range,
    )
    window.save()
    pipeline.run_model_predict(
        pipeline.DETECT_MODEL_CONFIG,
        dataset_root,
        extra_args=["--data.init_args.num_workers", "0"],
    )
    features = pipeline.GeojsonVectorFormat().decode_vector(
        window.get_layer_dir(pipeline.OUTPUT_LAYER_NAME), window.projection, window.bounds
    )
    return [
        pipeline.VesselDetection(
            source=pipeline.VesselDetectionSource.SENTINEL2,
            col=int(feature.geometry.shp.centroid.x),
            row=int(feature.geometry.shp.centroid.y),
            projection=window.projection,
            score=feature.properties["score"],
            metadata={"task_idx": 0},
        )
        for feature in features
    ]
