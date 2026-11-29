# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from geonemo.knowledge.collection_layers.example import run_example


def test_unfamiliar_layer_runs_through_real_shared_pipeline_and_reviewed_query(tmp_path):
    result = run_example(tmp_path)
    assert result["semantic_evidence"] == 3 and not result["partial"]
    assert result["new_data_kind"] == "user-defined-spectrometer"
    assert result["embedding_spaces"] == result["vector_matches"] == 2
    assert result["snapshot_id"].startswith("snapshot_")
    assert result["ontology_version"].startswith("ontology_")
