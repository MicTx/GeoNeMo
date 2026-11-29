# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Keep merge-tier tests independent of workstation credentials and dotenv files."""

import os

import pytest

from cugeo.pipeline import ingest


@pytest.fixture(autouse=True)
def isolated_environment(monkeypatch, request):
    original = os.environ.copy()
    inputs = {
        "CUGEO_PIPELINE_L1B_CORPUS", "CUGEO_PIPELINE_SAFE_PRODUCT",
        "CUGEO_PIPELINE_CLAY_DIR", "CUGEO_PIPELINE_CLAY_TRT_ENGINE",
        "CUGEO_PIPELINE_L1B_MANIFEST", "CUGEO_PIPELINE_L1B_PRODUCT",
    }
    for name in list(os.environ):
        if (name.startswith("CUGEO_PIPELINE_") and name not in inputs) or name in {"NVIDIA_API_KEY", "NGC_API_KEY"}:
            monkeypatch.delenv(name)
    monkeypatch.setattr(ingest, "_loaded_dotenv", None)
    if request.module.__name__ != "test_env_loading":
        monkeypatch.setattr(ingest, "load_dotenv", lambda *args, **kwargs: None)
    try:
        yield
    finally:
        os.environ.clear()
        os.environ.update(original)
