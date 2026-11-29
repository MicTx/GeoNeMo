# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest

from geonemo.core.config import Settings
from geonemo.packs.maritime.client.vessel_detection import CollectionRecordRef, VesselSensor
from geonemo.packs.maritime.vessel_detection.memory import MemoryVesselDetectionStore
from geonemo.packs.maritime.vessel_detection.part import attach_vessel_detection
from geonemo.packs.maritime.vessel_detection.runtime_profiles import S1, S2
from geonemo.packs.maritime.vessel_detection.worker import DeterministicVesselWorker
from geonemo.packs.sentinel.resolver import ManifestCollectionResolver, StaticCollectionResolver


def runtime(monkeypatch, *, agents=False, schema_error=False):
    from geonemo.packs.maritime.vessel_detection import postgres_store
    from geonemo.tools.platform_jobs import PlatformJobCapabilities

    persistent = MemoryVesselDetectionStore()
    checked = []

    def verify():
        checked.append(True)
        if schema_error:
            raise ConnectionError("fixture schema is unavailable")

    persistent.verify_schema = verify
    monkeypatch.setattr(postgres_store, "PostgresVesselDetectionStore", lambda _: persistent)
    monkeypatch.setattr(PlatformJobCapabilities, "from_file", lambda *_, **__: object())
    errors = []
    instance = SimpleNamespace(
        settings=Settings(
            _env_file=None,
            agents_enabled=agents,
            vessel_detection_enabled=True,
            vessel_detection_s2_enabled=True,
            vessel_detection_development_mode=True,
        ),
        error_reporter=SimpleNamespace(capture=lambda error, **_: errors.append(error)),
        vessel_detection_controller=None,
    )
    attach_vessel_detection(instance)
    return instance, persistent, checked, errors


@pytest.mark.parametrize("agents", [False, True])
def test_fixture_results_use_catalog_provenance_for_managed_agents(monkeypatch, agents):
    instance, persistent, checked, errors = runtime(monkeypatch, agents=agents)
    try:
        assert not errors
        if agents:
            assert instance.vessel_detection_store is persistent
            assert checked
            assert isinstance(
                instance.vessel_detection_controller.resolver, ManifestCollectionResolver
            )
            assert instance.vessel_detection_controller.resolver.runtime is instance
        else:
            assert instance.vessel_detection_store is not persistent
            assert not checked
            assert isinstance(
                instance.vessel_detection_controller.resolver, StaticCollectionResolver
            )
    finally:
        instance.vessel_detection_controller.close()


def test_managed_fixture_store_failure_does_not_fall_back_to_private_memory(monkeypatch):
    instance, _persistent, checked, errors = runtime(monkeypatch, agents=True, schema_error=True)
    assert checked and len(errors) == 1
    assert instance.vessel_detection_store is None
    assert instance.vessel_detection_controller is None


@pytest.mark.parametrize(
    "sensor,profile", [(VesselSensor.SENTINEL_1, S1), (VesselSensor.SENTINEL_2, S2)]
)
def test_mocked_results_match_pinned_contract_and_remain_explicitly_fake(sensor, profile):
    manifest = StaticCollectionResolver().resolve(
        sensor, CollectionRecordRef(collection="synthetic", record_id=sensor.value)
    )
    result = DeterministicVesselWorker().infer("fixture", manifest)
    assert result.provenance.preprocessing_profile == profile.preprocessing
    assert result.provenance.model == profile.model
    assert result.provenance.model_revision == profile.model_revision
    assert result.provenance.checkpoint_sha256 == profile.checkpoint_sha256
    assert result.provenance.worker_image.startswith("development-fake@")
    assert "DEVELOPMENT_FAKE_INFERENCE" in result.limitations
