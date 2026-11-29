# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from concurrent.futures import ThreadPoolExecutor
from threading import Event

import pytest

from cugeo.pipeline.geo_ingestor import GeoIngestor
from cugeo.pipeline.sentinel_ingestor import SentinelIngestor
from cugeo.pipeline.vectorstore import ConcurrentIngestionError, ingestion_run


@pytest.mark.parametrize('active_overwrite,next_overwrite', [(True, True), (True, False), (False, True)])
def test_run_lease_rejects_incompatible_writer(tmp_path, active_overwrite, next_overwrite):
    with ingestion_run(str(tmp_path), 'chips', overwrite=active_overwrite):
        inode = (tmp_path / '.chips.ingest.lock').stat().st_ino
        with ThreadPoolExecutor(max_workers=1) as pool:
            def attempt():
                with ingestion_run(str(tmp_path), 'chips', overwrite=next_overwrite):
                    pytest.fail('overlapping writer admitted')
            with pytest.raises(ConcurrentIngestionError):
                pool.submit(attempt).result(timeout=5)
    with ingestion_run(str(tmp_path), 'chips', overwrite=next_overwrite):
        assert (tmp_path / '.chips.ingest.lock').stat().st_ino == inode


def test_append_leases_share_and_exception_releases(tmp_path):
    with pytest.raises(RuntimeError):
        with ingestion_run(str(tmp_path), 'chips', overwrite=False):
            with ingestion_run(str(tmp_path), 'chips', overwrite=False):
                raise RuntimeError('failed ingestion')
    with ingestion_run(str(tmp_path), 'chips', overwrite=True):
        pass


def test_geo_run_keeps_marker_inode_and_excludes_clay(tmp_path, monkeypatch):
    active = Event()
    finish = Event()
    marker = tmp_path / '.chips.overwrite.lock'
    marker.write_text('done')
    inode = marker.stat().st_ino
    geo = GeoIngestor(show_progress=False).vdb_upload(uri=str(tmp_path), table_name='chips', overwrite=True)
    clay = SentinelIngestor(cuvs_uri=str(tmp_path), cuvs_table='chips', show_progress=False)
    monkeypatch.setattr(geo, '_preflight', lambda: None)

    def execute():
        geo._release_store_overwrite()
        assert marker.read_text() == ''
        assert marker.stat().st_ino == inode
        active.set()
        assert finish.wait(timeout=10)
        marker.write_text('done')
        return 'completed'

    monkeypatch.setattr(geo, '_ingest', execute)
    monkeypatch.setattr(clay, '_ingest', lambda: pytest.fail('Clay entered active overwrite'))
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(geo.ingest)
        try:
            assert active.wait(timeout=10)
            with pytest.raises(ConcurrentIngestionError):
                geo.ingest()
            with pytest.raises(ConcurrentIngestionError):
                clay.ingest()
            assert marker.stat().st_ino == inode
        finally:
            finish.set()
        assert future.result(timeout=10) == 'completed'
    assert marker.read_text() == 'done'
    assert marker.stat().st_ino == inode
