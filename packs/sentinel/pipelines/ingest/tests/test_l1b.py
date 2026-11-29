# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Merge-tier L1B capability refusal and isolated archive validation."""

import io
import tarfile

import pytest

from cugeo.pipeline.l1b import L1bGeometryError, L1bGranule, L1bProductError, page_rows_for_l1b, resolve_input_paths

GRANULE = "S2B_OPER_MSI_L1B_GR_2BPS_20260922T221139_S20260922T171603_D05_N05.13"
XML = f"""<Level-1B_Granule_ID><GRANULE_ID>{GRANULE}</GRANULE_ID>
<SENSING_TIME>2026-09-22T17:16:03.181055Z</SENSING_TIME></Level-1B_Granule_ID>"""


def archive(folder, members):
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{GRANULE}.tar"
    with tarfile.open(path, "w") as output:
        for name, data, kind in members:
            info = tarfile.TarInfo(name)
            info.type = kind
            if kind == tarfile.SYMTYPE:
                info.linkname = "../outside"
            else:
                info.size = len(data)
            output.addfile(info, io.BytesIO(data))
    return path


def valid_members():
    return [(f"{GRANULE}/MTD_L1B_GR.xml", XML.encode(), tarfile.REGTYPE)]


def test_corpus_directory_resolves_to_granule_tars(tmp_path):
    source = archive(tmp_path / "uuid", valid_members())
    assert resolve_input_paths(tmp_path) == [source]


def test_l1b_refuses_unverified_geometry_before_extracting(tmp_path):
    source = archive(tmp_path, valid_members())
    before = list(tmp_path.iterdir())
    with pytest.raises(L1bGeometryError) as caught:
        page_rows_for_l1b(source)
    assert caught.value.refusal_class == "unsupported_meaning"
    assert caught.value.code == "unverified_l1b_geometry"
    assert list(tmp_path.iterdir()) == before


def test_materialization_is_isolated_and_rejects_partial_source_cache(tmp_path):
    source = archive(tmp_path, valid_members())
    partial = tmp_path / GRANULE
    partial.mkdir()
    (partial / "MTD_L1B_GR.xml").write_text("<root>")
    granule = L1bGranule.from_path(source)
    assert granule.granule_id == GRANULE
    assert granule.sensing_time == "2026-09-22T17:16:03.181055Z"
    assert not granule.root.is_relative_to(tmp_path)
    assert (granule.root / "MTD_L1B_GR.xml").read_text() == XML
    assert (partial / "MTD_L1B_GR.xml").read_text() == "<root>"
    granule._workspace.cleanup()


@pytest.mark.parametrize(
    "name,kind",
    [
        ("sibling.tar", tarfile.REGTYPE),
        (f"{GRANULE}/../sibling.tar", tarfile.REGTYPE),
        (f"/{GRANULE}/absolute", tarfile.REGTYPE),
        (f"{GRANULE}/link", tarfile.SYMTYPE),
        (f"{GRANULE}/pipe", tarfile.FIFOTYPE),
        (f"{GRANULE}/MTD_L1B_GR.xml", tarfile.REGTYPE),
    ],
)
def test_entire_archive_is_checked_before_any_extraction(tmp_path, monkeypatch, name, kind):
    source = archive(tmp_path, [*valid_members(), (name, b"overwrite", kind)])
    sibling = tmp_path / "sibling.tar"
    sibling.write_bytes(b"preserve")

    def forbidden(*args, **kwargs):
        pytest.fail("archive wrote a member before validating the complete member list")

    monkeypatch.setattr(tarfile.TarFile, "extractall", forbidden)
    with pytest.raises(L1bProductError) as caught:
        L1bGranule.from_path(source)
    assert caught.value.code == "invalid_l1b_product"
    assert sibling.read_bytes() == b"preserve"
    assert not (tmp_path / GRANULE).exists()


def test_truncated_l1b_metadata_has_typed_error(tmp_path):
    source = archive(tmp_path, [(f"{GRANULE}/MTD_L1B_GR.xml", b"<root>", tarfile.REGTYPE)])
    with pytest.raises(L1bProductError) as caught:
        L1bGranule.from_path(source)
    assert caught.value.code == "invalid_l1b_product"


def test_other_products_fall_through_without_l1b_decode(tmp_path):
    assert page_rows_for_l1b(tmp_path) is None
