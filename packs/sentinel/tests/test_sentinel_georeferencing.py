# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from geonemo.packs.sentinel.annotation import MAX_ANNOTATION_BYTES
from geonemo.packs.sentinel.georeferencing import (
    Sentinel1GeoreferencingError,
    associate_s1_measurements,
)

rasterio = pytest.importorskip("rasterio")


def _annotation(
    *,
    width: int = 7,
    height: int = 5,
    polarization: str = "VV",
    swath: str = "IW",
) -> str:
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<product>
  <adsHeader>
    <missionId>S1A</missionId><mode>IW</mode><swath>{swath}</swath>
    <polarisation>{polarization}</polarisation>
  </adsHeader>
  <imageAnnotation><imageInformation>
    <numberOfSamples>{width}</numberOfSamples><numberOfLines>{height}</numberOfLines>
  </imageInformation></imageAnnotation>
  <geolocationGrid><geolocationGridPointList count="4">
    <geolocationGridPoint><line>0</line><pixel>0</pixel>
      <latitude>40</latitude><longitude>-120</longitude></geolocationGridPoint>
    <geolocationGridPoint><line>0</line><pixel>{width - 1}</pixel>
      <latitude>40</latitude><longitude>-119</longitude></geolocationGridPoint>
    <geolocationGridPoint><line>{height - 1}</line><pixel>0</pixel>
      <latitude>39</latitude><longitude>-120</longitude></geolocationGridPoint>
    <geolocationGridPoint><line>{height - 1}</line><pixel>{width - 1}</pixel>
      <latitude>39</latitude><longitude>-119</longitude></geolocationGridPoint>
  </geolocationGridPointList></geolocationGrid>
</product>
"""


def _manifest(
    *,
    measurement_href: str = "./measurement/s1a-iw-grd-vv-example.tiff",
    annotation_hrefs: tuple[str, ...] = ("./annotation/s1a-iw-grd-vv-example.xml",),
    linked_metadata: tuple[str, ...] | None = None,
) -> str:
    annotation_objects = "\n".join(
        f"""<dataObject ID="annotation-{index}"><byteStream>
          <fileLocation xlink:href="{href}" />
        </byteStream></dataObject>"""
        for index, href in enumerate(annotation_hrefs)
    )
    metadata_objects = "\n".join(
        f"""<metadataObject ID="product-{index}">
          <dataObjectPointer dataObjectID="annotation-{index}" />
        </metadataObject>"""
        for index in range(len(annotation_hrefs))
    )
    metadata_ids = (
        linked_metadata
        if linked_metadata is not None
        else tuple(f"product-{index}" for index in range(len(annotation_hrefs)))
    )
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<xfdu xmlns="urn:ccsds:schema:xfdu:1" xmlns:xlink="http://www.w3.org/1999/xlink">
  <informationPackageMap>
    <contentUnit unitType="Measurement Data Unit" dmdID="{' '.join(metadata_ids)}">
      <dataObjectPointer dataObjectID="measurement-0" />
    </contentUnit>
  </informationPackageMap>
  <metadataSection>{metadata_objects}</metadataSection>
  <dataObjectSection>
    <dataObject ID="measurement-0"><byteStream>
      <fileLocation xlink:href="{measurement_href}" />
    </byteStream></dataObject>
    {annotation_objects}
  </dataObjectSection>
</xfdu>
"""


def _safe_product(
    tmp_path: Path,
    *,
    manifest: str | None = None,
    annotation_values: tuple[str, ...] | None = None,
    width: int = 7,
    height: int = 5,
) -> Path:
    safe = tmp_path / "S1_TEST.SAFE"
    (safe / "measurement").mkdir(parents=True)
    (safe / "annotation").mkdir()
    (safe / "manifest.safe").write_text(manifest or _manifest(), encoding="utf-8")
    with rasterio.open(
        safe / "measurement" / "s1a-iw-grd-vv-example.tiff",
        "w",
        driver="GTiff",
        width=width,
        height=height,
        count=1,
        dtype="uint16",
    ) as dataset:
        dataset.write(np.zeros((1, height, width), dtype=np.uint16))
    values = annotation_values or (_annotation(width=width, height=height),)
    for index, value in enumerate(values):
        suffix = "" if index == 0 else f"-{index}"
        (safe / "annotation" / f"s1a-iw-grd-vv-example{suffix}.xml").write_text(
            value,
            encoding="utf-8",
        )
    return safe


def test_associates_measurement_through_manifest_content_links(tmp_path: Path) -> None:
    safe = _safe_product(tmp_path)

    associations = associate_s1_measurements(safe)

    assert len(associations) == 1
    association = associations[0]
    assert association.measurement_path == "measurement/s1a-iw-grd-vv-example.tiff"
    assert association.annotation_path == "annotation/s1a-iw-grd-vv-example.xml"
    assert association.measurement_data_object_id == "measurement-0"
    assert association.annotation_data_object_id == "annotation-0"
    assert (association.width, association.height) == (7, 5)
    assert association.polarization == "VV"
    assert association.swath == "IW"
    assert association.mode == "IW"


def test_associates_realistic_nested_dual_polarization_safe_manifest(tmp_path: Path) -> None:
    safe = tmp_path / "S1A_IW_GRDH_1SDV_TEST.SAFE"
    (safe / "measurement").mkdir(parents=True)
    (safe / "annotation" / "calibration").mkdir(parents=True)
    measurements = {
        polarization: f"s1a-iw-grd-{polarization.casefold()}-example.tiff"
        for polarization in ("VV", "VH")
    }
    for name in measurements.values():
        with rasterio.open(
            safe / "measurement" / name,
            "w",
            driver="GTiff",
            width=7,
            height=5,
            count=1,
            dtype="uint16",
        ) as dataset:
            dataset.write(np.zeros((1, 5, 7), dtype=np.uint16))
    for polarization, name in measurements.items():
        stem = name.removesuffix(".tiff")
        (safe / "annotation" / f"{stem}.xml").write_text(
            _annotation(polarization=polarization),
            encoding="utf-8",
        )
        (safe / "annotation" / "calibration" / f"calibration-{stem}.xml").write_text(
            "<calibration />",
            encoding="utf-8",
        )
    content_units = "".join(
        f"""<xfdu:contentUnit unitType="Measurement Data Unit"
          repID="s1Level1MeasurementSchema"
          dmdID="product-{polarization.casefold()} calibration-{polarization.casefold()}">
          <xfdu:dataObjectPointer dataObjectID="measurement-{polarization.casefold()}" />
        </xfdu:contentUnit>"""
        for polarization in measurements
    )
    metadata_objects = "".join(
        f"""<xfdu:metadataObject ID="product-{polarization.casefold()}"
          category="DMD" classification="DESCRIPTION">
          <xfdu:dataObjectPointer dataObjectID="annotation-{polarization.casefold()}" />
        </xfdu:metadataObject>
        <xfdu:metadataObject ID="calibration-{polarization.casefold()}"
          category="DMD" classification="DESCRIPTION">
          <xfdu:dataObjectPointer dataObjectID="calibration-data-{polarization.casefold()}" />
        </xfdu:metadataObject>"""
        for polarization in measurements
    )
    data_objects = "".join(
        f"""<xfdu:dataObject ID="measurement-{polarization.casefold()}"><xfdu:byteStream>
          <xfdu:fileLocation xlink:href="./measurement/{name}" />
        </xfdu:byteStream></xfdu:dataObject>
        <xfdu:dataObject ID="annotation-{polarization.casefold()}"><xfdu:byteStream>
          <xfdu:fileLocation xlink:href="./annotation/{name.removesuffix('.tiff')}.xml" />
        </xfdu:byteStream></xfdu:dataObject>
        <xfdu:dataObject ID="calibration-data-{polarization.casefold()}"><xfdu:byteStream>
          <xfdu:fileLocation
            xlink:href="./annotation/calibration/calibration-{name.removesuffix('.tiff')}.xml" />
        </xfdu:byteStream></xfdu:dataObject>"""
        for polarization, name in measurements.items()
    )
    (safe / "manifest.safe").write_text(
        f"""<xfdu:XFDU xmlns:xfdu="urn:ccsds:schema:xfdu:1"
          xmlns:xlink="http://www.w3.org/1999/xlink">
          <xfdu:informationPackageMap><xfdu:contentUnit unitType="Product">
            {content_units}
          </xfdu:contentUnit></xfdu:informationPackageMap>
          <xfdu:metadataSection>{metadata_objects}</xfdu:metadataSection>
          <xfdu:dataObjectSection>{data_objects}</xfdu:dataObjectSection>
        </xfdu:XFDU>""",
        encoding="utf-8",
    )

    associations = associate_s1_measurements(safe)

    assert [(item.polarization, item.annotation_path) for item in associations] == [
        ("VH", "annotation/s1a-iw-grd-vh-example.xml"),
        ("VV", "annotation/s1a-iw-grd-vv-example.xml"),
    ]


def test_resolves_only_explicitly_requested_measurements(tmp_path: Path) -> None:
    safe = _safe_product(tmp_path)

    result = associate_s1_measurements(
        safe,
        ["measurement/s1a-iw-grd-vv-example.tiff"],
    )

    assert [item.measurement_path for item in result] == [
        "measurement/s1a-iw-grd-vv-example.tiff"
    ]
    with pytest.raises(Sentinel1GeoreferencingError, match="not declared"):
        associate_s1_measurements(safe, ["measurement/not-in-manifest.tiff"])


def test_rejects_missing_and_ambiguous_manifest_links(tmp_path: Path) -> None:
    missing = _safe_product(
        tmp_path / "missing",
        manifest=_manifest(linked_metadata=()),
    )
    with pytest.raises(Sentinel1GeoreferencingError, match="no manifest-linked"):
        associate_s1_measurements(missing)

    ambiguous_manifest = _manifest(
        annotation_hrefs=(
            "./annotation/s1a-iw-grd-vv-example.xml",
            "./annotation/s1a-iw-grd-vv-example-1.xml",
        )
    )
    ambiguous = _safe_product(
        tmp_path / "ambiguous",
        manifest=ambiguous_manifest,
        annotation_values=(_annotation(), _annotation()),
    )
    with pytest.raises(Sentinel1GeoreferencingError, match="multiple manifest-linked"):
        associate_s1_measurements(ambiguous)


@pytest.mark.parametrize(
    ("annotation", "message"),
    [
        (_annotation(width=8), "width mismatch"),
        (_annotation(height=6), "height mismatch"),
        (_annotation(polarization="VH"), "polarization mismatch"),
        (_annotation(swath="EW"), "swath mismatch"),
    ],
)
def test_rejects_annotation_metadata_mismatches(
    tmp_path: Path,
    annotation: str,
    message: str,
) -> None:
    safe = _safe_product(tmp_path, annotation_values=(annotation,))

    with pytest.raises(Sentinel1GeoreferencingError, match=message):
        associate_s1_measurements(safe)


@pytest.mark.parametrize(
    "href",
    [
        "../outside.tiff",
        "%2e%2e/outside.tiff",
        "/absolute/outside.tiff",
        "file:///outside.tiff",
        "./measurement/file.tiff?token=secret",
    ],
)
def test_rejects_unsafe_manifest_paths(tmp_path: Path, href: str) -> None:
    safe = _safe_product(tmp_path, manifest=_manifest(measurement_href=href))

    with pytest.raises(Sentinel1GeoreferencingError, match="unsafe href"):
        associate_s1_measurements(safe)


def test_rejects_symlinked_annotation(tmp_path: Path) -> None:
    safe = _safe_product(tmp_path)
    annotation = safe / "annotation" / "s1a-iw-grd-vv-example.xml"
    outside = tmp_path / "outside.xml"
    outside.write_text(_annotation(), encoding="utf-8")
    annotation.unlink()
    annotation.symlink_to(outside)

    with pytest.raises(Sentinel1GeoreferencingError, match="symbolic links"):
        associate_s1_measurements(safe)


def test_rejects_dtds_before_parsing_xml(tmp_path: Path) -> None:
    safe = _safe_product(tmp_path)
    (safe / "manifest.safe").write_text(
        '<!DOCTYPE xfdu [<!ENTITY xxe SYSTEM "file:///etc/passwd">]><xfdu>&xxe;</xfdu>',
        encoding="utf-8",
    )

    with pytest.raises(Sentinel1GeoreferencingError, match="may not contain DTDs"):
        associate_s1_measurements(safe)


def test_rejects_annotation_without_usable_geolocation_grid(tmp_path: Path) -> None:
    annotation = """<product><adsHeader><mode>IW</mode><swath>IW</swath>
    <polarisation>VV</polarisation></adsHeader><imageAnnotation><imageInformation>
    <numberOfSamples>7</numberOfSamples><numberOfLines>5</numberOfLines>
    </imageInformation></imageAnnotation></product>"""
    safe = _safe_product(tmp_path, annotation_values=(annotation,))

    with pytest.raises(Sentinel1GeoreferencingError, match="no usable geolocation grid"):
        associate_s1_measurements(safe)


def test_publication_uses_the_serving_annotation_byte_limit(tmp_path: Path) -> None:
    safe = _safe_product(tmp_path)
    annotation = safe / "annotation" / "s1a-iw-grd-vv-example.xml"
    with annotation.open("wb") as stream:
        stream.seek(MAX_ANNOTATION_BYTES)
        stream.write(b" ")

    with pytest.raises(Sentinel1GeoreferencingError, match="exceeds the size limit"):
        associate_s1_measurements(safe)
