# AllenAI Sentinel-2 vessel detector source

These files originate from `allenai/rslearn_projects` revision
`3da8944d69adb33db34b9bd8a30c361cefcc18ce` under Apache-2.0:

- `__init__.py` from `rslp/sentinel2_vessels/__init__.py`; modified by NVIDIA. The
  docstring names the pinned revision, and the `workflows` registry and its imports of
  `predict_pipeline` and `write_entries` are removed, so importing the package does not
  need the unbundled `write_entries` module.
- `predict_pipeline.py` from `rslp/sentinel2_vessels/predict_pipeline.py`; modified by
  NVIDIA. The metrics import is changed to use the local module.
- `prom_metrics.py` from `rslp/sentinel2_vessels/prom_metrics.py`; unchanged.
- `config.yaml` from `data/sentinel2_vessels/config.yaml`; unchanged.

GeoNeMo uses only the local-file, detector-only path. Cloud acquisition, attribute
inference, API serving, reporting, and infrastructure filtering are not invoked.
The base image still supplies the general `rslearn`/`rslp` dependency packages and
the separately pinned checkpoint; this subtree is authoritative for the vessel
pipeline configuration and orchestration used by the worker.

Modified files carry an NVIDIA modification notice below the upstream docstring.
NVIDIA's modifications are licensed under Apache-2.0, like the upstream files; the
upstream `LICENSE` is unchanged.
