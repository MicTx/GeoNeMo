#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Convert the pinned xView3 checkpoint without executing pickle globals."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np


def _plain(value):
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Mapping):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return [_plain(item) for item in value]
    raise TypeError(f"checkpoint config contains an unsafe value: {type(value).__name__}")


def _numpy_safe_globals():
    # Import the reviewed pickle submodule explicitly. NumPy 1.26 can expose
    # an incomplete lazy `_core` package even though `core.multiarray` exists.
    scalar = importlib.import_module("numpy.core.multiarray").scalar
    return [np.dtype, (scalar, "numpy.core.multiarray.scalar"), type(np.dtype(np.float64))]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--weights-output", type=Path, required=True)
    parser.add_argument("--config-output", type=Path, required=True)
    args = parser.parse_args()

    # Validate immutable identity before even auditing the pickle container.
    expected_hash = "d5a5313db02d37c6ffd13ecf044ee94e0350c2f9bf7225c62f7d7095a8eaf6ee"
    if (
        args.source.is_symlink()
        or not args.source.is_file()
        or args.source.stat().st_size != 121_712_865
        or hashlib.sha256(args.source.read_bytes()).hexdigest() != expected_hash
    ):
        raise SystemExit("source checkpoint does not match its reviewed identity")
    try:
        import torch
        from safetensors.torch import save_file
    except ImportError as exc:
        raise SystemExit(
            "prepare-model requires torch with weights_only support and safetensors"
        ) from exc

    audit = getattr(torch.serialization, "get_unsafe_globals_in_checkpoint", None)
    safe_globals = getattr(torch.serialization, "safe_globals", None)
    if audit is None or safe_globals is None:
        raise SystemExit(
            "installed torch must expose get_unsafe_globals_in_checkpoint and safe_globals"
        )
    observed_globals = set(audit(args.source))
    expected_globals = {"numpy.dtype", "numpy.core.multiarray.scalar"}
    if observed_globals != expected_globals:
        raise SystemExit(
            "checkpoint unsafe-global audit differs from the reviewed allowlist: "
            f"expected={sorted(expected_globals)}, observed={sorted(observed_globals)}"
        )
    # NumPy dtype objects are dynamically constructed and therefore do not
    # appear in the static pickle-global audit. The released fold-0 checkpoint
    # contains float64 metadata, so allow precisely that resulting dtype class.
    allowed_objects = _numpy_safe_globals()
    try:
        with safe_globals(allowed_objects):
            checkpoint = torch.load(args.source, map_location="cpu", weights_only=True)
    except TypeError as exc:
        raise SystemExit("installed torch does not support weights_only=True") from exc
    if not isinstance(checkpoint, Mapping):
        raise SystemExit("checkpoint root is not a mapping")
    state = checkpoint.get("model_state_dict")
    if not isinstance(state, Mapping) or not state:
        raise SystemExit("checkpoint has no model_state_dict")
    tensors = {}
    for key, value in state.items():
        if not isinstance(key, str) or not torch.is_tensor(value):
            raise SystemExit("model_state_dict must contain only string-to-tensor entries")
        tensors[key] = value.detach().contiguous().cpu()

    checkpoint_data = checkpoint.get("checkpoint_data")
    if not isinstance(checkpoint_data, Mapping):
        raise SystemExit("checkpoint has no checkpoint_data")
    config = checkpoint_data.get("config")
    if not isinstance(config, Mapping):
        raise SystemExit("checkpoint has no embedded config")
    dataset = config.get("dataset")
    model = config.get("model")
    if not isinstance(dataset, Mapping) or list(dataset.get("channels", [])) != ["vh", "vv"]:
        raise SystemExit("checkpoint channel contract is not exactly [vh, vv]")
    if not isinstance(model, Mapping):
        raise SystemExit("checkpoint model config is unavailable")

    model_config = _plain(model)
    try:
        pretrained = model_config["config"]["encoder"]["pretrained"]
    except (KeyError, TypeError) as exc:
        raise SystemExit("checkpoint lacks reviewed model.config.encoder.pretrained path") from exc
    if pretrained is not True:
        raise SystemExit(
            "checkpoint model.config.encoder.pretrained differs from the reviewed true value"
        )
    model_config["config"]["encoder"]["pretrained"] = False
    runtime_overrides = {"model.config.encoder.pretrained": {"from": True, "to": False}}

    save_file(tensors, str(args.weights_output), metadata={"format": "pt"})
    args.config_output.write_text(
        json.dumps(
            {
                "channels": ["vh", "vv"],
                "model": model_config,
                "normalization": {
                    "kind": "sigmoid",
                    "midpoint_db": -20.0,
                    "temperature": 0.18,
                },
                "runtime_overrides": runtime_overrides,
            },
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
