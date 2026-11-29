# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Class decorators that mark pytorch modules as incompatible with TensorRT and
# ONNX export. They set a tensor_rt/onnx_fails bool class attribute and append
# a small banner + reason blurb to the class docstring
def tensor_rt_fails[T: type](cls: T, reason: str = '') -> T: ...
def onnx_fails[T: type](cls: T, reason: str = '') -> T: ...
