# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""
SVD Example using CuPy ndarray.

The decomposition results are also CuPy ndarrays.
"""
import cupy as cp

from cuquantum.tensornet import tensor


a = cp.ones((3,2,4,5))

u, s, v = tensor.decompose("ijab->ixa,xbj", a, method=tensor.SVDMethod())
print(s)

