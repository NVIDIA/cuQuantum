# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""
SVD Example using NumPy ndarray.

The decomposition results are also NumPy ndarrays.
"""
import numpy as np

from cuquantum.tensornet import tensor


a = np.ones((3,2,4,5))

u, s, v = tensor.decompose("ijab->ixa,xbj", a, method=tensor.SVDMethod())
print(s)

