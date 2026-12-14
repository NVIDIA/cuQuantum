# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""
QR Example using NumPy ndarray.

The decomposition results are also NumPy ndarrays.
"""
import numpy as np

from cuquantum.tensornet import tensor


a = np.ones((3,2,4,5))

q, r = tensor.decompose("ijab->ixa,xbj", a)
print(q)
print(r)

