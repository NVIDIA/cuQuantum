# SPDX-FileCopyrightText: Copyright (c) 2021-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""
Example using NumPy ndarrays. Specify CUDA stream for the computation.

When NumPy operands are used, the stream must be a pointer to a CUDA stream or a cuda.core.Stream object.

The contraction result is also a NumPy ndarray.
"""
import numpy as np
try:
    from cuda.core import Device
except ImportError:
    from cuda.core.experimental import Device

from cuquantum.tensornet import contract

d0 = Device(0)
d0.set_current()
s = d0.create_stream()

a = np.ones((3,2))
b = np.ones((2,3))

r = contract("αβ,βγ->αγ", a, b, stream=s)
print(r)

