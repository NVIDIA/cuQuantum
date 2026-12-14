# SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""
QR Example using NumPy ndarray. Specify the CUDA stream for the computation.

When NumPy operands are used, the stream must be a pointer to a CUDA stream or a cuda.core.Stream object.

The decomposition results are also NumPy ndarrays.
"""
import numpy as np
try:
    from cuda.core import Device
except ImportError:
    from cuda.core.experimental import Device

from cuquantum.tensornet import tensor

d0 = Device(0)
d0.set_current()
s = d0.create_stream()

a = np.ones((3,2,4,5))

q, r = tensor.decompose("ijab->ixa,xbj", a, stream=s)
print(q)
print(r)

