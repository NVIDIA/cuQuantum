# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""
truncated SVD Example using NumPy ndarray. Return truncation information.

The decomposition results are also NumPy ndarrays.
"""
import numpy as np

from cuquantum.tensornet import tensor
import cuquantum.bindings.cutensornet as cutn

a = np.ones((3,2,4,5))


handle = cutn.create()
options = {
    'handle': handle
}
q, r = tensor.decompose("ijab->ixa,xbj", a, options=options, execution={'device_id': 0})

cutn.destroy(handle)

print(q)
print(r)

