# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""
truncated SVD Example using NumPy ndarray. Return truncation information.

The decomposition results are also NumPy ndarrays.
"""
import numpy as np

from cuquantum.tensornet import tensor


a = np.ones((3,2,4,5))

method = {'max_extent': 4,
          'abs_cutoff': 0.1,
          'rel_cutoff': 0.1}

# equivalent usage below:
#method = tensor.SVDMethod(**method)

u, s, v, info = tensor.decompose("ijab->ixa,xbj", a, method=method, return_info=True)
print(s)
print(info)

