# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Experimental distributed tensor operations.

Distributions (``ProcessGrid``, ``BlockCyclic``, ...) are the classes of
:mod:`nvmath.distributed.distribution`; import them from there.
:mod:`.tensor` provides the distributed :func:`~.tensor.decompose`, and :class:`Network`
and :func:`contract` contract tensors distributed in the same way.
"""

import warnings

from . import tensor
from .network import Network, contract
# Deprecated import paths, kept importable for one release.
from . import base, contraction

__all__ = ["Network", "contract", "tensor"]

# Names that now live in nvmath.distributed.distribution.
_NVMATH_DISTRIBUTION = ("ProcessGrid", "BlockCyclic")

_DEPRECATED = {
    "ProcessGrid": (
        "use nvmath.distributed.distribution.ProcessGrid "
        "(replica layers now require ProcessGrid(replication_factor=...))"
    ),
    "BlockCyclic": (
        "use nvmath.distributed.distribution.BlockCyclic "
        "(block_sizes entries must be positive integers, or block_sizes=None)"
    ),
    "DistributedTensor": "pass local arrays and BlockCyclic distributions directly",
    "DistributedDecompositionOptions": "use cuquantum.tensornet.tensor.DecompositionOptions",
    "distributed_decompose": "use cuquantum.tensornet.experimental.distributed.tensor.decompose",
    "empty_local": "allocate with the array package using distribution.shape(rank, global_shape)",
    "LocalTensorLayout": "this class is deprecated",
    "get_local_layout": "this function is deprecated",
    "distributed_binary_contraction": "use cuquantum.tensornet.experimental.distributed.contract",
    "DistributedBinaryContraction": "use cuquantum.tensornet.experimental.distributed.Network",
    "DistributedContractionOptions": "use cuquantum.tensornet.NetworkOptions",
}


def __getattr__(name):
    if name not in _DEPRECATED:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    warnings.warn(
        f"{__name__}.{name} is deprecated and will be removed in a future release; {_DEPRECATED[name]}",
        DeprecationWarning,
        stacklevel=2,
    )
    if name in _NVMATH_DISTRIBUTION:
        from nvmath.distributed import distribution

        return getattr(distribution, name)
    from . import _legacy

    return getattr(_legacy, name)
