# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Deprecated import path; it will be removed in a future release.

The distributed contraction is
:class:`cuquantum.tensornet.experimental.distributed.Network`.
"""

import warnings

__all__ = []

_MOVED = {
    "distributed_binary_contraction": "cuquantum.tensornet.experimental.distributed.contract",
    "DistributedBinaryContraction": "cuquantum.tensornet.experimental.distributed.Network",
    "DistributedContractionOptions": "cuquantum.tensornet.NetworkOptions",
}


def __getattr__(name):
    if name not in _MOVED:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    warnings.warn(
        f"{__name__}.{name} is deprecated and will be removed in a future release; use {_MOVED[name]}",
        DeprecationWarning,
        stacklevel=2,
    )
    from . import _legacy

    return getattr(_legacy, name)
