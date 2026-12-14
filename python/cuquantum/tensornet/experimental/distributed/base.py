# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Deprecated import path; it will be removed in a future release.

``ProcessGrid`` and ``BlockCyclic`` are the classes of
:mod:`nvmath.distributed.distribution`; import them from there.
"""

import warnings

__all__ = []

_MOVED = {
    "ProcessGrid": (
        "nvmath.distributed.distribution.ProcessGrid "
        "(replica layers now require ProcessGrid(replication_factor=...))"
    ),
    "BlockCyclic": (
        "nvmath.distributed.distribution.BlockCyclic "
        "(block_sizes entries must be positive integers, or block_sizes=None)"
    ),
    "LocalTensorLayout": "the sample helpers; this class is deprecated",
    "get_local_layout": "the sample helpers; this function is deprecated",
}


def __getattr__(name):
    if name not in _MOVED:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    warnings.warn(
        f"{__name__}.{name} is deprecated and will be removed in a future release; use {_MOVED[name]}",
        DeprecationWarning,
        stacklevel=2,
    )
    if name in ("ProcessGrid", "BlockCyclic"):
        from nvmath.distributed import distribution

        return getattr(distribution, name)
    from . import _legacy

    return getattr(_legacy, name)
