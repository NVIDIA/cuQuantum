# SPDX-FileCopyrightText: Copyright (c) 2021-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

""" Deprecated interface for pluggable memory handlers.

The memory manager protocol and the memory pointer class now come from nvmath-python, and
:class:`cuquantum.densitymat.WorkStream` follows the :class:`nvmath.BaseCUDAMemoryManager` protocol.
"""

__all__ = []

import warnings

import nvmath.memory

_DEPRECATED_NVMATH_ATTRS = frozenset({'BaseCUDAMemoryManager', 'MemoryPointer'})


def __getattr__(name):
    if name in _DEPRECATED_NVMATH_ATTRS:
        warnings.warn(
            f"cuquantum.densitymat.memory.{name} is deprecated and will be removed in a future release; "
            f"use nvmath.{name} instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        # Not cached, so that the warning is raised on every access
        return getattr(nvmath.memory, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
