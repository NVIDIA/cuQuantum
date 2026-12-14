# SPDX-FileCopyrightText: Copyright (c) 2021-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

""" Interface for pluggable memory handlers.
"""

__all__ = ['BaseCUDAMemoryManager', 'MemoryPointer', 'MemoryLimitExceeded']

import warnings

import nvmath.memory

_DEPRECATED_NVMATH_ATTRS = frozenset({'BaseCUDAMemoryManager', 'MemoryPointer'})


def __getattr__(name):
    if name in _DEPRECATED_NVMATH_ATTRS:
        warnings.warn(
            f"cuquantum.memory.{name} is deprecated and will be removed in a future release; use nvmath.{name} instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        return getattr(nvmath.memory, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


class MemoryLimitExceeded(MemoryError):
    """
    This exception is raised when the operation requires more device memory than what was specified in operation options.

    Attributes:
        - limit: int
            The memory limit in bytes.
        - requirement: int
            Memory required to perform the operation.
        - device_id: int
            The device selected to run the operation.

    """
    limit: int
    device_id: int
    requirement: int

    def __init__(self,
                 limit:int,
                 requirement:int,
                 device_id:int):
        message = f"""GPU memory limit exceeded. Device id: {device_id}.
The memory limit is {limit}, while the minimum workspace size needed is {requirement}.
"""

        super().__init__(message)
        self.limit = limit
        self.requirement = requirement
        self.device_id = device_id