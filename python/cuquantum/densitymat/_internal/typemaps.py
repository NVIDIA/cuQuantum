# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

import numbers
from typing import Optional, Union

import cuquantum.bindings.cudensitymat as cudm

#: Default compute types of the supported data types.
CUDENSITYMAT_COMPUTE_TYPE_MAP = {
    "float64": cudm.ComputeType.COMPUTE_64F,
    "complex128": cudm.ComputeType.COMPUTE_64F,
    "float32": cudm.ComputeType.COMPUTE_32F,
    "complex64": cudm.ComputeType.COMPUTE_32F,
    }

#: Values accepted as a compute type by the Python API: a data type name (its default compute type), or a
#: ``cuquantum.bindings.cudensitymat.ComputeType`` / ``cuquantum.ComputeType`` enumerator (or its integer value).
ComputeTypeLike = Union[str, int]


def is_default_compute_type(compute_type: Optional[ComputeTypeLike]) -> bool:
    """
    Returns ``True`` for the values standing for the default compute type: ``None`` and
    ``cuquantum.ComputeType.COMPUTE_DEFAULT`` (the integer 0).
    """
    if compute_type is None:
        return True
    return isinstance(compute_type, numbers.Integral) and not isinstance(compute_type, bool) and int(compute_type) == 0


def effective_compute_type(compute_type: Optional[ComputeTypeLike], default: ComputeTypeLike) -> ComputeTypeLike:
    """
    Returns the compute type which a request stands for: ``default`` (a data type name or a compute type) for ``None``
    and ``cuquantum.ComputeType.COMPUTE_DEFAULT``, otherwise ``compute_type`` as given. There is no other source of a
    default, in particular none in the :class:`WorkStream`, which may serve objects of several data types.
    """
    return default if is_default_compute_type(compute_type) else compute_type


def resolve_compute_type(compute_type: Optional[ComputeTypeLike], default_dtype: str) -> cudm.ComputeType:
    """
    Returns the cuDensityMat compute type requested by ``compute_type``.

    Args:
        compute_type: The requested compute type: ``None`` or ``cuquantum.ComputeType.COMPUTE_DEFAULT`` (0) for the
            default compute type of ``default_dtype``; a data type name (``"float32"``, ``"float64"``,
            ``"complex64"``, ``"complex128"``) for its default compute type; or a
            ``cuquantum.bindings.cudensitymat.ComputeType`` enumerator, a ``cuquantum.ComputeType`` enumerator or an
            integer with the value of a ``cuquantum.bindings.cudensitymat.ComputeType`` enumerator.
        default_dtype: The data type name whose default compute type ``None`` and ``COMPUTE_DEFAULT`` stand for.

    Raises:
        ValueError: If ``compute_type`` is a string which is not a supported data type name, or a value which is not
            a cuDensityMat compute type.
        TypeError: If ``compute_type`` is neither ``None``, a string, nor an integer (enumerator).
    """
    if compute_type is None:
        return CUDENSITYMAT_COMPUTE_TYPE_MAP[default_dtype]
    if isinstance(compute_type, str):
        try:
            return CUDENSITYMAT_COMPUTE_TYPE_MAP[compute_type]
        except KeyError:
            raise ValueError(
                f"Unsupported compute type {compute_type!r}: expected one of the data type names "
                f"{sorted(CUDENSITYMAT_COMPUTE_TYPE_MAP)} or a ComputeType enumerator."
            ) from None
    if isinstance(compute_type, bool) or not isinstance(compute_type, numbers.Integral):
        raise TypeError(
            f"The compute type must be a data type name or a ComputeType enumerator, got {type(compute_type).__name__}."
        )
    value = int(compute_type)
    if value == 0:  # cuquantum.ComputeType.COMPUTE_DEFAULT
        return CUDENSITYMAT_COMPUTE_TYPE_MAP[default_dtype]
    try:
        return cudm.ComputeType(value)
    except ValueError:
        raise ValueError(
            f"Unsupported compute type {compute_type!r}: it is not a cuDensityMat compute type "
            f"({', '.join(member.name for member in cudm.ComputeType)})."
        ) from None
