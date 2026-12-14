# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Shard array, allocation, and descriptor helpers."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy
from nvmath.internal import typemaps
from nvmath.internal import utils as nvmath_utils
from nvmath.internal.tensor_wrapper import wrap_operand

from cuquantum.bindings import cutensornet as cutn

from . import layout as _layout


def as_shape(shape: Sequence[int], name: str = "shape") -> tuple[int, ...]:
    try:
        shape = tuple(shape)
    except TypeError as exc:
        raise TypeError(f"{name} must be a sequence of integers") from exc
    if any(type(extent) is not int for extent in shape):
        raise TypeError(f"{name} must be a sequence of integers, got {shape}")
    if any(extent < 0 for extent in shape):
        raise ValueError(f"{name} dimensions must be nonnegative, got {shape}")
    return shape


def dtype_name(dtype: Any) -> str:
    """Normalize a dtype spec (string, NumPy/CuPy dtype, or torch dtype) to
    the name string nvmath's allocators take."""
    if isinstance(dtype, str):
        return dtype
    if type(dtype).__module__.split(".", 1)[0] == "torch":
        return str(dtype).split(".")[-1]
    return numpy.dtype(dtype).name


def array_shape(local: Any) -> tuple[int, ...]:
    try:
        return tuple(int(extent) for extent in local.shape)
    except Exception as exc:
        raise TypeError(
            f"the local operand must be an array with a .shape attribute, got {type(local)}"
        ) from exc


def as_strided_view(local: Any, shape: Sequence[int], element_strides: Sequence[int]):
    """Zero-copy view of ``local``'s allocation with the given shape and
    element strides; the view keeps the backing allocation alive."""
    shape = tuple(int(extent) for extent in shape)
    module_name = type(local).__module__.split(".", 1)[0]
    if module_name == "cupy":
        import cupy

        strides_bytes = tuple(int(stride) * local.itemsize for stride in element_strides)
        return cupy.lib.stride_tricks.as_strided(local, shape=shape, strides=strides_bytes)
    if module_name == "torch":
        return local.as_strided(shape, tuple(int(stride) for stride in element_strides))
    raise TypeError(
        f"Unsupported array package for strided views: "
        f"{type(local).__module__}.{type(local).__name__}"
    )


def is_canonical_local(shape: Sequence[int], element_strides: Sequence[int]) -> bool:
    """True if a shard is compact column-major (or empty).

    The stride of an extent-one mode never contributes to an address, so it
    is excluded from the comparison.
    """
    if 0 in shape:
        return True
    canonical = _layout.canonical_element_strides(shape)
    return all(
        extent <= 1 or int(stride) == expected
        for extent, stride, expected in zip(shape, element_strides, canonical)
    )


def as_canonical_local(local: Any, *, stream_holder=None):
    """Return ``local`` in compact column-major layout, copying (on the
    stream of ``stream_holder``) only when it is not already."""
    shape = array_shape(local)
    wrapped = wrap_operand(local)
    if is_canonical_local(shape, wrapped.strides):
        return local
    module_name = type(local).__module__.split(".", 1)[0]
    if module_name == "cupy":
        import cupy

        with nvmath_utils.device_ctx(int(wrapped.device_id)), stream_holder.ctx:
            return cupy.asfortranarray(local)
    if module_name == "torch":
        holder = nvmath_utils.create_empty_tensor(
            type(wrapped),
            shape,
            wrapped.dtype,
            wrapped.device_id,
            stream_holder,
            verify_strides=False,
            strides=_layout.canonical_element_strides(shape),
        )
        with stream_holder.ctx:
            holder.tensor.copy_(local)
        return holder.tensor
    raise TypeError(
        f"Unsupported array package for canonical staging: "
        f"{type(local).__module__}.{type(local).__name__}"
    )


def allocate_canonical(shape, *, dtype, like, stream_holder=None):
    """Allocate an empty compact column-major array in ``like``'s package and
    device, stream-ordered on ``stream_holder``."""
    wrapped_like = wrap_operand(like)
    holder = nvmath_utils.create_empty_tensor(
        type(wrapped_like),
        tuple(shape),
        dtype_name(dtype),
        wrapped_like.device_id,
        stream_holder,
        verify_strides=False,
        strides=_layout.canonical_element_strides(shape),
    )
    return holder.tensor


def create_distributed_tensor_descriptor(handle, distribution, global_shape, modes, dtype):
    """Create a cuTensorNet distributed descriptor with compact column-major
    local storage (null element and block strides)."""
    blocks = _layout.resolved_block_sizes(distribution, global_shape)
    return cutn.create_distributed_tensor_descriptor(
        handle,
        len(modes),
        list(global_shape),
        0,
        list(blocks),
        0,
        list(distribution.process_grid.shape),
        list(modes),
        typemaps.NAME_TO_DATA_TYPE[dtype_name(dtype)],
    )
