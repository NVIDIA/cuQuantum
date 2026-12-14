# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Expression parsing and result-shaping helpers for distributed decomposition."""

from __future__ import annotations

from types import SimpleNamespace

import numpy

from cuquantum.bindings import cutensornet as cutn

from ...._internal import decomposition_utils, einsum_parser
from . import tensor_utils


def parse_distributed_decompose(subscripts: str, global_shape: tuple[int, ...]):
    """Parse a decomposition expression against global extents."""
    inputs_raw, outputs_raw = decomposition_utils.parse_decomposition_subscripts(
        subscripts
    )
    if len(inputs_raw) != 1:
        raise ValueError(
            "distributed decompose currently supports a single input operand"
        )

    morpher = einsum_parser.select_morpher(False)
    inputs = [einsum_parser.parse_single(term) for term in inputs_raw]
    outputs = [einsum_parser.parse_single(term) for term in outputs_raw]

    if any(Ellipsis in term for term in inputs + outputs):
        raise NotImplementedError(
            "Ellipsis is not supported in distributed decompose"
        )

    fake = SimpleNamespace(shape=global_shape)
    einsum_parser.check_einsum_with_operands(inputs, [fake], morpher)

    all_modes, _, _, _, _ = einsum_parser.map_modes(
        inputs + outputs, None, 0, morpher
    )
    inputs = all_modes[:1]
    outputs = all_modes[1:]

    contracted = set(einsum_parser.infer_output_mode_labels(outputs))
    if contracted != set(inputs[0]):
        raise ValueError(
            "The contracted outcome from the right hand side of the expression "
            "does not match the input"
        )

    size_dict = {mode: extent for mode, extent in zip(inputs[0], global_shape)}
    mid_extent = decomposition_utils.compute_mid_extent(size_dict, inputs, outputs)
    return inputs, outputs, size_dict, mid_extent


def output_global_shapes(outputs, size_dict, mid_extent):
    shared = list(set(outputs[0]) & set(outputs[1]))[0]
    return [
        tuple(size_dict[m] if m != shared else mid_extent for m in modes)
        for modes in outputs
    ]


# Singular values carry the real type of the operand's precision; the library
# writes that type into the s buffer, so a wider buffer would reinterpret raw
# bits rather than widen values.
SVD_S_DTYPE = {
    "float32": "float32",
    "float64": "float64",
    "complex64": "float32",
    "complex128": "float64",
}


def s_dtype_for(dtype_name):
    try:
        return SVD_S_DTYPE[dtype_name]
    except KeyError:
        raise ValueError(f"dtype {dtype_name} not supported") from None


def query_realized_layout(handle, desc, num_modes):
    """Read the realized global extents, rank-local extents, and local
    element strides that the library published into an output descriptor
    during execution."""
    _, _, extents, _ = cutn.get_tensor_details(handle, desc)
    buf = numpy.empty(num_modes, dtype=numpy.int64)
    cutn.tensor_descriptor_get_attribute(
        handle,
        desc,
        cutn.TensorDescriptorAttribute.LOCAL_EXTENTS,
        buf.ctypes.data,
        buf.nbytes,
    )
    local_extents = tuple(int(extent) for extent in buf)
    cutn.tensor_descriptor_get_attribute(
        handle,
        desc,
        cutn.TensorDescriptorAttribute.ELEMENT_STRIDES,
        buf.ctypes.data,
        buf.nbytes,
    )
    element_strides = [int(stride) for stride in buf]
    return tuple(int(extent) for extent in extents), local_extents, element_strides


def realized_local_view(handle, desc, local):
    """Return the zero-copy view of ``local`` that holds the realized output
    after value-based truncation, together with the realized global shape.

    The library compacts the kept data inside the capacity buffer and
    publishes the realized extents and compact column-major local strides in
    the output descriptor during execution.
    """
    global_shape, local_extents, element_strides = query_realized_layout(
        handle, desc, len(tensor_utils.array_shape(local))
    )
    if local_extents == tensor_utils.array_shape(local):
        return local, global_shape
    return tensor_utils.as_strided_view(local, local_extents, element_strides), global_shape
