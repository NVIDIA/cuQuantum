# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Argument and shard checks of the distributed Network.

These checks run on every process before nvmath-python is called; the caller agrees their
outcome across the processes (see ``runtime.agree``).
"""

from __future__ import annotations

from types import SimpleNamespace

from nvmath.internal import utils as nvmath_utils
from nvmath.internal.tensor_wrapper import wrap_operand

from ....configuration import NetworkOptions
from . import layout as _layout
from . import operand_utils as _utils
from . import options as _options
from . import runtime as _runtime
from . import shapes as _shapes

__all__ = ["OPERAND_NAMES", "SUPPORTED_PACKAGES", "check_replacement", "check_shards", "metadata", "prepare"]

OPERAND_NAMES = ("the first operand", "the second operand")
SUPPORTED_PACKAGES = ("cupy", "numpy")


def metadata(wrapped):
    """What a replacement operand must share with the operand it replaces."""
    return tuple(wrapped.shape), wrapped.dtype, tuple(wrapped.strides), wrapped.name, wrapped.device_id


def prepare(operands, out, qualifiers, options):
    """The rank-local argument checks of a network; the result describes the call."""
    network_options = nvmath_utils.check_or_create_options(NetworkOptions, options, "network options")
    if network_options.handle is not None:
        raise ValueError(
            "a distributed network does not accept options.handle: nvmath-python creates and caches "
            "the cuTENSORMp handle. (The handle of decompose's options is a cuTensorNet handle, "
            "a different object.)"
        )
    runtime_device = _runtime.get_nvmath_context().device_id
    if network_options.device_id is not None and network_options.device_id != runtime_device:
        raise ValueError(
            f"options.device_id={network_options.device_id} differs from the device of the nvmath.distributed "
            f"runtime on this process ({runtime_device}); a distributed network always uses the device of the runtime"
        )
    plain, arrays, distributions = _utils.split_operands(operands)
    if len(arrays) != 2:
        _utils.not_yet_supported(f"a network of {len(arrays)} operands (distributed networks currently support two)")
    expression = _utils.expression(plain)
    inputs, output = _shapes.mode_terms(expression)
    if len(inputs) != len(arrays):
        raise ValueError(f"the expression has {len(inputs)} input terms for {len(arrays)} operands")
    out_array, out_distribution = _utils.check_out(out)

    # Wrapping an operand is what nvmath does before its first collective call, and it raises
    # for an unsupported object: do it here, where the outcome is agreed.
    wrapped = [wrap_operand(array) for array in arrays]
    local_shapes = [tuple(int(extent) for extent in operand.shape) for operand in wrapped]
    for name, term, shape in zip(OPERAND_NAMES, inputs, local_shapes):
        if len(shape) != len(term):
            raise ValueError(f"{name} has {len(shape)} modes, but its term of the expression has {len(term)}")
    wrapped_out = out_shape = None
    if out_array is not None:
        wrapped_out = wrap_operand(out_array)
        out_shape = tuple(int(extent) for extent in wrapped_out.shape)
        if len(out_shape) != len(output):
            raise ValueError(f"the output array has {len(out_shape)} modes, but the expression has {len(output)}")
    block_cyclic = [
        _layout.as_block_cyclic(distribution, name, len(term))
        for distribution, name, term in zip(
            (*distributions, out_distribution), (*OPERAND_NAMES, "the output"), (*inputs, output)
        )
    ]
    nvmath_qualifiers = _options.contraction_qualifiers(qualifiers, len(arrays))
    nvmath_options = _options.contraction_options(
        compute_type=network_options.compute_type,
        logger=network_options.logger,
        blocking=network_options.blocking,
        allocator=network_options.allocator,
        memory_limit=network_options.memory_limit,
    )
    for name, operand in (*zip(OPERAND_NAMES, wrapped), ("the output array", wrapped_out)):
        if operand is not None and operand.name not in SUPPORTED_PACKAGES:
            raise NotImplementedError(
                f"{name} is a {operand.name} array: distributed networks currently take CuPy and NumPy arrays only"
            )
    return SimpleNamespace(
        expression=expression,
        inputs=inputs,
        output=output,
        arrays=arrays,
        wrapped=wrapped,
        wrapped_out=wrapped_out,
        distributions=[*distributions, out_distribution],
        block_cyclic=block_cyclic,
        local_shapes=local_shapes,
        out_array=out_array,
        out_shape=out_shape,
        qualifiers=nvmath_qualifiers,
        options=nvmath_options,
    )


def check_shards(spec, summed_shapes, rank, nranks):
    """Check this process's shards against the global shapes reconstructed from the shards of all processes.

    nvmath-python checks the same things, but on each process separately, after a collective
    call: a process that fails there leaves its peers waiting.
    """
    global_shapes = []
    for block_cyclic, name, local, total in zip(spec.block_cyclic, OPERAND_NAMES, spec.local_shapes, summed_shapes):
        shape = _shapes.global_shape(block_cyclic, total, nranks, name)
        expected = tuple(block_cyclic.shape(rank, shape))
        if expected != local:
            raise ValueError(
                f"the local shard of {name} has shape {local} on rank {rank}, but its distribution gives "
                f"{expected} for the global shape {shape}"
            )
        global_shapes.append(shape)
    out_global = _shapes.output_global_shape(spec.inputs, spec.output, global_shapes)
    if spec.out_shape is not None:
        expected = tuple(spec.block_cyclic[2].shape(rank, out_global))
        if expected != spec.out_shape:
            raise ValueError(
                f"the output array has shape {spec.out_shape} on rank {rank}, but the output distribution "
                f"gives {expected} for the global output shape {out_global}"
            )


def check_replacement(operands, out, *, operand_metadata, out_metadata, released):
    """Check the arguments of ``reset_operands`` of a network that is not freed.

    ``operand_metadata`` and ``out_metadata`` (``None`` without an output array) describe the
    arrays being replaced, as :func:`metadata` returns them.
    """
    if len(operands) not in (0, 2):
        raise ValueError(f"reset_operands needs both local shards or none, got {len(operands)}")
    if not operands and out is None:
        raise ValueError("reset_operands needs operands, out, or both")
    if any(_utils.is_distributed_operand(operand) for operand in operands):
        raise TypeError(
            "reset_operands takes the local arrays only: the distributions are those given at construction"
        )
    if out is not None and out_metadata is None:
        raise ValueError(
            "out can only be reset for a network created with an output array: with (None, distribution) "
            "the output is allocated for every contraction"
        )
    if released:
        if not operands:
            raise ValueError("after release_operands(), reset_operands needs both local shards")
        if out is None and out_metadata is not None:
            raise ValueError("after release_operands(), reset_operands needs out, the output array, too")
    replacements = [*zip(OPERAND_NAMES, operands, operand_metadata)]
    if out is not None:
        replacements.append(("the output array", out, out_metadata))
    for name, array, expected in replacements:
        shape, dtype, strides, package, device = metadata(wrap_operand(array))
        for what, actual, required in zip(
            ("shape", "data type", "strides", "array package", "device"),
            (shape, dtype, strides, package, device),
            expected,
        ):
            if actual != required:
                raise ValueError(
                    f"{name} must have the {what} of the array it replaces: {required}, got {actual}"
                )
