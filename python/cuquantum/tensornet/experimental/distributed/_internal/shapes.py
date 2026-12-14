# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Global shapes of distributed tensors, reconstructed from the local shards of every process.

The reconstruction does not depend on how the process grid orders the ranks: every index of a
mode lives on exactly one grid coordinate of that mode, and ``nranks / grid extent`` ranks share
each coordinate, so the local extents of all ranks sum to ``global extent * nranks / grid extent``.
The expected shard shape for a global shape is then taken from the distribution itself
(``Distribution.shape``).
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy
from nvmath.distributed.process_group import ReductionOp

from ...._internal import einsum_parser

__all__ = ["global_shape", "mode_terms", "output_global_shape", "sum_local_shapes"]


def sum_local_shapes(process_group, local_shapes: Sequence[Sequence[int]]) -> list[tuple[int, ...]]:
    """Sum the local shape of each tensor over all processes (one buffer allreduce).

    Every process must pass shapes of the same lengths, in the same order.
    """
    buffer = numpy.concatenate([numpy.asarray(shape, dtype=numpy.int64) for shape in local_shapes])
    process_group.allreduce_buffer(buffer, op=ReductionOp.SUM)
    sums, start = [], 0
    for shape in local_shapes:
        sums.append(tuple(int(v) for v in buffer[start : start + len(shape)]))
        start += len(shape)
    return sums


def global_shape(distribution, summed_shape: Sequence[int], nranks: int, name: str) -> tuple[int, ...]:
    """The global shape of a tensor from the sum of its local shapes over all processes.

    ``distribution`` is a ``BlockCyclic`` bound to the number of modes of the tensor.
    """
    grid = distribution.process_grid
    if math.prod(grid.shape) * grid.replication_factor != nranks:
        raise ValueError(
            f"the process grid of {name} (shape {tuple(grid.shape)}, replication factor "
            f"{grid.replication_factor}) does not cover the {nranks} processes"
        )
    shape = []
    for mode, (total, extent) in enumerate(zip(summed_shape, grid.shape)):
        sharers = nranks // extent
        value, remainder = divmod(total, sharers)
        if remainder:
            raise ValueError(
                f"the local shards of {name} are inconsistent along mode {mode}: their extents sum to {total}, "
                f"which is not a multiple of {sharers}, the number of processes sharing a grid coordinate"
            )
        shape.append(value)
    return tuple(shape)


def mode_terms(expression: str):
    """The input terms and the output term of an einsum expression, as tuples of mode labels.

    An implicit output is the labels that appear once, in sorted order, as in ``numpy.einsum``.
    """
    inputs, output = einsum_parser.parse_einsum_str(expression)
    inputs = [tuple(term) for term in inputs]
    if any(Ellipsis in term for term in inputs) or (output is not None and Ellipsis in output):
        raise NotImplementedError("an ellipsis in the expression is not yet supported for distributed networks")
    if output is None:
        counts = {}
        for term in inputs:
            for mode in term:
                counts[mode] = counts.get(mode, 0) + 1
        output = tuple(sorted(mode for mode, count in counts.items() if count == 1))
    return inputs, tuple(output)


def output_global_shape(inputs, output, global_shapes: Sequence[Sequence[int]]) -> tuple[int, ...]:
    """The global shape of the output, from the global shapes of the inputs."""
    extents = {}
    for term, shape in zip(inputs, global_shapes):
        for mode, extent in zip(term, shape):
            if extents.setdefault(mode, extent) != extent:
                raise ValueError(f"inconsistent extent for mode {mode!r}: {extents[mode]} and {extent}")
    missing = [mode for mode in output if mode not in extents]
    if missing:
        raise ValueError(f"the output mode {missing[0]!r} does not appear in the inputs")
    return tuple(extents[mode] for mode in output)
