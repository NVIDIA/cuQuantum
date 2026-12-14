# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Layout math and validation for nvmath ``BlockCyclic`` distributions as
consumed by the cuTensorNet distributed descriptors.

cuTensorNet addresses ranks in a single order: process-grid mode zero
fastest, replica layers outermost (``activeRank = rank % P``,
``replicaId = rank // P`` with ``P = prod(process_grid.shape)``). Only
distributions whose nvmath rank mapping coincides with that order are
accepted.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy
from nvmath.distributed.distribution import (
    BlockCyclic,
    ConvertDistributionError,
    Distribution,
    ProcessGrid,
)
from nvmath.distributed.process_group import ReductionOp


def as_block_cyclic(distribution, name: str, ndim: int) -> BlockCyclic:
    """Return ``distribution`` as a ``BlockCyclic`` distribution.

    A ``BlockCyclic`` (or subclass) is returned unchanged. Any other nvmath
    distribution, such as ``Slab``, is converted with ``Distribution.to`` when
    it has an equivalent ``BlockCyclic`` form.
    """
    if isinstance(distribution, BlockCyclic):
        return distribution
    if not isinstance(distribution, Distribution):
        raise TypeError(
            f"{name} must be an nvmath.distributed.distribution distribution "
            f"(BlockCyclic or one convertible to it), got {type(distribution).__name__}"
        )
    try:
        return distribution.to(BlockCyclic, ndim=ndim)
    except (ConvertDistributionError, NotImplementedError) as exc:
        # nvmath reports conversions it does not implement (for example from
        # Box) with a bare NotImplementedError.
        detail = f": {exc}" if str(exc) else ""
        raise ValueError(
            f"{name} ({type(distribution).__name__}) cannot be converted to a BlockCyclic distribution{detail}"
        ) from exc


def validate_distribution(distribution, name: str, ndim: int) -> None:
    """Reject distributions the cuTensorNet descriptors cannot represent."""
    if not isinstance(distribution, BlockCyclic):
        raise TypeError(
            f"{name} must be an nvmath.distributed.distribution.BlockCyclic "
            f"distribution, got {type(distribution).__name__}"
        )
    grid = distribution.process_grid
    if len(grid.shape) != ndim:
        raise ValueError(
            f"{name} has {len(grid.shape)} process-grid dimensions, but the "
            f"tensor has {ndim} modes"
        )
    if grid.process_array is not None:
        raise ValueError(
            f"{name} uses a custom process_array; cuTensorNet supports only the "
            "default column-major rank order"
        )
    partitioned = sum(extent > 1 for extent in grid.shape)
    if partitioned > 1 and grid.layout != ProcessGrid.Layout.COL_MAJOR:
        raise ValueError(
            f"{name} partitions several modes with a {grid.layout.name} process "
            "grid; cuTensorNet supports only ProcessGrid.Layout.COL_MAJOR"
        )
    if any(coord != 0 for coord in distribution.first_process):
        raise ValueError(
            f"{name} has first_process={distribution.first_process}; cuTensorNet "
            "requires the first block of every mode on grid coordinate 0"
        )


def pinned_distribution(distribution, capacity_shape: Sequence[int]) -> BlockCyclic:
    """The distribution that describes the shards of a factor whose shared mode was truncated.

    The descriptor of a factor is created for the capacity extent of its shared mode, with the block sizes
    that ``distribution`` resolves to for ``capacity_shape`` (for ``block_sizes=None``, one contiguous block per
    grid coordinate of the capacity extent). After value-based truncation the library keeps the data in that
    layout and reports the realized extents. Resolving ``block_sizes=None`` again for the realized extent
    would give other blocks, so the block sizes that were passed to the library are pinned: the distribution
    then describes the shards for the realized shape.
    """
    return BlockCyclic(distribution.process_grid, resolved_block_sizes(distribution, capacity_shape))


def distribution_signature(distribution) -> tuple:
    """Rank-invariant description of a ``BlockCyclic`` distribution, for the fingerprint of a call."""
    grid = distribution.process_grid
    layout = None if grid.layout is None else grid.layout.name
    return (
        tuple(grid.shape),
        grid.replication_factor,
        layout,
        None if distribution.block_sizes is None else tuple(distribution.block_sizes),
        tuple(distribution.first_process),
    )


def grid_size(distribution) -> int:
    return math.prod(distribution.process_grid.shape)


def process_coords(distribution, rank: int) -> tuple[int, tuple[int, ...]]:
    """Return ``(replica_id, coords)`` of ``rank`` in the column-major order."""
    shape = distribution.process_grid.shape
    size = math.prod(shape)
    replica_id, active = divmod(rank, size)
    coords = []
    for extent in shape:
        active, coord = divmod(active, extent)
        coords.append(coord)
    return replica_id, tuple(coords)


def resolved_block_sizes(distribution, global_shape: Sequence[int]) -> tuple[int, ...]:
    """Return explicit per-mode block sizes for ``global_shape``.

    Distributions constructed with ``block_sizes=None`` assign one contiguous
    block per grid coordinate, which nvmath supports for extents that divide
    evenly by the grid extent.
    """
    if distribution.block_sizes is not None:
        return tuple(int(b) for b in distribution.block_sizes)
    blocks = []
    for extent, nprocs in zip(global_shape, distribution.process_grid.shape):
        if extent % nprocs != 0:
            raise ValueError(
                f"block_sizes=None requires every global extent to divide evenly by "
                f"its process-grid extent (got global shape {tuple(global_shape)} on "
                f"process grid {distribution.process_grid.shape}); pass explicit "
                "block sizes instead"
            )
        blocks.append(max(extent // nprocs, 1))
    return tuple(blocks)


def local_shape(distribution, global_shape: Sequence[int], rank: int) -> tuple[int, ...]:
    """Return the shard shape of ``rank`` (numroc per mode)."""
    blocks = resolved_block_sizes(distribution, global_shape)
    _, coords = process_coords(distribution, rank)
    shape = []
    for extent, block, nprocs, coord in zip(
        global_shape, blocks, distribution.process_grid.shape, coords
    ):
        if nprocs == 1:
            shape.append(int(extent))
            continue
        full_blocks, tail = divmod(int(extent), block)
        per_proc, extra = divmod(full_blocks, nprocs)
        local = per_proc * block
        if coord < extra:
            local += block
        elif coord == extra:
            local += tail
        shape.append(local)
    return tuple(shape)


def global_shape_contribution(distribution, local: Sequence[int], rank: int) -> numpy.ndarray:
    """This rank's contribution to the summed global extents.

    Along a partitioned mode, the replica-0 ranks whose coordinates on every
    other mode are zero contribute their local extents, which sum to the
    global extent. Along an unpartitioned mode, rank 0 contributes the full
    extent.
    """
    replica_id, coords = process_coords(distribution, rank)
    contribution = numpy.zeros(len(local), dtype=numpy.int64)
    for mode, (extent, nprocs) in enumerate(zip(local, distribution.process_grid.shape)):
        if nprocs == 1:
            if rank == 0:
                contribution[mode] = extent
        elif replica_id == 0 and all(
            coord == 0 for other, coord in enumerate(coords) if other != mode
        ):
            contribution[mode] = extent
    return contribution


def infer_global_shape(process_group, distribution, local: Sequence[int]) -> tuple[int, ...]:
    """Collectively reconstruct the global shape from every rank's shard
    shape (one buffer allreduce). The caller must check afterwards that each
    rank's shard matches the reconstructed shape."""
    buf = global_shape_contribution(distribution, local, process_group.rank)
    process_group.allreduce_buffer(buf, op=ReductionOp.SUM)
    return tuple(int(v) for v in buf)


def canonical_element_strides(shape: Sequence[int]) -> list[int]:
    """Compact column-major element strides, the layout null strides select."""
    strides = []
    acc = 1
    for extent in shape:
        strides.append(acc)
        acc *= extent
    return strides
