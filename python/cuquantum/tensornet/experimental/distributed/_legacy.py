# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Deprecated distributed APIs, kept as thin wrappers for one release.

The wrappers accept nvmath ``ProcessGrid``/``BlockCyclic`` distributions:
replication is explicit (``ProcessGrid(replication_factor=...)``) and
``block_sizes`` holds positive integers, or is ``None`` for one contiguous
block per grid coordinate.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Sequence
from dataclasses import dataclass, field

from nvmath.distributed.distribution import BlockCyclic
from nvmath.internal import utils as nvmath_utils
from nvmath.internal.tensor_wrapper import wrap_operand


from ...configuration import NetworkOptions

from ...tensor import DecompositionOptions, SVDMethod
from . import tensor as _tensor
from ._internal import contraction_utils as _contraction_utils
from ._internal import decompose_utils as _decompose_utils
from ._internal import layout as _layout
from ._internal import runtime as _runtime
from ._internal import options as _options
from ._internal import tensor_utils as _tensor_utils


def _validate_coordinate(coord, shape, name):
    try:
        coord = tuple(coord)
    except TypeError as exc:
        raise TypeError(f"{name} must be a sequence of integers") from exc
    if len(coord) != len(shape):
        raise ValueError(
            f"{name} dimensionality ({len(coord)}) does not match tensor dimensionality ({len(shape)})"
        )
    if any(type(index) is not int for index in coord):
        raise TypeError(f"{name} must be a sequence of integers, got {coord}")
    if any(index < 0 or index >= extent for index, extent in zip(coord, shape)):
        raise ValueError(f"{name} {coord} is outside shape {shape}")
    return coord


@dataclass(frozen=True)
class LocalTensorLayout:
    r"""Compact rank-local layout for a block-cyclic distribution.

    .. deprecated:: 26.12
        The local shape of a rank is ``distribution.shape(rank, global_shape)`` for a distribution of
        :mod:`nvmath.distributed.distribution`; the owned global indices follow from the block-cyclic rule.
        This class will be removed in a future release.
    """

    rank: int
    process_coords: tuple[int, ...]
    global_shape: tuple[int, ...]
    local_shape: tuple[int, ...]
    element_strides: tuple[int, ...]
    storage_size_elements: int
    _process_grid_shape: tuple[int, ...] = field(repr=False)
    _block_sizes: tuple[int, ...] = field(repr=False)

    @property
    def owned_global_segments(self) -> tuple[tuple[tuple[int, int], ...], ...]:
        """Per-mode owned global index segments as ``(start, extent)`` pairs."""
        segments_per_mode = []
        for global_extent, local_extent, nprocs, coord, block in zip(
            self.global_shape,
            self.local_shape,
            self._process_grid_shape,
            self.process_coords,
            self._block_sizes,
        ):
            if local_extent == 0 or global_extent == 0:
                segments_per_mode.append(())
            elif nprocs == 1:
                segments_per_mode.append(((0, global_extent),))
            else:
                num_blocks = (global_extent + block - 1) // block
                segments_per_mode.append(
                    tuple(
                        (b * block, min(block, global_extent - b * block))
                        for b in range(coord, num_blocks, nprocs)
                    )
                )
        return tuple(segments_per_mode)

    def physical_offset(self, local_coord: Sequence[int]) -> int:
        """Return the dense element offset of a local coordinate."""
        local_coord = _validate_coordinate(local_coord, self.local_shape, "local_coord")
        return sum(i * s for i, s in zip(local_coord, self.element_strides))

    def local_to_global(self, local_coord: Sequence[int]) -> tuple[int, ...]:
        """Map a local coordinate owned by this rank to a global coordinate."""
        local_coord = _validate_coordinate(local_coord, self.local_shape, "local_coord")
        result = []
        for index, nprocs, coord, block in zip(
            local_coord, self._process_grid_shape, self.process_coords, self._block_sizes
        ):
            if nprocs == 1:
                result.append(index)
            else:
                local_block, intra = divmod(index, block)
                result.append((local_block * nprocs + coord) * block + intra)
        return tuple(result)

    def global_to_local(self, global_coord: Sequence[int]) -> tuple[int, ...] | None:
        """Map a global coordinate to this rank's local coordinate, if owned."""
        global_coord = _validate_coordinate(global_coord, self.global_shape, "global_coord")
        result = []
        for index, nprocs, coord, block in zip(
            global_coord, self._process_grid_shape, self.process_coords, self._block_sizes
        ):
            if nprocs == 1:
                result.append(index)
                continue
            global_block, intra = divmod(index, block)
            if global_block % nprocs != coord:
                return None
            result.append((global_block // nprocs) * block + intra)
        return tuple(result)


def get_local_layout(distribution, global_shape, *, rank=None) -> LocalTensorLayout:
    r"""Return the compact local layout for one rank of a distribution.

    When ``rank`` is omitted, use the calling process's rank.

    .. deprecated:: 26.12
        Use ``distribution.shape(rank, global_shape)`` of the nvmath distribution for the local shape. This function
        will be removed in a future release.

    Args:
        distribution: The :class:`nvmath.distributed.distribution.BlockCyclic` distribution of the tensor.
        global_shape: Global extents of the tensor.
        rank: Process rank; defaults to the calling process.

    Returns:
        A :class:`LocalTensorLayout`.
    """
    global_shape = _tensor_utils.as_shape(global_shape, "global_shape")
    _layout.validate_distribution(distribution, "distribution", len(global_shape))
    if rank is None:
        rank = _runtime.get_process_group().rank
    _, coords = _layout.process_coords(distribution, rank)
    local_shape = _layout.local_shape(distribution, global_shape, rank)
    return LocalTensorLayout(
        rank=rank,
        process_coords=coords,
        global_shape=global_shape,
        local_shape=local_shape,
        element_strides=tuple(_layout.canonical_element_strides(local_shape)),
        storage_size_elements=math.prod(local_shape),
        _process_grid_shape=tuple(distribution.process_grid.shape),
        _block_sizes=_layout.resolved_block_sizes(distribution, global_shape),
    )


class DistributedTensor:
    r"""Non-owning local shard bundled with a block-cyclic distribution and
    the tensor's global shape.

    The global shape is part of the tensor's specification: a single rank's
    local shard plus the distribution underdetermine it (e.g. a 4-row slab
    shard on rank 0 of 2 is consistent with global extent 7 and 8), so it is
    required at construction -- either explicitly, or adopted from an
    already-bound distribution. The local shard is validated against it.

    .. deprecated:: 26.12
        Pass the local array and its distribution (a distribution of :mod:`nvmath.distributed.distribution`)
        directly to the functions that take them, for example
        :func:`cuquantum.tensornet.experimental.distributed.tensor.decompose`. This class will be removed in a
        future release.

    .. warning:: This API is experimental and subject to future changes.
    """

    def __init__(self, local, distribution, global_shape=None):
        if not isinstance(distribution, BlockCyclic):
            raise TypeError("distribution must be an nvmath.distributed.distribution.BlockCyclic")
        if global_shape is None and getattr(distribution, "_bound", False):
            global_shape = tuple(distribution._data_global_shape)
        if global_shape is None:
            raise ValueError(
                "global_shape is required: a local shard and an unbound "
                "distribution underdetermine the global tensor"
            )
        global_shape = _tensor_utils.as_shape(global_shape, "global_shape")
        _layout.validate_distribution(distribution, "distribution", len(global_shape))
        rank = _runtime.get_process_group().rank
        expected = _layout.local_shape(distribution, global_shape, rank)
        actual = _tensor_utils.array_shape(local)
        if actual != expected:
            raise ValueError(
                f"local shape {actual} on rank {rank} does not match expected "
                f"shape {expected} for global_shape {global_shape}"
            )
        self._local = local
        self._distribution = distribution
        self._global_shape = global_shape

    @property
    def local(self):
        """Local array shard for the current process."""
        return self._local

    @property
    def distribution(self):
        """The distribution associated with this tensor."""
        return self._distribution

    @property
    def global_shape(self) -> tuple[int, ...]:
        """Global logical shape."""
        return self._global_shape

    def layout(self, *, rank=None) -> LocalTensorLayout:
        """Return the compact local layout for this tensor's global shape."""
        return get_local_layout(self._distribution, self._global_shape, rank=rank)


def empty_local(distribution, global_shape, *, dtype, like, rank=None, stream=None):
    r"""Allocate this rank's local shard in a compact Fortran-order layout.

    .. deprecated:: 26.12
        Allocate with the array package using ``distribution.shape(rank, global_shape)`` and column-major
        order, for example ``cupy.empty(shape, dtype=dtype, order="F")``. This function will be removed in a future
        release.

    .. warning:: This API is experimental and subject to future changes.

    This is the layout the native library currently selects for null element
    strides and accepts without staging. Arrays allocated here can be passed
    directly to :func:`distributed_decompose`; see :func:`get_local_layout`
    to inspect the expected local shape and element strides without allocating.

    Args:
        distribution: The :class:`nvmath.distributed.distribution.BlockCyclic` distribution of the tensor.
        global_shape: Global extents of the tensor.
        dtype: Element data type for the allocation.
        like: An array of the desired package/device (e.g. a CuPy array on
            the target device).
        rank: Process rank; defaults to the calling process.
        stream: Stream the allocation is ordered on (device arrays only);
            defaults to the package's current stream.
    """
    global_shape = _tensor_utils.as_shape(global_shape, "global_shape")
    _layout.validate_distribution(distribution, "distribution", len(global_shape))
    if rank is None:
        rank = _runtime.get_process_group().rank
    wrapped_like = wrap_operand(like)
    stream_holder = None
    if wrapped_like.device == "cuda":
        ctx = _runtime.get_distributed_context()
        if int(wrapped_like.device_id) != int(ctx.device_id):
            raise ValueError(
                f"like must live on device {ctx.device_id}, the device "
                f"nvmath.distributed was initialized with; got device {wrapped_like.device_id}"
            )
        stream_holder = nvmath_utils.get_or_create_stream(
            int(wrapped_like.device_id), stream, wrapped_like.name
        )
    shape = _layout.local_shape(distribution, global_shape, rank)
    return _tensor_utils.allocate_canonical(shape, dtype=dtype, like=like, stream_holder=stream_holder)


@dataclass
class DistributedDecompositionOptions(DecompositionOptions):
    r""":class:`~cuquantum.tensornet.tensor.DecompositionOptions`, plus
    options specific to :func:`distributed_decompose`.

    ``compute_type`` must be ``None``; decomposition precision follows the
    operand data type.

    .. deprecated:: 26.12
        Use :class:`cuquantum.tensornet.tensor.DecompositionOptions`. This class will be removed in a future
        release.

    Attributes:
        collective_error_agreement: Ignored. The Python-side pre-checks of
            :func:`distributed_decompose` are always agreed across ranks, so a
            rank-divergent failure raises consistently on every rank.
    """

    collective_error_agreement: bool = False


def _decomposition_options(options):
    if isinstance(options, DistributedDecompositionOptions):
        values = {f.name: getattr(options, f.name) for f in dataclasses.fields(DecompositionOptions)}
        return DecompositionOptions(**values)
    if isinstance(options, dict):
        return {k: v for k, v in options.items() if k != "collective_error_agreement"}
    return options


def distributed_decompose(
    subscripts,
    operand,
    *,
    out_left,
    out_right,
    method=None,
    options=None,
    stream=None,
    return_info=False,
):
    r"""Perform QR or SVD decomposition of a distributed tensor based on the expression
    described by ``subscripts``.

    The expression follows the same conventions as
    :func:`cuquantum.tensornet.tensor.decompose`: one input term and two output terms
    sharing exactly one mode. The operand and both factors are distributed: every
    process passes the local shard of the operand and receives the local shards of the
    factors, with each tensor's placement described by a
    :class:`nvmath.distributed.distribution.BlockCyclic` distribution.

    .. deprecated:: 26.12
        Use :func:`cuquantum.tensornet.experimental.distributed.tensor.decompose`, which takes the local
        array and its distribution directly and returns local arrays. This function will be removed in a future
        release.

    Args:
        subscripts: The mode labels (subscripts) defining the decomposition, with the
            same conventions as :func:`cuquantum.tensornet.tensor.decompose`.
        operand: The tensor to decompose, as a :class:`DistributedTensor` with a
            device-resident local shard.
        out_left: The placement of the left factor, as a
            :class:`nvmath.distributed.distribution.BlockCyclic` distribution.
            The output is always freshly allocated: its local shard is
            a compact Fortran-order arrangement of the requested distribution,
            allocated through the operand's array package. Pre-allocated output
            buffers are not accepted.
        out_right: Like ``out_left``, for the right factor. The singular values (SVD
            only) are likewise always freshly allocated.
        method: A :class:`~cuquantum.tensornet.tensor.QRMethod` or
            :class:`~cuquantum.tensornet.tensor.SVDMethod` object (or a `dict` of the
            corresponding constructor parameters) selecting the decomposition.
            Defaults to QR. For SVD, only ``"gesvdp"`` is supported. A `dict`
            without an ``algorithm`` key selects it automatically, so
            ``method={'max_extent': 8}`` works. A
            :class:`~cuquantum.tensornet.tensor.SVDMethod` instance must set
            ``algorithm='gesvdp'`` because its default is ``"gesvd"``. Any other
            algorithm raises `ValueError`.
        options: A :class:`DistributedDecompositionOptions` object (or a
            `dict`); ``options.handle`` is required (see the notes below).
        stream: The CUDA stream the operation is ordered on. If not provided, the
            package's current stream is used.
        return_info: If true, also return a :class:`~cuquantum.tensornet.tensor.SVDInfo` object
            describing the decomposition. Supported for SVD only.

    Returns:
        Depending on the decomposition method specified in ``method``:

            - QR returns ``(left, right)`` as :class:`DistributedTensor` objects.
            - SVD returns ``(left, s, right)``, where the factors are
              :class:`DistributedTensor` objects and ``s`` is ``None`` if partitioned
              via :attr:`~cuquantum.tensornet.tensor.SVDMethod.partition`. When ``return_info`` is
              ``True``, a :class:`~cuquantum.tensornet.tensor.SVDInfo` object is appended to the tuple.

    .. note::
        When value-based truncation reduces the shared extent, the factors and ``s``
        carry the realized (reduced) extent; their local arrays are zero-copy views of
        the capacity-sized allocations (copy them to release the extra memory).

    .. note::
        With ``return_info=True``, :class:`~cuquantum.tensornet.tensor.SVDInfo`
        reports ``algorithm='gesvdp'`` and ``gesvdp_err_sigma=0.0``. On the
        distributed path, ``gesvdp_err_sigma`` is not measured and must not be
        used as a convergence signal; unlike the single-process path, ``0.0``
        does not imply the input was well conditioned.

    .. note::
        Prerequisites: initialize ``nvmath.distributed`` with an MPI process group,
        create a cutensornet handle, and configure it with the same MPI communicator
        via ``cutensornet.distributed_reset_configuration``. The world size and rank
        of the handle's communicator are validated against the process group.

    .. note::
        Local input shards are currently staged when they are not compact
        Fortran-order (allocate with :func:`empty_local`, inspect with
        :func:`get_local_layout`). Staging performs one device-side copy and leaves
        the caller's array unchanged. Outputs use compact Fortran-order layouts.

    .. note::
        With value-based SVD truncation (``abs_cutoff``, ``rel_cutoff``, or
        ``discarded_weight_cutoff``), the shared mode of each output must be
        owned by a single rank or explicitly block-cyclic (``blockSizes > 0``).
        A near-even slab over more than one rank is rejected.

    .. note::
        The Python-side validation is agreed across the processes, so an argument
        rejected on only some ranks raises on every rank; ``options.collective_error_agreement``
        is ignored.

    .. warning:: This API is experimental and subject to future changes.
    """
    # These checks run before decompose(), whose own checks are agreed across the
    # ranks; agree on them as well, so that a rank failing here does not leave the
    # others waiting in that collective.
    local_error = None
    try:
        if not isinstance(operand, DistributedTensor):
            raise TypeError("operand must be a DistributedTensor")
        for name, value in (("out_left", out_left), ("out_right", out_right)):
            if not isinstance(value, BlockCyclic):
                raise TypeError(f"{name} must be a BlockCyclic distribution (got {type(value).__name__})")
    except Exception as exc:
        local_error = exc
    _runtime.agree(_runtime.get_process_group(), local_error, what="distributed_decompose()")

    try:
        is_svd = isinstance(_tensor._resolve_method(method), SVDMethod)
    except Exception:
        # decompose() reports the invalid method collectively.
        is_svd = False

    result = _tensor.decompose(
        subscripts,
        (operand.local, operand.distribution),
        out_left=out_left,
        out_right=out_right,
        method=method,
        options=_decomposition_options(options),
        stream=stream,
        return_info=return_info or is_svd,
    )

    _, outputs, size_dict, max_mid = _decompose_utils.parse_distributed_decompose(
        subscripts, operand.global_shape
    )
    resolved = _tensor._resolve_method(method)
    capacity = max_mid
    if isinstance(resolved, SVDMethod) and resolved.max_extent is not None:
        capacity = min(max_mid, resolved.max_extent)
    capacity_shapes = _decompose_utils.output_global_shapes(outputs, size_dict, capacity)
    if is_svd:
        (left, _), s, (right, _), info = result
        realized = int(info.reduced_extent)
    else:
        (left, _), (right, _) = result
        realized = capacity
    realized_shapes = _decompose_utils.output_global_shapes(outputs, size_dict, realized)

    def wrap(local, distribution, capacity_shape, realized_shape):
        # Pin the block sizes chosen at capacity: truncation keeps them.
        pinned = BlockCyclic(
            distribution.process_grid,
            _layout.resolved_block_sizes(distribution, capacity_shape),
        )
        return DistributedTensor(local, pinned, realized_shape)

    left = wrap(left, out_left, capacity_shapes[0], realized_shapes[0])
    right = wrap(right, out_right, capacity_shapes[1], realized_shapes[1])
    if not is_svd:
        return left, right
    return (left, s, right, info) if return_info else (left, s, right)


@dataclass
class DistributedContractionOptions(NetworkOptions):
    r""":class:`~cuquantum.tensornet.NetworkOptions`, plus
    options specific to :class:`DistributedBinaryContraction`.

    .. deprecated:: 26.12
        Use :class:`cuquantum.tensornet.NetworkOptions` with
        :class:`cuquantum.tensornet.experimental.distributed.Network`. This class will be removed in a future
        release.

    The ``compute_type`` is a :class:`cuquantum.ComputeType` that has a cuTENSOR counterpart of the same name
    (``None`` or ``COMPUTE_DEFAULT`` infers it from the operand data type), and ``allocator`` is used for the
    workspace. The ``handle`` and ``device_id`` options are ignored: the device is the one of ``nvmath.distributed``,
    and nvmath-python creates and caches the cuTENSORMp handle.

    Attributes:
        collective_error_agreement: Ignored. Rank-local pre-check failures are always agreed across ranks.
    """

    collective_error_agreement: bool = False


def _contraction_options(options):
    options = nvmath_utils.check_or_create_options(
        DistributedContractionOptions, options, "distributed contraction options"
    )
    return _options.contraction_options(
        compute_type=options.compute_type,
        logger=options.logger,
        blocking=options.blocking,
        allocator=options.allocator,
        memory_limit=options.memory_limit,
    )


class DistributedBinaryContraction:
    r"""Stateful distributed binary contraction :math:`D = \alpha A B + \beta C`.

    Construct the problem, call :meth:`plan`, then call :meth:`execute` one or
    more times. Release resources with :meth:`free` or a context manager.

    Inputs are :class:`DistributedTensor` objects. ``out`` is a
    :class:`nvmath.distributed.distribution.BlockCyclic` distribution describing the output placement; output
    storage is allocated freshly by each :meth:`execute` call.

    Currently, this stateful form does not stage incompatible layouts: allocate shards with
    :func:`empty_local` or use ``asfortranarray``. The single-use :func:`distributed_binary_contraction`
    stages incompatible inputs automatically.

    Operand layouts are fixed at construction. Replacements supplied through
    :meth:`reset_operands` must have matching global and local shapes, dtype,
    element strides, and distribution.

    .. deprecated:: 26.12
        Use :class:`cuquantum.tensornet.experimental.distributed.Network`, which takes ``(array, distribution)``
        operands and requires the output to be described. This class will be removed in a future release.

    .. warning:: This API is experimental and subject to future changes.

    .. note::
        :meth:`plan` performs Python-side validation before entering collective operations; it is
        agreed across the ranks, so an argument rejected on only some ranks raises on every rank
        (``options.collective_error_agreement`` is ignored).

    Args:
        expr: Explicit binary einsum expression with two inputs and one output.
        a: First distributed input tensor.
        b: Second distributed input tensor.
        c: Optional distributed addend with the output's global shape.
        out: Distribution describing the output placement.
        qualifiers: Reserved; currently unsupported.
        stream: Accepted for interface consistency; construction performs no
            device work. Pass a stream to :meth:`plan` and :meth:`execute`.
        options: A :class:`DistributedContractionOptions` object or ``dict``.
        execution: Reserved; currently unsupported.
    """

    def __init__(self, expr, a, b, *, c=None, out, qualifiers=None, stream=None, options=None, execution=None):
        from nvmath.distributed.tensor import BinaryContraction

        def check():
            if qualifiers is not None or execution is not None:
                raise NotImplementedError("qualifiers and execution are not supported by DistributedBinaryContraction")
            for name, value in (("a", a), ("b", b)) + ((("c", c),) if c is not None else ()):
                if not isinstance(value, DistributedTensor):
                    raise TypeError(f"{name} must be a DistributedTensor")
            if not isinstance(out, BlockCyclic):
                raise TypeError(f"out must be a BlockCyclic distribution (got {type(out).__name__})")
            if c is not None and c.distribution != out:
                raise ValueError("the addend c must use the out distribution")
            input_modes, output_modes = _contraction_utils.parse_binary_expr(expr)
            return (
                _contraction_utils.output_global_shape(input_modes, output_modes, a.global_shape, b.global_shape),
                _contraction_options(options),
            )

        # nvmath-python starts with a collective call: whatever can fail on some processes only is
        # checked before it, and agreed on, so that no process waits there for a peer that raised.
        self._out_global_shape, nvmath_options = _runtime.agree_on("DistributedBinaryContraction()", check)
        self._out = out
        self._operand_layouts = {
            name: None if tensor is None else (tensor.distribution, tuple(tensor.global_shape))
            for name, tensor in (("a", a), ("b", b), ("c", c))
        }
        self._impl = BinaryContraction(
            expr,
            a.local,
            b.local,
            c=None if c is None else c.local,
            distributions=[a.distribution, b.distribution, out],
            stream=stream,
            options=nvmath_options,
        )

    def plan(self, *, stream=None):
        r"""Plan the contraction and allocate workspace storage.

        The rank-local pre-checks are agreed across the distributed process group
        before collective planning begins.

        Args:
            stream: CUDA stream used for workspace setup.
        """
        self._impl.plan(stream=stream)

    def execute(self, *, alpha=1.0, beta=None, release_workspace=False, stream=None):
        r"""Execute the planned contraction.

        Args:
            alpha: Scale factor for the ``A @ B`` product.
            beta: Scale factor for the addend ``c``. Must be set when ``c``
                was specified at construction, and must be left unset (the
                default) otherwise.
            release_workspace: If ``True``, release the workspace memory
                back to the allocator after this call; otherwise it is kept
                for a subsequent :meth:`execute` call.
            stream: CUDA stream used for output allocation and execution.

        Returns:
            The freshly allocated output :class:`DistributedTensor`.
        """
        local = self._impl.execute(alpha=alpha, beta=beta, release_workspace=release_workspace, stream=stream)
        return DistributedTensor(local, self._out, self._out_global_shape)

    def reset_operands(self, *, a=None, b=None, c=None):
        r"""Attach replacement operands without changing the problem layout.

        Each replacement must match its construction-time global and local
        shapes, dtype, element strides, and distribution. ``c`` may be
        replaced only when the problem was constructed with an addend.

        The output placement remains fixed. The replacements are checked before any of them is
        attached, and the outcome is agreed across the processes: if one process passes an unsuitable
        replacement, every process raises and none replaces anything.

        Args:
            a: Replacement first input tensor.
            b: Replacement second input tensor.
            c: Replacement addend tensor.
        """

        def check():
            for name, tensor in (("a", a), ("b", b), ("c", c)):
                if tensor is None:
                    continue
                if not isinstance(tensor, DistributedTensor):
                    raise TypeError(f"{name} must be a DistributedTensor")
                expected = self._operand_layouts[name]
                if expected is None:
                    raise ValueError(f"operand {name} was not specified at construction and cannot be replaced")
                distribution, global_shape = expected
                if tensor.distribution != distribution:
                    raise ValueError(
                        f"the replacement for {name} must have the distribution of the operand it replaces"
                    )
                if tuple(tensor.global_shape) != global_shape:
                    raise ValueError(
                        f"the replacement for {name} must have the global shape {global_shape} of the operand "
                        f"it replaces, got {tuple(tensor.global_shape)}"
                    )

        _runtime.agree_on("DistributedBinaryContraction.reset_operands()", check)
        self._impl.reset_operands(
            a=None if a is None else a.local,
            b=None if b is None else b.local,
            c=None if c is None else c.local,
        )

    def release_operands(self):
        r"""Release operand and output references while retaining any prepared plan.
        """
        self._impl.release_operands()

    def free(self):
        r"""Release all resources associated with this operation.
        """
        self._impl.free()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.free()


def distributed_binary_contraction(expr, a, b, *, c=None, alpha=1.0, beta=None, out, options=None, stream=None):
    r"""Evaluate a distributed binary contraction :math:`D = \alpha A B + \beta C`.

    This convenience function plans and executes one contraction. To amortize
    planning across repeated executions of the same problem, keep a planned
    :class:`DistributedBinaryContraction` alive and swap operands with
    :meth:`~DistributedBinaryContraction.reset_operands`.

    Currently, non-compact input shards are staged to compact Fortran-order
    copies. Staging performs one rank-local device copy per incompatible
    operand and does not modify caller storage. This matches
    :func:`distributed_decompose`'s input staging.

    .. deprecated:: 26.12
        Use :func:`cuquantum.tensornet.experimental.distributed.contract`. This function will be removed in a
        future release.

    Args:
        expr: The einsum expression (explicit form, exactly two inputs), as
            for :class:`DistributedBinaryContraction`.
        a: The first operand, a :class:`DistributedTensor` with a known
            ``global_shape`` and a device-resident local shard.
        b: The second operand, like ``a``.
        c: Optionally, the addend tensor, like ``a`` with the output's
            global shape.
        alpha: Scale factor for the ``A @ B`` product.
        beta: Scale factor for the addend ``c``. Must be set when ``c`` is
            provided, and must be left unset (the default) otherwise.
        out: The placement of the output, as a
            :class:`nvmath.distributed.distribution.BlockCyclic`
            distribution. The output is always freshly allocated in the
            compact Fortran-order layout through the operands' array package;
            pre-allocated output buffers are not accepted.
        options: A :class:`DistributedContractionOptions` object (or a
            `dict`).
        stream: The CUDA stream the operation is ordered on. If not
            provided, the package's current stream is used.

    Returns:
        The freshly allocated output :class:`DistributedTensor`.

    .. warning:: This API is experimental and subject to future changes.
    """

    def staged(tensor):
        if tensor is None:
            return None
        if not isinstance(tensor, DistributedTensor):
            raise TypeError("operands must be DistributedTensor objects")
        wrapped = wrap_operand(tensor.local)
        if wrapped.device != "cuda" or _tensor_utils.is_canonical_local(
            _tensor_utils.array_shape(tensor.local), wrapped.strides
        ):
            return tensor
        stream_holder = nvmath_utils.get_or_create_stream(int(wrapped.device_id), stream, wrapped.name)
        local = _tensor_utils.as_canonical_local(tensor.local, stream_holder=stream_holder)
        return DistributedTensor(local, tensor.distribution, tensor.global_shape)

    with DistributedBinaryContraction(
        expr, staged(a), staged(b), c=staged(c), out=out, options=options, stream=stream
    ) as contraction:
        contraction.plan(stream=stream)
        return contraction.execute(alpha=alpha, beta=beta, stream=stream)
