# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Experimental distributed tensor operations.

:func:`decompose` is the distributed counterpart of
:func:`cuquantum.tensornet.tensor.decompose`. Its operand and factors are the
local shards of tensors distributed with the distributions of
:mod:`nvmath.distributed.distribution`. The distributed contraction of such
tensors is :class:`cuquantum.tensornet.experimental.distributed.Network`.
"""

from __future__ import annotations

import logging
import warnings

from nvmath import memory
from nvmath.internal import utils as nvmath_utils
from nvmath.internal.tensor_wrapper import wrap_operand

from cuquantum.bindings import cutensornet as cutn

from ..._internal import decomposition_utils, einsum_parser
from ..._internal.deprecation import replace_internal
from ...tensor import DecompositionOptions, QRMethod, SVDInfo, SVDMethod
from ._internal import decompose_utils as _decompose_utils
from ._internal import layout as _layout
from ._internal import operand_utils as _operand_utils
from ._internal import runtime as _runtime
from ._internal import tensor_utils as _tensor_utils


__all__ = [
    "decompose",
    "DecompositionOptions",
    "QRMethod",
    "SVDInfo",
    "SVDMethod",
]


#: SVD algorithm required by the distributed backend.
_DISTRIBUTED_SVD_ALGORITHM = "gesvdp"


def _resolve_method(method):
    """Resolve ``method`` to a QRMethod or SVDMethod; a dict without an
    ``algorithm`` key that does not describe QR selects gesvdp SVD."""
    for method_class in (QRMethod, SVDMethod):
        candidate = method
        if method_class is SVDMethod and isinstance(method, dict) and "algorithm" not in method:
            candidate = {**method, "algorithm": _DISTRIBUTED_SVD_ALGORITHM}
        try:
            return nvmath_utils.check_or_create_options(method_class, candidate, method_class.__name__)
        except TypeError:
            continue
    raise ValueError(
        "method must be either a QRMethod/SVDMethod object or a dict that "
        "can be used to construct QRMethod/SVDMethod"
    )


def _validate_svd_algorithm(method):
    if method.algorithm != _DISTRIBUTED_SVD_ALGORITHM:
        raise ValueError(
            f"distributed decompose supports only algorithm='{_DISTRIBUTED_SVD_ALGORITHM}' "
            f"(got '{method.algorithm}'). Pass SVDMethod(algorithm='{_DISTRIBUTED_SVD_ALGORITHM}', "
            "...), or a dict without an 'algorithm' key to have it supplied automatically."
        )


def decompose(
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
    r"""
    Perform QR or SVD decomposition of a distributed tensor based on the expression
    described by ``subscripts``.

    The expression follows the same conventions as
    :func:`cuquantum.tensornet.tensor.decompose`: one input term and two output terms
    sharing exactly one mode. Every process passes its local shard of the operand, with the
    distribution that describes the global tensor, and receives its local shards of the factors,
    whose placement is given by ``out_left`` and ``out_right``. Distributions are those of
    :mod:`nvmath.distributed.distribution`; the global shape of the operand is reconstructed
    collectively from the local shards.

    The operand is passed as a tuple ``(array, distribution)``, in the position where
    :func:`cuquantum.tensornet.tensor.decompose` takes an array::

        left, right = decompose("ij->ik,kj", (a, a_dist), out_left=left_dist, out_right=right_dist, options=...)

    Args:
        subscripts: The mode labels (subscripts) defining the decomposition, with the
            same conventions as :func:`cuquantum.tensornet.tensor.decompose`.
        operand: A tuple ``(array, distribution)``: this process's local shard of the tensor to
            decompose, a CuPy array or PyTorch tensor on the device ``nvmath.distributed`` was
            initialized with, and the :class:`nvmath.distributed.distribution.Distribution` that
            describes the global tensor.
        out_left: The placement of the left factor (the first output term of ``subscripts``), required: an
            :class:`nvmath.distributed.distribution.Distribution`. It takes a distribution only: the
            factors are always allocated, because their layout is chosen by the library and the extent of
            the shared mode is known only after truncation, so there are no output buffers.
        out_right: The placement of the right factor (the second output term), like ``out_left``.

            The distributions of the operand and of the factors are each a ``BlockCyclic`` distribution,
            or another nvmath distribution that converts to one (for example ``Slab``, whose partitioned
            extent must divide evenly by the number of processes). Each resulting process grid must use
            ``ProcessGrid.Layout.COL_MAJOR`` when it partitions more than one mode, no custom
            ``process_array``, and ``first_process`` at the grid origin.
        method: A :class:`QRMethod` or :class:`SVDMethod` object (or a `dict` of the
            corresponding constructor parameters) selecting the decomposition.
            Defaults to QR. For SVD, only ``"gesvdp"`` is supported. A `dict`
            without an ``algorithm`` key selects it automatically, so
            ``method={'max_extent': 8}`` works. An :class:`SVDMethod` instance must set
            ``algorithm='gesvdp'`` because its default is ``"gesvd"``.
        options: A :class:`DecompositionOptions` object (or a `dict`).
            ``options.handle`` is required: a cuTensorNet handle configured with the
            same MPI communicator as ``nvmath.distributed`` through
            ``cutensornet.distributed_reset_configuration``. The SVD compute type is selected through
            :attr:`SVDMethod.compute_type` and checked against the operand data type.
        stream: The CUDA stream the operation is ordered on. If not provided, the
            package's current stream is used.
        return_info: If true, also return an :class:`SVDInfo` object describing the
            decomposition. Supported for SVD only.

    Returns:
        Each factor is returned as a tuple ``(array, distribution)``: this process's local shard, in the
        package of the operand, and the distribution that describes it. This is the format that
        :class:`~cuquantum.tensornet.experimental.distributed.Network` takes for its operands.

            - QR returns ``(left, right)``.
            - SVD returns ``(left, s, right)``; ``s`` is a local array that holds all singular values on
              every process, or is ``None`` if partitioned via
              :attr:`~SVDMethod.partition`. When ``return_info`` is ``True``, an
              :class:`SVDInfo` object is appended to the tuple.

        The distribution of a factor is ``out_left`` or ``out_right``, as given. After value-based SVD
        truncation, it is instead the equivalent ``BlockCyclic`` distribution with explicit block sizes: the
        shards keep the layout of the capacity extent of the shared mode, which this distribution describes
        for the realized extent.

    .. note::
        The local factors are compact column-major arrays. With value-based SVD
        truncation the shared mode carries the realized extent ``k``, available as
        ``s.shape[0]`` or ``info.reduced_extent``; the local factors are then zero-copy
        views of capacity-sized allocations (copy them to release the extra memory).
        Their global shapes follow from the operand's global extents and ``k``.

    .. note::
        The call is collective. Before any collective native call, every process
        agrees that all processes passed their local argument checks and called with
        consistent subscripts, data type, method, and distributions; a failure on any
        process raises on every process.

    .. note::
        Non-compact local operands are staged with one device-side copy; the caller's
        array is unchanged. With value-based SVD truncation (``abs_cutoff``,
        ``rel_cutoff``, or ``discarded_weight_cutoff``), the shared mode of each factor
        must be owned by a single process or be block-cyclic with an explicit or
        inferred block size.

    .. note::
        With ``return_info=True``, ``SVDInfo.gesvdp_err_sigma`` is not measured on the
        distributed path and is reported as ``0.0``.

    .. warning:: This API is experimental and subject to future changes.
    """
    ctx = _runtime.get_distributed_context()
    process_group = ctx.process_group
    rank = process_group.rank

    # Rank-local argument checks, agreed collectively together with a
    # fingerprint of the rank-invariant call metadata. Creating the options
    # is one of them: invalid options raise here on some processes only.
    local_error = fingerprint = None
    try:
        options = nvmath_utils.check_or_create_options(DecompositionOptions, options, "decomposition options")
        method = _resolve_method(method)
        if isinstance(method, SVDMethod):
            _validate_svd_algorithm(method)
        if return_info and not isinstance(method, SVDMethod):
            raise ValueError("return_info is only supported for SVDMethod")
        if options.handle is None:
            raise ValueError(
                "decompose requires options.handle; create a cutensornet handle and "
                "call cutensornet.distributed_reset_configuration with the communicator "
                "of nvmath.distributed"
            )
        operand, operand_distribution = _operand_utils.parse_operand(operand)
        _operand_utils.check_factor_distribution(out_left, "out_left")
        _operand_utils.check_factor_distribution(out_right, "out_right")
        distributions = (operand_distribution, out_left, out_right)

        inputs_raw, outputs_raw = decomposition_utils.parse_decomposition_subscripts(subscripts)
        if len(inputs_raw) != 1 or len(outputs_raw) != 2:
            raise ValueError("decompose requires one input term and two output terms")
        term_ndims = [len(einsum_parser.parse_single(term)) for term in (*inputs_raw, *outputs_raw)]
        distributions = tuple(
            _layout.as_block_cyclic(distribution, f"the {name} distribution", ndim)
            for distribution, name, ndim in zip(
                distributions, ("operand", "left factor", "right factor"), term_ndims
            )
        )
        for distribution, name, ndim in zip(
            distributions, ("operand", "left factor", "right factor"), term_ndims
        ):
            _layout.validate_distribution(distribution, f"the {name} distribution", ndim)

        operand_w = wrap_operand(operand)
        if operand_w.device != "cuda":
            raise TypeError(
                "decompose requires a device array (CuPy or PyTorch) as the local operand"
            )
        if operand_w.dtype not in decomposition_utils.DECOMPOSITION_DTYPE_NAMES:
            raise ValueError(f"dtype {operand_w.dtype} not supported")
        if isinstance(method, SVDMethod):
            decomposition_utils.check_svd_compute_type(method, operand_w.dtype)
        device_id = int(operand_w.device_id)
        if device_id != int(ctx.device_id):
            raise ValueError(
                f"the operand must live on device {ctx.device_id}, the device "
                f"nvmath.distributed was initialized with; got device {device_id}"
            )
        local_shape = _tensor_utils.array_shape(operand)
        if len(local_shape) != term_ndims[0]:
            raise ValueError(
                f"the operand has {len(local_shape)} modes, but the subscripts "
                f"describe {term_ndims[0]}"
            )
        handle_nranks = cutn.distributed_get_num_ranks(options.handle)
        handle_rank = cutn.distributed_get_proc_rank(options.handle)
        if handle_nranks != process_group.nranks or handle_rank != rank:
            raise ValueError(
                "the communicator configured on the handle does not match the "
                f"nvmath.distributed process group: the handle spans {handle_nranks} "
                f"rank(s) with this process at rank {handle_rank}, the process group "
                f"spans {process_group.nranks} with this process at rank {rank}"
            )
        fingerprint = _runtime.spec_fingerprint(
            subscripts,
            operand_w.dtype,
            repr(method),
            return_info,
            [_layout.distribution_signature(d) for d in distributions],
        )
    except Exception as exc:
        local_error = exc
    _runtime.agree(process_group, local_error, fingerprint=fingerprint, what="decompose()")

    operand_distribution, left_distribution, right_distribution = distributions
    global_shape = _layout.infer_global_shape(process_group, operand_distribution, local_shape)

    # Checks against the reconstructed global shape, staging, and output
    # allocation, agreed collectively before the native collective calls.
    local_error = None
    try:
        expected = _layout.local_shape(operand_distribution, global_shape, rank)
        if expected != local_shape:
            raise ValueError(
                f"the local operand shape {local_shape} on rank {rank} does not match "
                f"the expected shard shape {expected} for the reconstructed global "
                f"shape {global_shape} and the operand distribution"
            )
        inputs, outputs, size_dict, max_mid_extent = _decompose_utils.parse_distributed_decompose(
            subscripts, global_shape
        )
        if isinstance(method, SVDMethod) and method.max_extent is not None:
            mid_extent = min(max_mid_extent, method.max_extent)
        else:
            mid_extent = max_mid_extent
        left_shape, right_shape = _decompose_utils.output_global_shapes(outputs, size_dict, mid_extent)
        left_local_shape = _layout.local_shape(left_distribution, left_shape, rank)
        right_local_shape = _layout.local_shape(right_distribution, right_shape, rank)

        package = operand_w.name
        dtype = operand_w.dtype
        stream_holder = nvmath_utils.get_or_create_stream(device_id, stream, package)
        if not _tensor_utils.is_canonical_local(local_shape, operand_w.strides):
            operand_w = wrap_operand(_tensor_utils.as_canonical_local(operand, stream_holder=stream_holder))
        left = _tensor_utils.allocate_canonical(
            left_local_shape, dtype=dtype, like=operand_w.tensor, stream_holder=stream_holder
        )
        right = _tensor_utils.allocate_canonical(
            right_local_shape, dtype=dtype, like=operand_w.tensor, stream_holder=stream_holder
        )
        left_w = wrap_operand(left)
        right_w = wrap_operand(right)

        s = s_w = None
        if isinstance(method, SVDMethod) and method.partition is None:
            s = nvmath_utils.create_empty_tensor(
                type(operand_w),
                (mid_extent,),
                _decompose_utils.s_dtype_for(dtype),
                device_id,
                stream_holder,
                verify_strides=False,
            ).tensor
            s_w = wrap_operand(s)

        handle = options.handle
        logger = logging.getLogger() if options.logger is None else options.logger
        # Resolve per-call options without mutating the caller's object.
        options = replace_internal(options, device_id=device_id, logger=logger)
        if options.allocator is None:
            object.__setattr__(options, 'allocator', memory._MEMORY_MANAGER[package](device_id, logger))
    except Exception as exc:
        local_error = exc
    _runtime.agree(process_group, local_error, what="decompose()")

    input_desc = left_desc = right_desc = workspace_desc = None
    svd_config = svd_info = None
    workspaces = {}
    try:
        # The descriptors and the workspace are created per process, and can fail on some processes
        # only (for example an allocation); the native decomposition below is collective, so the
        # outcome is agreed before any process launches it.
        local_error = None
        try:
            input_desc = _tensor_utils.create_distributed_tensor_descriptor(
                handle, operand_distribution, global_shape, inputs[0], dtype
            )
            left_desc = _tensor_utils.create_distributed_tensor_descriptor(
                handle, left_distribution, left_shape, outputs[0], dtype
            )
            right_desc = _tensor_utils.create_distributed_tensor_descriptor(
                handle, right_distribution, right_shape, outputs[1], dtype
            )

            workspace_desc = cutn.create_workspace_descriptor(handle)
            if isinstance(method, QRMethod):
                cutn.workspace_compute_qr_sizes(handle, input_desc, left_desc, right_desc, workspace_desc)
            else:
                svd_config = cutn.create_tensor_svd_config(handle)
                decomposition_utils.parse_svd_config(handle, svd_config, method, logger)
                cutn.workspace_compute_svd_sizes(
                    handle, input_desc, left_desc, right_desc, svd_config, workspace_desc
                )
                # After the collective sizing call, which every process must reach, and before the agreement.
                svd_info = cutn.create_tensor_svd_info(handle)

            for mem_space in (cutn.Memspace.DEVICE, cutn.Memspace.HOST):
                workspaces[mem_space] = decomposition_utils.allocate_and_set_workspace(
                    options,
                    workspace_desc,
                    cutn.WorksizePref.MIN,
                    mem_space,
                    cutn.WorkspaceKind.SCRATCH,
                    stream_holder,
                    task_name="distributed tensor decomposition",
                )
        except Exception as exc:
            local_error = exc
        _runtime.agree(process_group, local_error, what="decompose()")

        blocking = options.blocking is True
        timing = bool(logger and logger.handlers)
        if isinstance(method, QRMethod):
            with nvmath_utils.cuda_call_ctx(stream_holder, blocking, timing):
                cutn.tensor_qr(
                    handle,
                    input_desc,
                    operand_w.data_ptr,
                    left_desc,
                    left_w.data_ptr,
                    right_desc,
                    right_w.data_ptr,
                    workspace_desc,
                    stream_holder.ptr,
                )
            return (left, out_left), (right, out_right)

        with nvmath_utils.cuda_call_ctx(stream_holder, blocking, timing):
            cutn.tensor_svd(
                handle,
                input_desc,
                operand_w.data_ptr,
                left_desc,
                left_w.data_ptr,
                0 if s_w is None else s_w.data_ptr,
                right_desc,
                right_w.data_ptr,
                svd_config,
                svd_info,
                workspace_desc,
                stream_holder.ptr,
            )
        info = SVDInfo(**decomposition_utils.get_svd_info_dict(handle, svd_info))
        if int(info.reduced_extent) != mid_extent:
            left, _ = _decompose_utils.realized_local_view(handle, left_desc, left)
            right, _ = _decompose_utils.realized_local_view(handle, right_desc, right)
            if s is not None:
                s = s[: int(info.reduced_extent)]
            # The shards keep the layout of the capacity extent: describe them with it.
            out_left = _layout.pinned_distribution(left_distribution, left_shape)
            out_right = _layout.pinned_distribution(right_distribution, right_shape)
        result = ((left, out_left), s, (right, out_right))
        return (*result, info) if return_info else result
    finally:
        if workspaces.get(cutn.Memspace.HOST) is not None:
            stream_holder.obj.sync()
        if svd_config is not None:
            cutn.destroy_tensor_svd_config(svd_config)
        if svd_info is not None:
            cutn.destroy_tensor_svd_info(svd_info)
        for desc in (input_desc, left_desc, right_desc):
            if desc is not None:
                cutn.destroy_tensor_descriptor(desc)
        if workspace_desc is not None:
            cutn.destroy_workspace_descriptor(workspace_desc)


_LEGACY_NAMES = {
    "DistributedTensor": "pass local arrays and BlockCyclic distributions directly",
    "DistributedDecompositionOptions": "use DecompositionOptions",
    "distributed_decompose": "use cuquantum.tensornet.experimental.distributed.tensor.decompose",
    "empty_local": "allocate with the array package using distribution.shape(rank, global_shape)",
}


def __getattr__(name):
    if name in _LEGACY_NAMES:
        warnings.warn(
            f"{__name__}.{name} is deprecated and will be removed in a future release; "
            f"{_LEGACY_NAMES[name]}",
            DeprecationWarning,
            stacklevel=2,
        )
        from . import _legacy

        return getattr(_legacy, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
