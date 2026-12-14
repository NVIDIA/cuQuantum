# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""
Operator action primitive.
"""

import logging

import jax
import jax.numpy as jnp
from jax.interpreters import mlir

from cuquantum.bindings import cudensitymat as cudm

from ..utils import fuse_batched_inputs, unfuse_batched_outputs
from .base import BasePrimitive, register_primitive
from .context import CudensitymatContext
from .operator import Operator


logger = logging.getLogger("cudensitymat-jax.operator_action")


class OperatorActionPrimitive(BasePrimitive):
    """
    JAX primitive for operator action.
    """

    name = "operator_action"
    inner_multiple_results = True
    outer_multiple_results = True
    inner_primitive = None
    outer_primitive = None

    logger = logging.getLogger("cudensitymat-jax.OperatorActionPrimitive")

    @staticmethod
    def abstract(*in_buf_avals: list[jax.core.ShapedArray],
                 device: jax.Device,
                 batch_size: int,
                 num_state_components: int,
                 other_in_types: tuple[int, ...],
                 other_in_ptrs: tuple[int, ...],
                 other_in_has_batch: tuple[bool, ...],
                 op_ndim: int,
                 op_ptr: int,
                 state_shape: tuple[int, ...],
                 purity: cudm.StatePurity,
                 ) -> tuple[jax.core.ShapedArray, ...]:
        """
        Abstract evaluation of the inner primitive of operator action.
        """
        OperatorActionPrimitive.logger.info("Calling abstract evaluation of the inner primitive")

        dtype = in_buf_avals[0].dtype
        op_ctx = CudensitymatContext.get_operator_context(op_ptr, batch_size)
        state_ctx = CudensitymatContext.get_state_context(purity, state_shape, batch_size, dtype)

        # Create abstract arrays for the output state buffers.
        state_out_buf_avals = [
            jax.core.ShapedArray(in_buf_avals[i].shape, in_buf_avals[i].dtype)
            for i in range(num_state_components)
        ]

        # Obtain workspace limit and stream from the device.
        workspace_limit = device.memory_stats()['bytes_limit'] - device.memory_stats()['bytes_in_use']
        stream = device.get_stream_for_external_ready_events()

        # Prepare operator action.
        cudm.operator_prepare_action(
            CudensitymatContext._handle,
            op_ctx._operator,
            state_ctx._state_in,
            state_ctx._state_out,
            op_ctx._compute_type,
            workspace_limit,
            CudensitymatContext._workspace_desc,
            stream)

        # Query the required buffer size for the workspace.
        required_buffer_size = cudm.workspace_get_memory_size(
            CudensitymatContext._handle,
            CudensitymatContext._workspace_desc,
            cudm.Memspace.DEVICE,
            cudm.WorkspaceKind.WORKSPACE_SCRATCH)

        # Create abstract workspace array.
        # NOTE: Memory buffers from cudaMalloc is automatically 256-aligned, which is not 
        # the case for JAX. 255 is added to the buffer size to ensure workspace is 256-aligned.
        workspace_aval = jax.core.ShapedArray((required_buffer_size + 255,), jnp.uint8)
        return workspace_aval, *state_out_buf_avals

    @staticmethod
    def outer_abstract(*args, **kwargs):
        """
        Abstract evaluation of the outer primitive of operator action.
        """
        OperatorActionPrimitive.logger.info("Calling abstract evaluation of the outer primitive")
        _, *out = OperatorActionPrimitive.abstract(*args, **kwargs)
        return out

    @staticmethod
    def lowering(ctx: mlir.LoweringRuleContext,
                 *in_bufs: tuple[mlir.ir.OpResult, ...],
                 device: jax.Device,
                 batch_size: int,
                 num_state_components: int,
                 other_in_types: tuple[int, ...],
                 other_in_ptrs: tuple[int, ...],
                 other_in_has_batch: tuple[bool, ...],
                 op_ndim: int,
                 op_ptr: int,
                 state_shape: tuple[int, ...],
                 purity: cudm.StatePurity,
                 ) -> tuple[mlir.ir.OpResult, ...]:
        """
        Lowering rule of the operator action primitive.
        """
        OperatorActionPrimitive.logger.info("Calling lowering rule")

        dtype = ctx.avals_in[0].dtype
        state_ctx = CudensitymatContext.get_state_context(purity, state_shape, batch_size, dtype)

        # Layout is minor-to-major axis order. For 0-d tensors use () (StableHLO requires empty layout).
        # Buffers with a batch dim at position 0: batch is most major → (1, 2, ..., ndim-1, 0).
        # Buffers without a batch dim (non-batched op data, 1D coeffs): Fortran → (0, 1, ..., ndim-1).
        # State buffers always have a batch dim (added by maybe_expand_dim for non-batched states).
        # other_in_has_batch[m] records whether other_in_bufs[m] has a leading batch dim, computed
        # from the stored batch sizes (_op_term/_op_prod_batch_sizes, base_op._batch_size, which
        # already fold in vmap and concrete batching) in operator_action_prim before the bind call.
        def _layout_for_ndim(ndim, has_batch_dim):
            if ndim == 0:
                return ()
            if has_batch_dim:
                return tuple(range(1, ndim)) + (0,)  # dim 0 (batch) most major
            return tuple(range(ndim))  # Fortran order, no batch dim

        operand_layouts = [None] * len(ctx.avals_in)
        for i in range(len(ctx.avals_in)):
            ndim = ctx.avals_in[i].ndim
            if i < num_state_components:
                has_batch = True  # states always have a leading batch dim
            else:
                has_batch = other_in_has_batch[i - num_state_components]
            operand_layouts[i] = _layout_for_ndim(ndim, has_batch)

        result_layouts = [None] * len(ctx.avals_out)
        for i in range(len(ctx.avals_out)):
            result_layouts[i] = _layout_for_ndim(ctx.avals_out[i].ndim, True)  # all outputs are states

        # Lower to the XLA FFI handler.
        outputs = jax.ffi.ffi_lowering(
            OperatorActionPrimitive.name,
            operand_layouts=operand_layouts,
            result_layouts=result_layouts
        )(
            ctx,
            *in_bufs,
            other_in_types=mlir.dense_int_elements(other_in_types),
            other_in_ptrs=mlir.dense_int_elements(other_in_ptrs),
            batch_size=batch_size,
            num_state_components=num_state_components,
            handle=CudensitymatContext._handle,
            operator=op_ptr,
            state_in=state_ctx._state_in,
            state_out=state_ctx._state_out
        )
        return outputs

    @staticmethod
    def impl(*args, **kwargs):
        """
        Primal evaluation of the operator action primitive.
        """
        OperatorActionPrimitive.logger.info("Calling primal evaluation")

        # The following block checks that the batch size of the state matches the batch size of the
        # other input buffers, after batcher resolves all the true buffer sizes.
        if (
            (kwargs['purity'].value == 1 and args[0].ndim - 2 * kwargs['op_ndim'] == 1)
            or (kwargs['purity'].value == 0 and args[0].ndim - kwargs['op_ndim'] == 1)
        ):  # we cannot use args[0].ndim % kwargs['op_ndim'] == 1 since ndim might be 1
            state_batch_size = args[0].shape[0]
        else:
            state_batch_size = 1

        for buf, typ in zip(args[kwargs['num_state_components']:], kwargs['other_in_types']):
            if typ in (0, 1) and buf.ndim % 2 == 0:  # nonbatched base operator
                other_in_batch_size = 1
            else:
                other_in_batch_size = buf.shape[0]

            if other_in_batch_size != state_batch_size:
                raise ValueError(
                    "The batch size of an input operator buffer does not match the state batch size."
                )

        assert OperatorActionPrimitive.inner_primitive is not None
        _, *out = OperatorActionPrimitive.inner_primitive.bind(*args, **kwargs)
        return out

    @staticmethod
    def batcher(batched_args, batch_axes, **kwargs):
        """
        Batching rule of the operator action primitive.
        """
        OperatorActionPrimitive.logger.info("Calling batcher")

        num_state_components = kwargs['num_state_components']

        # state_shape always carries exactly one leading batch dim (set in operator_action),
        # so the remaining dims are physical.
        physical_state_ndim = len(kwargs['state_shape']) - 1

        # Fuse the current batch axis with any already-accumulated inner batch dims.
        fused_inputs, batch_sizes_new, batch_sizes_accumulated, accumulated_axes_present = fuse_batched_inputs(
            batched_args,
            batch_axes,
            physical_state_ndim,
        )

        # Invoke outer primitive.
        outputs = OperatorActionPrimitive.outer_primitive.bind(*fused_inputs, **kwargs)

        # Unfuse the new batch axis back out of the flat backend batch.
        outputs[:num_state_components] = unfuse_batched_outputs(
            outputs[:num_state_components],
            batch_sizes_new[:num_state_components],
            batch_sizes_accumulated[:num_state_components],
            accumulated_axes_present[:num_state_components],
        )
        # unfuse_batched_outputs always leaves the batch axis at dim 0, regardless of which
        # axis the input was batched on, so the reported out-axes must be 0, not batch_axes.
        return outputs, (0,) * num_state_components

register_primitive(OperatorActionPrimitive)


def operator_action_prim(op: Operator,
                         state_in_bufs: tuple[jax.Array, ...],
                         device: jax.Device,
                         batch_size: int,
                         num_state_components: int,
                         purity: cudm.StatePurity,
                         other_in_types: tuple[int, ...],
                         other_in_ptrs: tuple[int, ...],
                         op_term_coeffs_indices: tuple[int, ...],
                         op_prod_coeffs_indices: tuple[tuple[int, int], ...],
                         base_op_indices: tuple[tuple[int, int, int], ...],
                         state_shape: tuple[int, ...],
                         ) -> tuple[jax.Array, ...]:
    """
    Function wrapper around OperatorActionPrimitive.
    """
    logger.info("Calling operator_action_prim")

    other_in_bufs = []
    other_in_has_batch = []

    # Extract buffers using the same index structure as operator_action.
    for i in op_term_coeffs_indices:
        buf = op.coeffs[i]
        other_in_bufs.append(buf)
        other_in_has_batch.append(op._op_term_batch_sizes[i] > 1)

    for i, j in op_prod_coeffs_indices:
        buf = op[i].coeffs[j]
        other_in_bufs.append(buf)
        other_in_has_batch.append(op[i]._op_prod_batch_sizes[j] > 1)

    for i, j, k in base_op_indices:
        base_op = op[i][j][k]
        buf = base_op.data
        other_in_bufs.append(buf)
        # Has a leading batch dim if currently vmap-traced (batch fused in by batcher)
        # or if the operator itself carries an explicit batch dimension.
        other_in_has_batch.append(base_op._batch_size > 1)

    out = OperatorActionPrimitive.outer_primitive.bind(
        *state_in_bufs,
        *other_in_bufs,
        device=device,
        batch_size=batch_size,
        num_state_components=num_state_components,
        other_in_types=tuple(other_in_types),
        other_in_ptrs=tuple(other_in_ptrs),
        other_in_has_batch=tuple(other_in_has_batch),
        op_ndim=len(op.dims),
        op_ptr=op._ptr,
        state_shape=state_shape,
        purity=purity,
    )

    state_out_bufs = out[:num_state_components]
    return state_out_bufs


class OperatorActionBackwardDiffPrimitive(BasePrimitive):
    """
    JAX primitive for operator action backward differentiation.
    """

    name = "operator_action_backward_diff"
    inner_multiple_results = True
    outer_multiple_results = True
    inner_primitive = None
    outer_primitive = None

    logger = logging.getLogger("cudensitymat-jax.OperatorActionBackwardDiffPrimitive")

    @staticmethod
    def abstract(*in_buf_avals: list[jax.core.ShapedArray],
                 device: jax.Device,
                 batch_size: int,
                 num_state_components: int,
                 other_in_types: tuple[int, ...],
                 other_in_ptrs: tuple[int, ...],
                 other_in_has_batch: tuple[bool, ...],
                 other_out_shape_dtypes: tuple[jax.ShapeDtypeStruct, ...],
                 other_out_ptrs: tuple[int, ...],
                 other_out_to_in_indices: tuple[int, ...],
                 op_ndim: int,
                 op_ptr: int,
                 state_shape: tuple[int, ...],
                 purity: cudm.StatePurity,
                 ) -> tuple[jax.core.ShapedArray, ...]:
        """
        Abstract evaluation of the inner primitive of operator action backward differentiation.
        """
        OperatorActionBackwardDiffPrimitive.logger.info("Calling abstract evaluation of the inner primitive")

        dtype = in_buf_avals[0].dtype
        op_ctx = CudensitymatContext.get_operator_context(op_ptr, batch_size)
        state_ctx = CudensitymatContext.get_state_context(purity, state_shape, batch_size, dtype)

        # Extract state input adjoint buffer shapes from state input buffers.
        state_in_adj_buf_avals = [
            jax.core.ShapedArray(in_buf_avals[i].shape, in_buf_avals[i].dtype)
            for i in range(num_state_components)
        ]

        # NOTE: other_out_shape_dtypes leads with the fully fused batch_size from the forward pass. Under a jit or
        # eval_shape inside vmap, this primitive is bound before the batching rule, with part or all of the batch
        # hidden; the gradients then take the shape visible at that level, as the state adjoint does above.
        physical_state_ndim = (2 if purity.value == 1 else 1) * op_ndim
        state_in_aval = in_buf_avals[0]
        visible_batch_size = state_in_aval.shape[0] if state_in_aval.ndim > physical_state_ndim else None

        def _grad_shape(shape):
            if visible_batch_size == batch_size:               # full batch visible: the declared shape
                return shape
            elif visible_batch_size is None:                   # no batch visible: drop the batch dim
                return shape[1:]
            else:                                              # part of the batch visible: that part only
                return (visible_batch_size, *shape[1:])        # NOTE: this branch is not tested

        other_out_buf_avals = [
            jax.core.ShapedArray(_grad_shape(other_out_shape_dtypes[i].shape), other_out_shape_dtypes[i].dtype)
            for i in range(len(other_out_shape_dtypes))
        ]

        # Obtain workspace limit and stream from the device.
        workspace_limit = device.memory_stats()['bytes_limit'] - device.memory_stats()['bytes_in_use']
        stream = device.get_stream_for_external_ready_events()

        # Prepare operator action backward differentiation.
        cudm.operator_prepare_action_backward_diff(
            CudensitymatContext._handle,
            op_ctx._operator,
            state_ctx._state_in,
            state_ctx._state_out_adj,
            op_ctx._compute_type,
            workspace_limit,
            CudensitymatContext._workspace_desc,
            stream)

        # Query the required buffer size for the workspace.
        required_buffer_size = cudm.workspace_get_memory_size(
            CudensitymatContext._handle,
            CudensitymatContext._workspace_desc,
            cudm.Memspace.DEVICE,
            cudm.WorkspaceKind.WORKSPACE_SCRATCH)

        # Create abstract workspace array.
        # NOTE: Memory buffers from cudaMalloc is automatically 256-aligned, which is not 
        # the case for JAX. 255 is added to the buffer size to ensure workspace is 256-aligned.
        workspace_aval = jax.core.ShapedArray((required_buffer_size + 255,), jnp.uint8)
        return workspace_aval, *state_in_adj_buf_avals, *other_out_buf_avals

    @staticmethod
    def outer_abstract(*args, **kwargs):
        """
        Abstract evaluation of the outer primitive of operator action backward differentiation.
        """
        OperatorActionBackwardDiffPrimitive.logger.info("Calling abstract evaluation of the outer primitive")
        _, *out = OperatorActionBackwardDiffPrimitive.abstract(*args, **kwargs)
        return out

    @staticmethod
    def lowering(ctx: mlir.LoweringRuleContext,
                 *in_bufs: tuple[mlir.ir.OpResult, ...],
                 device: jax.Device,
                 batch_size: int,
                 num_state_components: int,
                 other_in_types: tuple[int, ...],
                 other_in_ptrs: tuple[int, ...],
                 other_in_has_batch: tuple[bool, ...],
                 other_out_shape_dtypes: tuple[jax.ShapeDtypeStruct, ...],
                 other_out_ptrs: tuple[int, ...],
                 other_out_to_in_indices: tuple[int, ...],
                 op_ndim: int,
                 op_ptr: int,
                 state_shape: tuple[int, ...],
                 purity: cudm.StatePurity,
                 ) -> tuple[mlir.ir.OpResult, ...]:
        """
        Lowering rule of the operator action backward differentiation primitive.
        """
        OperatorActionBackwardDiffPrimitive.logger.info("Calling lowering rule")

        dtype = ctx.avals_in[0].dtype
        state_ctx = CudensitymatContext.get_state_context(purity, state_shape, batch_size, dtype)

        # Same layout rules as the forward primitive (see OperatorActionPrimitive.lowering).
        def _layout_for_ndim(ndim, has_batch_dim):
            if ndim == 0:
                return ()
            if has_batch_dim:
                return tuple(range(1, ndim)) + (0,)  # dim 0 (batch) most major
            return tuple(range(ndim))  # Fortran order, no batch dim

        operand_layouts = [None] * len(ctx.avals_in)
        for i in range(len(ctx.avals_in)):
            ndim = ctx.avals_in[i].ndim
            if i < 2 * num_state_components:
                has_batch = True  # state_in and state_out_adj both have a leading batch dim
            else:
                has_batch = other_in_has_batch[i - 2 * num_state_components]
            operand_layouts[i] = _layout_for_ndim(ndim, has_batch)

        result_layouts = [None] * len(ctx.avals_out)
        for i in range(1, num_state_components + 1):  # skip workspace at index 0
            result_layouts[i] = _layout_for_ndim(ctx.avals_out[i].ndim, True)  # state_in_adj has batch dim

        # Lower to the XLA FFI handler.
        outputs = jax.ffi.ffi_lowering(
            OperatorActionBackwardDiffPrimitive.name,
            operand_layouts=operand_layouts,
            result_layouts=result_layouts
        )(
            ctx,
            *in_bufs,
            other_in_types=mlir.dense_int_elements(other_in_types),
            other_in_ptrs=mlir.dense_int_elements(other_in_ptrs),
            batch_size=batch_size,
            num_state_components=num_state_components,
            other_out_ptrs=mlir.dense_int_elements(other_out_ptrs),
            handle=CudensitymatContext._handle,
            operator=op_ptr,
            state_in=state_ctx._state_in,
            state_out_adj=state_ctx._state_out_adj,
            state_in_adj=state_ctx._state_in_adj
        )
        return outputs

    @staticmethod
    def impl(*args, **kwargs):
        """
        Primal evaluation of the operator action backward differentiation primitive.
        """
        OperatorActionBackwardDiffPrimitive.logger.info("Calling primal evaluation")

        # The following block checks that the batch size of the state matches the batch size of the
        # other input buffers, after batcher resolves all the true buffer sizes.
        if (
            kwargs['purity'].value == 1 and args[0].ndim - 2 * kwargs['op_ndim'] == 1
            or kwargs['purity'].value == 0 and args[0].ndim - kwargs['op_ndim'] == 1
        ):  # we cannot use args[0].ndim % kwargs['op_ndim'] == 1 since ndim might be 1
            state_batch_size = args[0].shape[0]
        else:
            state_batch_size = 1

        for buf, typ in zip(args[2 * kwargs['num_state_components']:], kwargs['other_in_types']):
            if typ in (0, 1) and buf.ndim % 2 == 0:  # nonbatched base operator
                other_in_batch_size = 1
            else:
                other_in_batch_size = buf.shape[0]

            if other_in_batch_size != state_batch_size:
                raise ValueError(
                    "The batch size of an input operator buffer does not match the state batch size."
                )

        assert OperatorActionBackwardDiffPrimitive.inner_primitive is not None
        _, *out = OperatorActionBackwardDiffPrimitive.inner_primitive.bind(*args, **kwargs)
        return out

    @staticmethod
    def batcher(batched_args, batch_axes, **kwargs):
        """
        Batching rule of the operator action backward differentiation primitive.
        """
        OperatorActionBackwardDiffPrimitive.logger.info("Calling batcher")

        # state_shape always carries exactly one leading batch dim (set in operator_action),
        # so the remaining dims are physical.
        num_state_components = kwargs['num_state_components']
        other_out_to_in_indices = kwargs['other_out_to_in_indices']
        physical_state_ndim = len(kwargs['state_shape']) - 1

        # Fuse the current batch axis with any already-accumulated inner batch dims.
        fused_inputs, batch_sizes_new, batch_sizes_accumulated, accumulated_axes_present = fuse_batched_inputs(
            batched_args,
            batch_axes,
            physical_state_ndim,
        )

        # Invoke outer primitive.
        fused_outputs = list(OperatorActionBackwardDiffPrimitive.outer_primitive.bind(
            *fused_inputs, **kwargs))

        # For gradient outputs whose corresponding input was not mapped by vmap (batch_axis=None),
        # the primitive computed one gradient contribution per fused-batch element for a coefficient
        # that was broadcast across all of them. Sum those contributions to get the total gradient
        # for that shared input, so the unfuse step produces the correct scalar / (1,) shape.
        for k, i in enumerate(other_out_to_in_indices):
            if batch_axes[i + 2 * num_state_components] is None:
                fused_outputs[num_state_components + k] = fused_outputs[num_state_components + k].sum()

        # Unfuse ALL outputs: state adjoints and gradient buffers alike. Every buffer
        # has a fused leading batch axis that must be split back into
        # [batch_size_new, batch_size_accumulated, ...]; otherwise the inner vmap level
        # would see the fused product at dim 0 and fail to map it.
        batch_sizes_new_ = batch_sizes_new[:num_state_components]
        batch_sizes_accumulated_ = batch_sizes_accumulated[:num_state_components]
        accumulated_axes_present_ = accumulated_axes_present[:num_state_components]
        for i in other_out_to_in_indices:
            batch_sizes_new_ += (batch_sizes_new[i + 2 * num_state_components],)
            batch_sizes_accumulated_ += (batch_sizes_accumulated[i + 2 * num_state_components],)
            accumulated_axes_present_ += (accumulated_axes_present[i + 2 * num_state_components],)
        unfused_outputs = unfuse_batched_outputs(
            fused_outputs,
            batch_sizes_new_,
            batch_sizes_accumulated_,
            accumulated_axes_present_,
        )
        # unfuse_batched_outputs always leaves the batch axis at dim 0, regardless of which
        # axis each input was batched on, so state adjoints (always mapped) and mapped
        # gradient outputs report 0. Gradient outputs summed above (line ~514) because their
        # input was NOT mapped (in_axes=None, e.g. a shared operator-level coefficient) must
        # report None instead: they carry no batch axis at all, and reporting 0 makes JAX
        # treat the reduced value as if it still varied per-batch-element, which mismatches
        # the unbatched primal's shape and JAX rejects the backward rule.
        other_out_axes = tuple(
            None if batch_axes[i + 2 * num_state_components] is None else 0
            for i in other_out_to_in_indices
        )
        return unfused_outputs, (0,) * num_state_components + other_out_axes

register_primitive(OperatorActionBackwardDiffPrimitive)


def operator_action_backward_diff_prim(op: Operator,
                                       state_in_bufs: tuple[jax.Array, ...],
                                       state_out_adj_bufs: tuple[jax.Array, ...],
                                       device: jax.Device,
                                       batch_size: int,
                                       num_state_components: int,
                                       state_shape: tuple[int, ...],
                                       purity: cudm.StatePurity,
                                       other_in_types: tuple[int, ...],
                                       other_in_ptrs: tuple[int, ...],
                                       other_out_shape_dtypes: tuple[jax.ShapeDtypeStruct, ...],
                                       other_out_ptrs: tuple[int, ...],
                                       op_term_coeffs_indices: tuple[int, ...],
                                       op_prod_coeffs_indices: tuple[tuple[int, int], ...],
                                       base_op_indices: tuple[tuple[int, int, int], ...],
                                       op_term_coeff_grad_indices: tuple[int, ...],
                                       op_prod_coeff_grad_indices: tuple[tuple[int, int], ...],
                                       base_op_grad_indices: tuple[tuple[int, int, int], ...],
                                       ) -> tuple[jax.Array, ...]:
    """
    Wrapper around the outer primitive of OperatorActionBackwardDiffPrimitive.
    """
    logger.info("Calling operator_action_backward_diff_prim")

    other_in_bufs = []
    other_in_has_batch = []

    # Extract buffers using the same index structure as operator_action. The stored
    # batch sizes already fold in both vmap and concrete batching (set at append /
    # construction), so `> 1` is the single has-batch predicate, matching the forward
    # wrapper above.
    for i in op_term_coeffs_indices:
        buf = op.coeffs[i]
        other_in_bufs.append(buf)
        other_in_has_batch.append(op._op_term_batch_sizes[i] > 1)

    for i, j in op_prod_coeffs_indices:
        buf = op[i].coeffs[j]
        other_in_bufs.append(buf)
        other_in_has_batch.append(op[i]._op_prod_batch_sizes[j] > 1)

    for i, j, k in base_op_indices:
        base_op = op[i][j][k]
        buf = base_op.data
        other_in_bufs.append(buf)
        # Has a leading batch dim if currently vmap-traced (batch fused in by batcher)
        # or if the operator itself carries an explicit batch dimension.
        other_in_has_batch.append(base_op._batch_size > 1)

    other_in_indices = op_term_coeffs_indices + op_prod_coeffs_indices + base_op_indices
    other_out_indices = op_term_coeff_grad_indices + op_prod_coeff_grad_indices + base_op_grad_indices
    other_out_to_in_indices = [other_in_indices.index(i) for i in other_out_indices]

    out = OperatorActionBackwardDiffPrimitive.outer_primitive.bind(
        *state_in_bufs,
        *state_out_adj_bufs,
        *other_in_bufs,
        device=device,
        batch_size=batch_size,
        num_state_components=num_state_components,
        state_shape=tuple(state_shape),
        purity=purity,
        other_in_types=other_in_types,
        other_in_ptrs=other_in_ptrs,
        other_in_has_batch=tuple(other_in_has_batch),
        other_out_shape_dtypes=other_out_shape_dtypes,
        other_out_ptrs=other_out_ptrs,
        other_out_to_in_indices=tuple(other_out_to_in_indices),
        op_ndim=len(op.dims),
        op_ptr=op._ptr,
    )

    state_in_adj_bufs = out[:num_state_components]
    grad_bufs = out[num_state_components:]

    # In _operator_action_bwd, after getting grad_bufs:
    op_grad = op._copy()
    grad_idx = 0

    # Zero out all base operators that require gradient. The backend accumulates the
    # total gradient into a single buffer per unique base operator (_grad_ptr). We only
    # create one output buffer per unique _grad_ptr (deduplicated in operator_action.py),
    # so the first occurrence gets the correct total gradient and all other (duplicate)
    # occurrences must be zero so JAX doesn't overcount when it sums pytree leaves.
    for i, op_term in enumerate(op_grad.op_terms):
        op_grad.coeffs[i] = jnp.zeros_like(op_grad.coeffs[i])
        for j, op_prod in enumerate(op_term.op_prods):
            op_grad[i].coeffs[j] = jnp.zeros_like(op_grad[i].coeffs[j])
            for k, base_op in enumerate(op_prod):
                if base_op._requires_grad:
                    op_grad[i][j][k].data = jnp.zeros_like(op_grad[i][j][k].data)

    for i in op_term_coeff_grad_indices:
        op_grad.coeffs[i] = grad_bufs[grad_idx].reshape(op.coeffs[i].shape)
        grad_idx += 1

    for i, j in op_prod_coeff_grad_indices:
        op_grad[i].coeffs[j] = grad_bufs[grad_idx].reshape(op[i].coeffs[j].shape)
        grad_idx += 1

    for i, j, k in base_op_grad_indices:
        op_grad[i][j][k].data = grad_bufs[grad_idx].reshape(op[i][j][k].data.shape)
        grad_idx += 1

    return op_grad, state_in_adj_bufs
