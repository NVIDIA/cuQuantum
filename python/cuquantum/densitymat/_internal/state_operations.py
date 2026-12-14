# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Owner of one prepared state-operation object of the C API (scaling, norm, trace, inner product, accumulation)."""

import collections
import copy
import weakref

import numpy as np
from nvmath.internal import utils as nvmath_utils

from cuquantum.bindings import cudensitymat as cudm

from . import utils
from ..state_fitting import ALSConfig, _build_als_config_handle


# kind -> (create, destroy, prepare, compute, number of quantum states). Prepare and Compute take the quantum states
# in the order the caller passes them: inner product (left, right), accumulation (state_in, state_out).
_OPERATIONS = {
    "scaling": (
        cudm.create_state_scaling,
        cudm.destroy_state_scaling,
        cudm.state_scaling_prepare,
        cudm.state_scaling_compute,
        1,
    ),
    "norm": (
        cudm.create_state_norm,
        cudm.destroy_state_norm,
        cudm.state_norm_prepare,
        cudm.state_norm_compute,
        1,
    ),
    "trace": (
        cudm.create_state_trace,
        cudm.destroy_state_trace,
        cudm.state_trace_prepare,
        cudm.state_trace_compute,
        1,
    ),
    "inner_product": (
        cudm.create_state_inner_product,
        cudm.destroy_state_inner_product,
        cudm.state_inner_product_prepare,
        cudm.state_inner_product_compute,
        2,
    ),
    "accumulation": (
        cudm.create_state_accumulation,
        cudm.destroy_state_accumulation,
        cudm.state_accumulation_prepare,
        cudm.state_accumulation_compute,
        2,
    ),
}


class _StateOperation:
    """
    One C state-operation object, owned by the quantum state that created it.

    The object is destroyed before its owner state, before the quantum states of its last preparation, and before the
    ``WorkStream``, as the C API requires the library context and the prepared quantum states to outlive it.
    """

    def __init__(self, kind: str, owner) -> None:
        create, destroy, self._prepare_function, self._compute_function, self._num_states = _OPERATIONS[kind]
        self.kind = kind
        self._ctx = owner._ctx
        self._upstream_finalizers = collections.OrderedDict()
        self._last_compute_event = None
        # ALS configuration in effect (accumulation only): the C object starts with the defaults, and every successful
        # Configure replaces it. Configure is skipped when the requested configuration compares equal to it.
        self._scope_config = ALSConfig() if kind == "accumulation" else None
        self._registered_states = weakref.WeakSet()  # quantum states holding this object's finalizer key

        self._finalizer = weakref.finalize(self, lambda: None)
        self._finalizer.detach()
        with nvmath_utils.device_ctx(self._ctx.device_id):
            self._ptr = create(self._ctx._handle._validated_ptr)
        self._finalizer = weakref.finalize(
            self,
            utils.generic_finalizer,
            self._ctx.logger,
            self._upstream_finalizers,
            (destroy, self._ptr),
            msg=f"Destroying state {kind} object {self}, ptr: {self._ptr}.",
        )
        utils.register_with(self, self._ctx, self._ctx.logger)
        self._owner = weakref.ref(owner)
        self._register_with_state(owner)

    @property
    def _valid_state(self) -> bool:
        return self._finalizer.alive

    def _register_with_state(self, state) -> None:
        utils.register_with(self, state, self._ctx.logger)  # idempotent: keyed by this object's finalizer
        self._registered_states.add(state)

    def _unregister_from_state(self, state) -> None:
        state._upstream_finalizers.pop(self._finalizer, None)
        self._registered_states.discard(state)

    def release_registrations(self) -> None:
        """Remove the finalizer key of this (destroyed) object from the ``WorkStream`` and the quantum states."""
        assert not self._valid_state
        self._ctx._upstream_finalizers.pop(self._finalizer, None)
        for state in list(self._registered_states):
            self._unregister_from_state(state)

    def _wait_for_submitted_work(self) -> None:
        """The C API requires all work submitted through the object to complete before it is configured or prepared."""
        if self._last_compute_event is not None:
            self._last_compute_event.synchronize()
            self._last_compute_event = None

    def configure_scope(self, scope_config) -> None:
        """Attach the ALS configuration ``scope_config`` (accumulation only); ``None`` attaches the defaults."""
        assert self.kind == "accumulation"
        scope_config = nvmath_utils.check_or_create_options(ALSConfig, scope_config, "ALS configuration")
        if scope_config == self._scope_config:
            return
        self._wait_for_submitted_work()
        handle = self._ctx._handle._validated_ptr
        attribute = cudm.StateFittingAttribute.FITTING_SPLIT_SCOPE_ALS_CONFIG
        with nvmath_utils.device_ctx(self._ctx.device_id):
            als_ptr = _build_als_config_handle(handle, scope_config)
            try:
                value = np.array([als_ptr], dtype=cudm.get_state_fitting_attribute_dtype(attribute))
                cudm.state_accumulation_configure(
                    handle, self._ptr, attribute, value.ctypes.data, value.dtype.itemsize
                )
            finally:
                cudm.destroy_state_fitting_scope_split_als_config(als_ptr)
        self._scope_config = copy.deepcopy(scope_config)

    def prepare(self, states, compute_type) -> None:
        """Prepare the object for ``states`` and update the workspace requirement of the ``WorkStream``."""
        assert len(states) == self._num_states
        self._wait_for_submitted_work()
        ctx = self._ctx
        with nvmath_utils.device_ctx(ctx.device_id):
            self._prepare_function(
                ctx._handle._validated_ptr,
                self._ptr,
                *(state._validated_ptr for state in states),
                compute_type,
                ctx._memory_limit,
                ctx._validated_ptr,
                0,
            )
        # Only the owner and the quantum states of this preparation must outlive the object from now on.
        owner = self._owner()
        for state in list(self._registered_states):
            if state is not owner and not any(state is prepared for prepared in states):
                self._unregister_from_state(state)
        for state in states:
            self._register_with_state(state)
        ctx._update_required_size_upper_bound()

    def compute(self, states, value_ptr: int) -> None:
        """Submit the Compute on the stream of the ``WorkStream``; the caller records the completion event."""
        ctx = self._ctx
        self._compute_function(
            ctx._handle._validated_ptr,
            self._ptr,
            *(state._validated_ptr for state in states),
            value_ptr,
            ctx._validated_ptr,
            ctx._stream_holder.ptr,
        )
