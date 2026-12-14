# SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

from abc import ABC, abstractmethod
from numbers import Number
from typing import Sequence, Any, Tuple, Union, List, Optional
import weakref
import collections

from nvmath.internal import utils as nvmath_utils
from nvmath.internal import typemaps, tensor_wrapper
from nvmath.internal.tensor_ifc import TensorHolder

import cupy as cp
import numpy as np

from cuquantum.bindings import cudensitymat as cudm
from .state_fitting import ALSConfig
from .work_stream import WorkStream
from ._internal import utils
from ._internal.state_operations import _StateOperation
from ._internal.typemaps import ComputeTypeLike, resolve_compute_type
from ._internal.utils import InvalidObjectState


__all__ = ["DensePureState", "DenseMixedState", "MPSPureState"]


class State(ABC):
    """
    A base class on which all concrete state representations are based.
    This class mirrors the C-API more closely than its subclasses.

    Args:
        ctx: WorkStream
            Library context and other configuration information.
        hilbert_space_dims: Tuple[int]
            A tuple of the local Hilbert space dimensions.
        purity: str
            The state's purity, either "PURE" or "MIXED".
        batch_size: int
            The batch dimension of the state.
        dtype: str
            The numeric datatype for the state's coefficients.
    """

    def __init__(
        self, ctx: WorkStream, hilbert_space_dims: Tuple[int], batch_size: int, dtype: str
    ) -> None:

        self.batch_size = batch_size
        self.hilbert_space_dims = tuple(hilbert_space_dims)
        self.dtype = dtype

        self._bufs = None
        self._last_compute_event = None
        self._ctx = ctx
        self._state_ops = {}  # kind -> _StateOperation, created on first use

        # register dummy finalizer, for safe cleanup if error occurs before proper finalizer is set
        self._finalizer = weakref.finalize(self, lambda: None)
        self._finalizer.detach()
        # state-operation objects prepared with this state register here, so that they are destroyed before it
        self._upstream_finalizers = collections.OrderedDict()

    def _instantiate(self, ctx: WorkStream):
        assert ctx is not None
        if self._valid_state:
            assert self._ctx == ctx
        else:
            self._ctx = ctx
            # create state handle
            self._ptr = cudm.create_state(
                self._ctx._handle._validated_ptr,
                self._purity,
                len(self.hilbert_space_dims),
                self.hilbert_space_dims,
                self.batch_size,
                typemaps.NAME_TO_DATA_TYPE[self.dtype],
            )
            self._finalizer = weakref.finalize(
                self,
                utils.generic_finalizer,
                self._ctx.logger,
                self._upstream_finalizers,
                (cudm.destroy_state, self._ptr),
                msg=f"Destroying State instance {self}, ptr: {self._ptr}.",
            )
            utils.register_with(self, self._ctx, self._ctx.logger)

    def _check_valid_state(self, *args, **kwargs):
        if not self._valid_state:
            raise InvalidObjectState("The state cannot be used after resources are freed")

    @property
    def _valid_state(self):
        return self._finalizer.alive

    @property
    @nvmath_utils.precondition(_check_valid_state)
    def _validated_ptr(self):
        """
        Pointer to C-API counterpart.
        """
        return self._ptr

    @property
    @abstractmethod
    def _purity(self):
        pass

    @property
    @abstractmethod
    def storage(self) -> Any:
        pass

    @abstractmethod
    def attach_storage(self, storage: Any):
        pass

    @property
    @abstractmethod
    def local_info(self) -> Any:
        pass

    def _sync(self) -> None:
        """ """
        if self._last_compute_event:
            self._last_compute_event.synchronize()
            self._last_compute_event = None

    # override in concrete subclasses if other criteria for compatibility exist
    def _check_state_compatibility(self, other, operation: str):
        try:
            assert type(self) == type(other)
            assert self.hilbert_space_dims == other.hilbert_space_dims
            assert self.batch_size == other.batch_size
            assert self.dtype == other.dtype
            assert self._ctx is other._ctx
            assert self._purity == other._purity
        except AssertionError as e:
            raise ValueError(
                f"`other` argument in State.{operation}(other) is incompatible with instance."
            ) from e

    def _check_factors(self, factors) -> Union[np.ndarray, cp.ndarray]:
        """Validate the shape and data type of scaling factor(s) without moving them to the GPU."""
        if isinstance(factors, Number):
            factors = np.full((self.batch_size,), factors)
        elif isinstance(factors, Sequence):
            if not len(factors) == self.batch_size:
                raise ValueError("factors must be of same length as State's batch_size.")
            factors = np.array(factors)
        elif isinstance(factors, (np.ndarray, cp.ndarray)):
            if not factors.shape == (self.batch_size,):
                raise ValueError(
                    "factors passed as NDArray must be one-dimensional and of length batch_size."
                )
        else:
            raise TypeError("factors must be of type Number, Sequence, np.ndarray or cp.ndarray.")
        if not cp.can_cast(factors, self.dtype, casting="same_kind"):
            raise TypeError(
                f"The provided scaling factors with data type {type(factors.dtype)} "
                f"cannot be safely cast to State's data type {self.dtype}."
            )
        return factors

    def _state_operation(self, kind: str) -> _StateOperation:
        """Return this state's operation object of ``kind``, creating it on first use or after it was destroyed."""
        operation = self._state_ops.get(kind)
        if operation is not None and operation._valid_state:
            return operation
        if operation is not None:
            operation.release_registrations()
        operation = _StateOperation(kind, self)
        self._state_ops[kind] = operation
        return operation

    def _resolve_operation_compute_type(self, compute_type):
        return resolve_compute_type(compute_type, self.dtype)

    def _run_state_operation(self, operation, states, compute_type, prepare_only, make_value):
        """
        Prepare ``operation`` for ``states`` and, unless ``prepare_only``, compute it with the device pointer returned
        by ``make_value`` (called on the stream of the WorkStream, together with the value it returns to the caller).
        """
        operation.prepare(states, compute_type)
        if prepare_only:
            return None
        ctx = self._ctx
        with nvmath_utils.device_ctx(ctx.device_id), ctx._stream_holder.ctx:
            value, value_ptr = make_value()
        ctx._maybe_allocate()
        with nvmath_utils.device_ctx(ctx.device_id), utils.cuda_call_ctx(ctx) as (event, elapsed):
            operation.compute(states, value_ptr)
        for participant in (*states, operation, ctx):
            participant._last_compute_event = event
        return value

    def _real_dtype(self) -> str:
        return np.finfo(self.dtype).dtype.name if self.dtype.startswith("complex") else self.dtype

    def _factors_on_device(self, factors):
        """``make_value`` callback uploading validated scaling factor(s)."""

        def make_value():
            factors_arr = cp.ascontiguousarray(cp.asarray(factors, dtype=self.dtype))
            return factors_arr, factors_arr.data.ptr

        return make_value

    def _result_array(self, dtype):
        """``make_value`` callback allocating one result per instance of the batch."""

        def make_value():
            res = cp.empty(self.batch_size, dtype=dtype, order="F")
            return res, res.data.ptr

        return make_value

    @nvmath_utils.precondition(_check_valid_state)
    def inplace_scale(
        self,
        factors: Union[Number, Sequence, np.ndarray, cp.ndarray],
        *,
        compute_type: Optional[ComputeTypeLike] = None,
        prepare_only: bool = False,
    ) -> None:
        """
        Scale the state by scalar factor(s).

        Args:
            factors: Scalar factor(s) used in scaling the state. If a single number is provided,
                scale all batched states by the same factor.
            compute_type: The compute type (see :meth:`norm`). It is validated, but the scaling of dense and MPS states
                always uses the precision of the data type of the state.
            prepare_only: If ``True``, check the arguments and prepare the computation (which determines the workspace
                size required by the :class:`WorkStream`) without scaling the state.
        """
        compute_type = self._resolve_operation_compute_type(compute_type)
        factors = self._check_factors(factors)
        operation = self._state_operation("scaling")
        self._run_state_operation(operation, (self,), compute_type, prepare_only, self._factors_on_device(factors))

    @nvmath_utils.precondition(_check_valid_state)
    def norm(
        self, *, compute_type: Optional[ComputeTypeLike] = None, prepare_only: bool = False
    ) -> Optional[cp.ndarray]:
        """
        Compute the squared Frobenius norm(s) of the state.

        Args:
            compute_type: The compute type of the computation: a data type name (``"float32"``, ``"float64"``,
                ``"complex64"``, ``"complex128"``) for its default compute type, or a
                :class:`cuquantum.bindings.cudensitymat.ComputeType` enumerator (or the :class:`cuquantum.ComputeType`
                enumerator of the same name; its integer compute types are not supported). ``None`` or
                ``cuquantum.ComputeType.COMPUTE_DEFAULT`` (default) select the default compute type of the
                data type of the state. The
                tensor network contractions of MPS states honor it where they support it for the data type on the GPU;
                dense states use the default compute type of their data type.
            prepare_only: If ``True``, check the arguments and prepare the computation (which determines the workspace
                size required by the :class:`WorkStream`) without computing the norm(s), and return ``None``.

        Returns:
            An array of squared Frobenius norm(s) of length ``batch_size``, or ``None`` if ``prepare_only`` is ``True``.
        """
        compute_type = self._resolve_operation_compute_type(compute_type)
        operation = self._state_operation("norm")
        return self._run_state_operation(
            operation, (self,), compute_type, prepare_only, self._result_array(self._real_dtype())
        )

    @nvmath_utils.precondition(_check_valid_state)
    def trace(
        self, *, compute_type: Optional[ComputeTypeLike] = None, prepare_only: bool = False
    ) -> Optional[cp.ndarray]:
        """
        Compute the trace(s) of the state.

        Args:
            compute_type: The compute type (see :meth:`norm`).
            prepare_only: If ``True``, check the arguments and prepare the computation (which determines the workspace
                size required by the :class:`WorkStream`) without computing the trace(s), and return ``None``.

        Returns:
            An array of trace(s) of length ``batch_size``, or ``None`` if ``prepare_only`` is ``True``.
        """
        compute_type = self._resolve_operation_compute_type(compute_type)
        operation = self._state_operation("trace")
        return self._run_state_operation(operation, (self,), compute_type, prepare_only, self._result_array(self.dtype))

    @nvmath_utils.precondition(_check_valid_state)
    def inplace_accumulate(
        self,
        other,
        factors: Union[Number, Sequence, np.ndarray, cp.ndarray] = 1,
        *,
        compute_type: Optional[ComputeTypeLike] = None,
        scope_config: Union[ALSConfig, dict, None] = None,
        prepare_only: bool = False,
    ) -> None:
        """
        Inplace accumulate another state scaled by factor(s) into this state.

        MPS states are accumulated by a variational ALS fitting within the current bond extents of this state, which
        it keeps. Currently, both MPS states must have the same maximum bond dimensions and at least two sites,
        ``other`` must be a different state whose storage buffers do not overlap with those of this state, the
        current and maximum bond dimensions must satisfy the bond limits described in :class:`MPSPureState`
        (otherwise this method raises ``cuDensityMatError``), and distributed execution is not supported.

        Args:
            other: The other state to be scaled and accumulated into this state.
            factors: Scalar factor(s) used in scaling `other`. If a single number is provided,
                scale all batched states in `other` by the same factor. Defaults to 1.
            compute_type: The compute type (see :meth:`norm`); the ALS fitting of MPS states honors it where it supports
                it for the data type on the GPU.
            scope_config: Configuration of the ALS fitting of MPS states as an :class:`ALSConfig` object, or a ``dict``
                containing the parameters of its constructor. If not specified, the defaults documented in
                :class:`ALSConfig` are used. Ignored for dense states.
            prepare_only: If ``True``, check the arguments and prepare the computation (which determines the workspace
                size required by the :class:`WorkStream`) without accumulating.
        """
        compute_type = self._resolve_operation_compute_type(compute_type)
        scope_config = nvmath_utils.check_or_create_options(
            ALSConfig, scope_config, "ALS configuration", keep_none=True
        )
        self._check_state_compatibility(other, "inplace_accumulate")
        factors = self._check_factors(factors)
        operation = self._state_operation("accumulation")
        if isinstance(self, FactorizedState):  # the ALS configuration applies to MPS states only
            operation.configure_scope(scope_config)
        self._run_state_operation(
            operation, (other, self), compute_type, prepare_only, self._factors_on_device(factors)
        )

    @nvmath_utils.precondition(_check_valid_state)
    def inner_product(
        self, other, *, compute_type: Optional[ComputeTypeLike] = None, prepare_only: bool = False
    ) -> Optional[cp.ndarray]:
        """
        Compute the inner product(s) between two states.

        The inner product is ``<self|other>``: the coefficients of this state are complex-conjugated. For mixed states,
        it is the Frobenius (Hilbert-Schmidt) inner product ``Tr(self^dagger other)`` of the density matrices.

        Args:
            other: The other state to compute inner product with.
            compute_type: The compute type (see :meth:`norm`).
            prepare_only: If ``True``, check the arguments and prepare the computation (which determines the workspace
                size required by the :class:`WorkStream`) without computing the inner product(s), and return
                ``None``.

        Returns:
            An array of inner product(s) of length ``batch_size``, or ``None`` if ``prepare_only`` is ``True``.
        """
        compute_type = self._resolve_operation_compute_type(compute_type)
        self._check_state_compatibility(other, "inner_product")
        operation = self._state_operation("inner_product")
        return self._run_state_operation(
            operation, (self, other), compute_type, prepare_only, self._result_array(self.dtype)
        )

    @nvmath_utils.precondition(_check_valid_state)
    def _attach_component_storage(self, data: Sequence) -> None:
        """
        Attaches GPU buffers to this instance. This instance doesn't own the buffers.
        All elements of data need to be on this instances device_id and Fortran ordered. No copy is created and the buffer is a reference to data argument.

        Args:
            data: Sequence
                Sequence of NDarray like objects containing the statevector coefficients.
                The length of the sequence should be identical to self._num_components.
                The elements of data need to be on device(options.device_id) and need to be F-ordered, otherwise exceptions are raised in the initialization.
        """
        bufs = [tensor_wrapper.wrap_operands((d,))[0] for d in data]
        try:
            num_components = len(data)
            if num_components != self._num_components:
                raise ValueError(
                    "Trying to attach component storage of incorrect length to this instance of state.",
                )
            for buf in bufs:
                if buf.dtype != self.dtype:
                    raise ValueError("Supplied buffer's dtype doesn't match instances dtype.")
                if buf.device != "cuda" or buf.device_id != self._ctx.device_id:
                    raise ValueError(
                        "State component storages needs to be provided as GPU residing ndarray-like objects located on same GPU as State instance.",
                    )
                if not buf.tensor.flags["F_CONTIGUOUS"]:
                    raise ValueError(
                        "State component storages need to be contiguous and F-ordered."
                    )
            expected_sizes = self._component_storage_size
            received_sizes = tuple(buf.tensor.dtype.itemsize * buf.tensor.size for buf in bufs)
            if not received_sizes == expected_sizes:
                raise ValueError(
                    f"The supplied storage sizes, {received_sizes}, do not match the expected storage sizes, {expected_sizes}.\
                Both storage sizes are reported in bytes."
                )
        except ValueError as e:
            raise e

        cudm.state_attach_component_storage(
            self._ctx._handle._validated_ptr,
            self._ptr,
            num_components,
            tuple(buf.data_ptr for buf in bufs),
            received_sizes,
        )
        self._bufs = bufs

    @property
    @nvmath_utils.precondition(_check_valid_state)
    def _num_components(self):
        """
        Number of components in the state storage.
        """
        return cudm.state_get_num_components(self._ctx._handle._validated_ptr, self._ptr)

    @property
    @nvmath_utils.precondition(_check_valid_state)
    def _component_storage_size(self):
        """
        Size of each of the components in the state storage in bytes.
        """
        sizes = cudm.state_get_component_storage_size(
            self._ctx._handle._validated_ptr, self._ptr, self._num_components
        )
        return sizes

    @property
    @nvmath_utils.precondition(_check_valid_state)
    def _component_storage(self) -> Sequence[TensorHolder]:
        """
        Non-blocking return of reference to buffers.
        """
        return self._bufs

    @property
    @nvmath_utils.precondition(_check_valid_state)
    def _local_info(self) -> List[Tuple[Tuple[int], Tuple[int]]]:
        infos = []
        for local_component_index in range(self._num_components):
            _, component_num_modes, _ = self._get_component_num_modes(local_component_index)
            component_mode_extents = np.zeros((component_num_modes,), dtype="int64")
            component_mode_offsets = np.zeros((component_num_modes,), dtype="int64")
            _global_component_index = np.zeros((1,), dtype="int32")
            _component_num_modes = np.zeros((1,), dtype="int32")

            cudm.state_get_component_info(
                self._ctx._handle._validated_ptr,
                self._validated_ptr,
                local_component_index,
                _global_component_index.ctypes.data,
                _component_num_modes.ctypes.data,
                component_mode_extents.ctypes.data,
                component_mode_offsets.ctypes.data,
            )
            component_mode_extents = tuple(component_mode_extents)
            component_mode_offsets = tuple(component_mode_offsets)
            if self.batch_size == 1:
                component_mode_extents = component_mode_extents + (1,)
                component_mode_offsets = component_mode_offsets + (0,)
            infos.append((component_mode_extents, component_mode_offsets))
        return infos

    def _get_component_num_modes(self, local_component_index: int):
        batch_mode_location = np.zeros((1,), dtype=np.int32)
        component_num_modes = np.zeros((1,), dtype=np.int32)
        global_component_index = np.zeros((1,), dtype=np.int32)
        cudm.state_get_component_num_modes(
            self._ctx._handle._validated_ptr,
            self._validated_ptr,
            local_component_index,
            global_component_index.ctypes.data,
            component_num_modes.ctypes.data,
            batch_mode_location.ctypes.data,
        )
        return global_component_index[0], component_num_modes[0], batch_mode_location[0]

    @abstractmethod
    def clone(self, bufs) -> "State":
        pass


class DenseState(State):
    """
    A state in dense representation.
    """

    @property
    def storage(self) -> cp.ndarray:
        """
        The state's local storage buffer.

        Returns:
            cp.ndarray:
                The state's local storage buffer.
        """
        data = self._component_storage
        if data is not None:
            return data[0].tensor

    @property
    def storage_size(self) -> int:
        """
        Storage buffer size in number of elements of data type `dtype`.

        Returns:
            int: Storage buffer size in number of elements of data type `dtype`.
        """
        return self._component_storage_size[0] // np.dtype(self.dtype).itemsize

    def view(self) -> cp.ndarray:
        """
        Return a multidimensional view on the local slice of the storage buffer.

        .. note::
            When ``batch_size`` is 1, the last mode of the view will be the batch mode of dimension 1.
        """
        shape, _ = self.local_info
        if self.storage.size == np.prod(shape) and len(self.storage.shape) > 1:
            view = self.storage.reshape(shape, order="F")

        else:
            view = self.storage[: np.prod(shape)].reshape(shape, order="F")
        assert view.base is self.storage
        return view

    @property
    def local_info(self) -> Tuple[Tuple[int], Tuple[int]]:
        """
        Local storage buffer dimensions as well as local mode offsets.

        Returns:
            Tuple[int]
                Local storage buffer dimensions, with the last dimension being the batch dimension.
            Tuple[int]
                Local mode offsets.
        """
        dims, offsets = self._local_info[0]
        return dims, offsets

    def attach_storage(self, data: cp.ndarray) -> None:
        """
        Attach a data buffer to the state.

        Args:
            data: The data buffer to be attached to the state.

        .. note::
            The data buffer needs to match the hilbert space dimensions, batch size and data type
            passed to the ``__init__`` function. In addition, the data buffer needs to be Fortran
            contiguous and located on the same device as the :class:`WorkStream` passed to the ``__init__`` function.
        """
        self._attach_component_storage((data,))

    def allocate_storage(self) -> None:
        """
        Allocate an appropriately sized data buffer and attach it to the state.
        """
        with cp.cuda.Device(self._ctx.device_id):
            state_storage_buf = cp.zeros((self.storage_size,), dtype=self.dtype)
            self.attach_storage(state_storage_buf)

    def clone(self, buf: cp.ndarray) -> "DenseState":
        """Clone the state with a new data buffer.

        Args:
            buf: The data buffer to be attached to the new state.

        Returns:
            A state with same metadata as the original state and a new data buffer.
        """
        if buf.dtype != self.dtype:
            raise ValueError(
                f"The supplied data buffer's data type {buf.dtype} does not match the original "
                f"instances data type {self.dtype}."
            )
        new_instance = type(self)(self._ctx, self.hilbert_space_dims, self.batch_size, self.dtype)
        size = new_instance.storage_size
        if not buf.flags.f_contiguous:
            raise ValueError("The supplied data buffer is not Fortran ordered and contiguous.")
        if np.prod(buf.shape) != size:
            raise ValueError(
                f"The supplied data buffer size, {buf.size} does not match the expected size: {size}."
            )
        if len(buf.shape) > 1:
            # only applicable to multi-GPU usage, may break for MGMN with correctly sized buffers
            new_instance_shape, _ = new_instance.local_info
            squeezed_shape = new_instance_shape[:-1] if self.batch_size == 1 else new_instance_shape
            if not (buf.shape == new_instance_shape or buf.shape == squeezed_shape):
                raise ValueError(
                    f"The supplied data buffer shape is not compatible with the required local state slice size."
                    " Note that non-1D data buffers are only supported in single-GPU usage."
                )
        new_instance.attach_storage(buf)
        return new_instance


class FactorizedState(State):
    """
    A state in factorized (multi-component) representation.
    """

    def __init__(
        self,
        ctx: WorkStream,
        hilbert_space_dims: Tuple[int],
        bond_dims: Tuple[int],
        batch_size: int,
        dtype: str,
    ) -> None:
        super().__init__(ctx, hilbert_space_dims, batch_size, dtype)
        self.bond_dims = tuple(bond_dims)

    def _check_state_compatibility(self, other, operation: str):
        super()._check_state_compatibility(other, operation)
        if operation == "inner_product":
            return  # the inner product accepts different maximum (and current) bond dimensions
        if other is self:
            raise ValueError(f"An MPS state cannot be passed as `other` to its own State.{operation}(other).")
        try:
            assert self.bond_dims == other.bond_dims
        except AssertionError as e:
            raise ValueError(
                f"`other` argument in State.{operation}(other) is incompatible with instance: "
                "the maximum bond dimensions differ."
            ) from e

    def _instantiate(self, ctx: WorkStream):
        assert ctx is not None
        if self._valid_state:
            assert self._ctx == ctx
        else:
            self._ctx = ctx
            self._ptr = cudm.create_state_mps(
                self._ctx._handle._validated_ptr,
                self._purity,
                len(self.hilbert_space_dims),
                self.hilbert_space_dims,
                0,  # CUDENSITYMAT_BOUNDARY_CONDITION_OPEN
                self.bond_dims,
                typemaps.NAME_TO_DATA_TYPE[self.dtype],
                self.batch_size,
            )
            self._finalizer = weakref.finalize(
                self,
                utils.generic_finalizer,
                self._ctx.logger,
                self._upstream_finalizers,
                (cudm.destroy_state, self._ptr),
                msg=f"Destroying State instance {self}, ptr: {self._ptr}.",
            )
            utils.register_with(self, self._ctx, self._ctx.logger)

    @property
    def storage(self) -> List[cp.ndarray]:
        """
        The state's local storage buffers, one per MPS component tensor.

        Returns:
            List[cp.ndarray]:
                A list of the state's local storage buffers.
        """
        data = self._component_storage
        if data is not None:
            return [buf.tensor for buf in data]

    @property
    def storage_sizes(self) -> List[int]:
        """
        Storage buffer sizes in number of elements of data type ``dtype``, one per component.

        Returns:
            List[int]: Storage buffer sizes in number of elements of data type ``dtype``.
        """
        itemsize = np.dtype(self.dtype).itemsize
        return [size // itemsize for size in self._component_storage_size]

    @property
    def local_info(self) -> List[Tuple[Tuple[int], Tuple[int]]]:
        """
        Local storage buffer dimensions and mode offsets for each component.

        Returns:
            List[Tuple[Tuple[int], Tuple[int]]]:
                A list of (mode_extents, mode_offsets) tuples, one per component. The last mode of each component is
                the batch mode, of extent 1.
        """
        return self._local_info

    def attach_storage(self, data: List[cp.ndarray]) -> None:
        """
        Attach data buffers to the state, one per component.

        Args:
            data: A list of data buffers, one per MPS component tensor.

        .. note::
            Each data buffer needs to match the corresponding component's expected size and data type.
            All buffers need to be Fortran contiguous and located on the same device as the
            :class:`WorkStream` passed to the ``__init__`` function.
        """
        self._attach_component_storage(data)

    def allocate_storage(self) -> None:
        """
        Allocate appropriately sized data buffers and attach them to the state.
        """
        with cp.cuda.Device(self._ctx.device_id):
            bufs = [cp.zeros((size,), dtype=self.dtype) for size in self.storage_sizes]
            self.attach_storage(bufs)

    def clone(self, bufs: List[cp.ndarray]) -> "FactorizedState":
        """Clone the state with new data buffers.

        Args:
            bufs: A list of data buffers, one per MPS component tensor.

        Returns:
            A state with same metadata as the original state and new data buffers.
        """
        if len(bufs) != self._num_components:
            raise ValueError(
                f"Expected {self._num_components} buffers, got {len(bufs)}."
            )
        expected_sizes = self.storage_sizes
        for i, buf in enumerate(bufs):
            if buf.dtype != self.dtype:
                raise ValueError(
                    f"Buffer {i} data type {buf.dtype} does not match the state's data type {self.dtype}."
                )
            if not buf.flags.f_contiguous:
                raise ValueError(f"Buffer {i} is not Fortran ordered and contiguous.")
            if np.prod(buf.shape) != expected_sizes[i]:
                raise ValueError(
                    f"Buffer {i} size {buf.size} does not match expected size {expected_sizes[i]}."
                )
        new_instance = type(self)(
            self._ctx, self.hilbert_space_dims, self.bond_dims, self.batch_size, self.dtype
        )
        new_instance.attach_storage(bufs)
        return new_instance


class MPSPureState(FactorizedState):
    """
    MPSPureState(ctx, hilbert_space_dims, bond_dims, batch_size, dtype)

    Pure state in MPS (Matrix Product State) factorized representation.

    Each site tensor has up to 3 modes with the following ordering (Fortran contiguous):

    - Leftmost site (i=0): ``(phys, bond_right)``
    - Interior sites: ``(bond_left, phys, bond_right)``
    - Rightmost site (i=N-1): ``(bond_left, phys)``

    Here ``phys`` has the extent of the local Hilbert space dimension at that site,
    while ``bond_left`` and ``bond_right`` have the extents of the corresponding bond dimensions.

    A storage buffer needs to be attached via the :meth:`attach_storage` method or allocated via
    the :meth:`allocate_storage` method. The appropriate sizes for the storage buffers as well as
    information on the storage layout are available in the :attr:`local_info` attribute.

    Args:
        ctx: The execution context, which contains information on device ID and logging.
        hilbert_space_dims: A tuple of the local Hilbert space dimensions.
        bond_dims: A tuple of the maximum bond dimensions. For open boundary conditions, the length must be
            equal to the number of space modes minus one.
        batch_size: Batch dimension of the state, which must be 1: batched MPS states are not supported.
        dtype: Numeric data type of the state's coefficients.

    .. note::
        - One-site bond limit: the one-site updates (the ALS fitting of :meth:`inplace_accumulate` and of
          :class:`OperatorAction`, one-site TDVP, and one-site DMRG) require every current bond extent to be at most
          the physical dimension of each neighbouring site times the current extent of that site's other bond (a
          chain end counting as 1); otherwise they raise ``cuDensityMatError`` (status ``NOT_SUPPORTED``) when they
          are prepared. For example, with four sites of dimension 2 the largest such bond extents are
          ``(2, 4, 2)``.
        - The maximum bond dimensions ``bond_dims`` must satisfy the same limit, with the maximum extents of the
          neighbouring bonds, independently of the current bond extents (see :meth:`set_current_bond_extents`).
        - After writing to the attached storage buffers in place, call :meth:`attach_storage` again (which keeps the
          current bond extents) or :meth:`set_current_bond_extents` (for example with :attr:`current_bond_extents`)
          before computing the :meth:`norm` or :meth:`trace` of this state or its :meth:`inner_product` with itself,
          or using it as the initial state of a two-site shift-invert DMRG :class:`EigenDecomposition`; otherwise
          these computations may return wrong results.
        - The operations on MPS states do not support distributed execution.

    Examples:
        >>> import cupy as cp
        >>> from cuquantum.densitymat import WorkStream, MPSPureState

        To create an ``MPSPureState`` of batch size 1 and double-precision complex data type

        >>> ctx = WorkStream(stream=cp.cuda.Stream())
        >>> hilbert_space_dims = (2, 2, 2)
        >>> bond_dims = (2, 2)
        >>> psi = MPSPureState(ctx, hilbert_space_dims, bond_dims, 1, "complex128")
        >>> psi.allocate_storage()
    """

    def __init__(
        self,
        ctx: WorkStream,
        hilbert_space_dims: Sequence[int],
        bond_dims: Sequence[int],
        batch_size: int,
        dtype: str,
    ) -> None:
        """
        Initialize a pure state in MPS factorized representation.
        """
        super().__init__(ctx, hilbert_space_dims, bond_dims, batch_size, dtype)
        self._instantiate(ctx)

    @property
    def _purity(self):
        return cudm.StatePurity.PURE

    @property
    def current_bond_extents(self) -> Tuple[int, ...]:
        """The current (valid) bond extents, one per bond.

        For open boundary conditions there are ``len(hilbert_space_dims) - 1`` bonds. The current
        extents may differ from the maximum (buffer) extents :attr:`bond_dims` after truncating updates.
        """
        n_bonds = len(self.bond_dims)
        if n_bonds == 0:
            return ()
        out = np.empty(n_bonds, dtype=np.int64)
        cudm.state_mps_get_current_bond_extents(
            self._ctx._handle._validated_ptr, self._validated_ptr, out.ctypes.data
        )
        return tuple(int(extent) for extent in out)

    def set_current_bond_extents(self, bond_extents: Union[Sequence[int], None]) -> None:
        """Record the current (valid) bond extents (metadata only; no storage change).

        Args:
            bond_extents: Current bond extents, length equal to the number of bonds
                (``len(hilbert_space_dims) - 1`` for open boundary conditions); each must
                satisfy ``0 < extent <= bond_dims[i]``.
        """
        n_bonds = len(self.bond_dims)
        if n_bonds == 0:
            cudm.state_mps_set_current_bond_extents(
                self._ctx._handle._validated_ptr, self._validated_ptr, 0
            )
            return
        if bond_extents is None:
            raise ValueError("bond_extents must be provided for an MPS with bonds.")
        extents = np.asarray(bond_extents)
        if extents.ndim != 1:
            raise ValueError("bond_extents must be a one-dimensional sequence.")
        if extents.shape[0] != n_bonds:
            raise ValueError(
                f"bond_extents must have length {n_bonds}, got {extents.shape[0]}."
            )
        extents = np.ascontiguousarray(extents, dtype=np.int64)
        cudm.state_mps_set_current_bond_extents(
            self._ctx._handle._validated_ptr, self._validated_ptr, extents
        )


class DensePureState(DenseState):
    """
    DensePureState(ctx, hilbert_space_dims, batch_size, dtype)

    Pure state in dense (state-vector) representation.

    A storage buffer needs to be attached via the :meth:`attach_storage` method or allocated via the :meth:`allocate_storage` method. The appropriate size for the storage buffer as well as information on the storage layout is available in the :attr:`local_info` attribute.

    Args:
        ctx: The execution context, which contains information on device ID and logging.
        hilbert_space_dims: A tuple of the local Hilbert space dimensions.
        batch_size: Batch dimension of the state.
        dtype: Numeric data type of the state's coefficients.

    Examples:
        >>> import cupy as cp
        >>> from cuquantum.densitymat import WorkStream, DensePureState

        To create a ``DensePureState`` of batch size 1 and double-precision complex data type, we need to first initialize it and then attach the storage buffer through the :meth:`attach_storage` method as follows

        >>> ctx = WorkStream(stream=cp.cuda.Stream())
        >>> hilbert_space_dims = (2, 2, 2)
        >>> rho = DensePureState(ctx, hilbert_space_dims, 1, "complex128")
        >>> rho.attach_storage(cp.zeros(rho.storage_size, dtype=rho.dtype))
    """

    def __init__(
        self, ctx: WorkStream, hilbert_space_dims: Sequence[int], batch_size: int, dtype: str
    ) -> None:
        """
        Initialize a pure state in dense (state-vector) representation.
        """
        super().__init__(ctx, hilbert_space_dims, batch_size, dtype)
        self._instantiate(ctx)

    @property
    def _purity(self):
        return cudm.StatePurity.PURE


class DenseMixedState(DenseState):
    """
    DenseMixedState(ctx, hilbert_space_dims, batch_size, dtype)

    Mixed state in dense (density-matrix) representation.

    A storage buffer needs to be attached via the :meth:`attach_storage` method or allocated via the :meth:`allocate_storage` method. The appropriate size for the storage buffer as well as information on the storage layout is available in the :attr:`local_info` attribute.

    Args:
        ctx: The execution context, which contains information on device ID and logging.
        hilbert_space_dims: A tuple of the local Hilbert space dimensions.
        batch_size: Batch dimension of the state.
        dtype: Numeric data type of the state's coefficients.

    Examples:
        >>> import cupy as cp
        >>> from cuquantum.densitymat import WorkStream, DenseMixedState

        To create a ``DenseMixedState`` of batch size 1 and double-precision complex data type, we need to first initialize it and then attach the storage buffer through the :meth:`attach_storage` method as follows

        >>> ctx = WorkStream(stream=cp.cuda.Stream())
        >>> hilbert_space_dims = (2, 2, 2)
        >>> rho = DenseMixedState(ctx, hilbert_space_dims, 1, "complex128")
        >>> rho.attach_storage(cp.zeros(rho.storage_size, dtype=rho.dtype))
    """

    def __init__(
        self, ctx: WorkStream, hilbert_space_dims: Sequence[int], batch_size: int, dtype: str
    ) -> None:
        """
        Initialize a mixed state in dense (density-matrix) representation.
        """
        super().__init__(ctx, hilbert_space_dims, batch_size, dtype)
        self._instantiate(ctx)

    @property
    def _purity(self):
        return cudm.StatePurity.MIXED
