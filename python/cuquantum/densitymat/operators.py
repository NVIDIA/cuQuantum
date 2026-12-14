# SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause


from typing import Iterable, Optional, Tuple, List, Set, Union, Sequence, Callable, Any
from numbers import Number
import weakref
import collections

import numpy as np
import cupy as cp

from nvmath.internal import utils as nvmath_utils
from nvmath.internal import typemaps
from nvmath.internal.tensor_wrapper import wrap_operand

from cuquantum.bindings import cudensitymat as cudm
from .elementary_operator import ElementaryOperator, DenseOperator, MultidiagonalOperator
from .matrix_operator import MatrixOperator, LocalDenseMatrixOperator
from .matrix_product_operator import MatrixProductOperator
from .state import State, MPSPureState
from .state_fitting import (
    ALSConfig,
    StateFittingApproachLinSolveConfig,
    _build_als_config_handle,
    _build_lin_solve_config_handle,
)
from .work_stream import WorkStream
from ._internal.callbacks import CallbackCoefficient
from .callbacks import Callback
from ._internal import utils
from ._internal.utils import (
    NDArrayType,
    InvalidObjectState,
    check_and_get_batchsize,
    resolve_enum as _resolve_enum,
)
from ._internal.typemaps import ComputeTypeLike, effective_compute_type, resolve_compute_type


_FITTING_SCOPE_KIND_MAP = {
    "full": cudm.StateFittingScopeKind.FITTING_SCOPE_FULL,
    "split": cudm.StateFittingScopeKind.FITTING_SCOPE_SPLIT,
}

_FITTING_APPROACH_KIND_MAP = {
    "linsolve": cudm.StateFittingApproachKind.FITTING_APPROACH_LINSOLVE,
}

__all__ = [
    "full_matrix_product",
    "mpo_product",
    "tensor_product",
    "OperatorTerm",
    "Operator",
    "OperatorAction",
]

ScalarCallbackType = Callable[[Number, Sequence], Union[Number, np.ndarray]]
CoefficientType = Union[
    Number,
    NDArrayType,
    Callback,
    Tuple[Number, Callback],
    Tuple[NDArrayType, Callback]
]
_CoefficientTypeRuntimeCheckable = Union[Number, NDArrayType, Callback, Tuple]


class OperatorTerm:
    """
    Operator term consisting of tensor products of elementary operators.

    An :class:`OperatorTerm` containing a tensor product of elementary operators can be obtained from the free function :func:`tensor_product`. Sums of more than a single product are obtained by in-place (``+=``) or out-of-place addition (``+``) of :class:`OperatorTerm` objects.

    Args:
        dtype: Numeric data type of the underlying elementary operators' data. Defaults to ``None`` and will be inferred from the appended tensor products of elementary operators.

    .. note::
        - Scalar operators, for which no product is appended, require specification of ``dtype`` at construction.
    """

    # override to avoid calling into ndarray dundered methods instead of this classes
    __array_ufunc__ = None

    def __init__(self, dtype: Optional[str] = None):
        """
        Initialize an operator term consisting of tensor products of elementary operators.
        """
        self.terms = []
        self._term_types = []
        self.modes = []
        self.duals = []
        self._conjugations = []
        self._batch_size = 1
        self._finalizer = weakref.finalize(self, lambda: None)
        self._finalizer.detach()

        self._coefficients: CallbackCoefficient = []
        self._static_coefficients = []
        self._dtype: Optional[str] = dtype  # TODO: check for validity
        self._hilbert_space_dims = None
        self._ptr = None
        self._ctx: "WorkStream" = None
        self._last_compute_event = None
        self._using_ops: set[ElementaryOperator | MatrixOperator | MatrixProductOperator] = set()
        self._upstream_finalizers = collections.OrderedDict()

    def _check_valid_state(self, *args, **kwargs):
        if not self._valid_state:
            raise InvalidObjectState("The operator term cannot be used after resources are freed")

    @property
    def _valid_state(self) -> bool:
        return self._finalizer.alive

    @property
    def hilbert_space_dims(self) -> Tuple[int]:
        """
        Hilbert space dimensions of this `OperatorTerm`.
        """
        return self._hilbert_space_dims

    @property
    def dtype(self) -> str:
        """
        Data type of this :class:`OperatorTerm`.
        """
        return self._dtype

    @property
    @nvmath_utils.precondition(_check_valid_state)
    def _validated_ptr(self):
        return self._ptr

    def append_elementary_product(
        self,
        elem_ops: Iterable[ElementaryOperator],
        modes: Iterable[Sequence[int]],
        duals: Iterable[Sequence[bool]],
        coeff: CoefficientType = complex(1),
        batch_size: int = 1,
    ) -> None:
        """
        Append a product of elementary operators to this operator term.

        Args:
            elem_ops: An iterable of elementary operators.
            modes: An iterable of the mode indices of the elementary operators.
            duals: Dualities of the elementary operators.
            coeff: Coefficient associated with this tensor product of elementary operators.
            batch_size: Batch size associated with this product of elementary operators.
        
        .. note::
            The relation among operators in ``elem_ops`` is matrix multiplication/tensor contraction,
            which is equivalent to tensor product when there are no overlapping modes. 
        """
        coeff = CallbackCoefficient.create(coeff, batch_size)
        conjugations = None
        self._append(elem_ops, modes, conjugations, duals, coeff)

    def append_matrix_product(
        self,
        matrix_ops: Iterable[MatrixOperator],
        conjugations: Iterable[bool],
        duals: Iterable[bool],
        coeff: CoefficientType = complex(1),
        batch_size: int = 1,
    ) -> None:
        """
        Append a product of matrix operators to this operator term.

        Args:
            matrix_ops: An iterable of matrix operators.
            conjugations: An iterable of whether each matrix operator is conjugate-transposed (Hermitian adjoint)
                instead of applied as is.
            duals: Dualities of the matrix operators.
            coeff: Coefficient associated with this tensor product of matrix operators.
            batch_size: Batch size associated with this product of matrix operators.
        
        .. note::
            The relation among operators in ``matrix_ops`` is matrix multiplication. 
        """
        coeff = CallbackCoefficient.create(coeff, batch_size)
        self._append(matrix_ops, None, conjugations, duals, coeff)

    def append_mpo_product(
        self,
        mpo_ops: Iterable[MatrixProductOperator],
        modes: Iterable[Sequence[int]],
        conjugations: Iterable[bool],
        duals: Iterable[Sequence[bool]],
        coeff: CoefficientType = complex(1),
        batch_size: int = 1,
    ) -> None:
        """
        Append a product of matrix product operators (MPOs) to this operator term.

        Args:
            mpo_ops: An iterable of matrix product operators.
            modes: An iterable of mode index sequences, one per MPO, specifying which state modes
                each MPO acts on. The length of each sequence must equal the number of sites in
                the corresponding MPO.
            conjugations: An iterable of whether each MPO is conjugate-transposed (Hermitian adjoint) instead of
                applied as is.
            duals: An iterable of mode duality sequences, one per MPO. Each inner sequence specifies
                whether the action on each mode applies to a ket mode (``False``) or a bra mode (``True``).
                MPO products act only on :class:`MPSPureState` states, which support only ``False``
                (currently not checked, except by shift-invert DMRG, which rejects ``True``).
            coeff: Coefficient associated with this product of MPOs. MPO products are not batched: the coefficient
                must be a scalar or a non-batched callback.
            batch_size: Batch size associated with this product of MPOs, which must be 1.
        """
        coeff = CallbackCoefficient.create(coeff, batch_size)
        self._append(mpo_ops, modes, conjugations, duals, coeff)

    def _append(
        self,
        ops: Iterable[ElementaryOperator] | Iterable[MatrixOperator] | Iterable[MatrixProductOperator],
        modes: Iterable[Sequence[int]] | None,
        conjugations: None | Iterable[bool],
        duals: Iterable[Sequence[bool]] | Iterable[bool],
        coeff: CallbackCoefficient,
    ):
        if self._valid_state:
            raise RuntimeError("Cannot append to OperatorTerm after its instantiate method has been called.")
        ops = list(ops)
        num_ops = len(ops)
        elementary_only = None
        matrix_only = None
        mpo_only = None
        is_scalar_op = True
        # check pureness of operator product early
        for op in ops:
            is_scalar_op = False
            if isinstance(op, ElementaryOperator):
                if matrix_only is not None or mpo_only is not None:
                    raise ValueError("Mixed products between elementary, matrix, and MPO operators are not currently supported.")
                elementary_only = True
            elif isinstance(op, MatrixProductOperator):
                if elementary_only is not None or matrix_only is not None:
                    raise ValueError("Mixed products between elementary, matrix, and MPO operators are not currently supported.")
                mpo_only = True
            elif isinstance(op, MatrixOperator):
                if elementary_only is not None or mpo_only is not None:
                    raise ValueError("Mixed products between elementary, matrix, and MPO operators are not currently supported.")
                matrix_only = True 
        if not is_scalar_op:
            if len(duals) != num_ops:
                raise ValueError(
                    f"len(duals) ({len(duals)}) must equal the number of operands ({num_ops})."
                )
            if conjugations is not None and len(conjugations) != num_ops:
                raise ValueError(
                    f"len(conjugations) ({len(conjugations)}) must equal the number of operands ({num_ops})."
                )
            if modes is not None:
                if len(modes) != num_ops:
                    raise ValueError(
                        f"len(modes) ({len(modes)}) must equal the number of operands ({num_ops})."
                    )

        self._check_dtype(ops)
        if is_scalar_op:
            product_of = ElementaryOperator
            modes = []
            duals = []
            conjugations = []
            elementary_only = True
        elif elementary_only:
            product_of = ElementaryOperator
            if modes is None:
                raise ValueError("Modes must be provided for elementary operator products.")
            # check shapes
            for operand, operand_modes in zip(ops, modes):
                _shape = operand.shape
                assert len(_shape) % 2 == 0 and len(_shape) // 2 == len(operand_modes)
        elif matrix_only:
            product_of = MatrixOperator
        elif mpo_only:
            product_of = MatrixProductOperator
            # check mode counts match number of sites
            for operand, operand_modes in zip(ops, modes):
                if len(operand_modes) != operand.num_sites:
                    raise ValueError(
                        f"Number of modes ({len(operand_modes)}) does not match number of sites ({operand.num_sites}) of the MatrixProductOperator."
                    )
        # check batch sizes
        _batch_size = self._batch_size
        for operand in ops:
            _batch_size = check_and_get_batchsize(_batch_size, operand.batch_size)
        _batch_size = check_and_get_batchsize(_batch_size, coeff.batch_size)
        self._batch_size = check_and_get_batchsize(_batch_size, self._batch_size)
        # all checks passed, start inplace modification
        self.terms.append(ops)
        self.duals.append(duals)
        if elementary_only:
            self.modes.append(modes)
            self._conjugations.append(
                [
                    None,
                ]
                * len(ops)
            )
        if matrix_only:
            self.modes.append(
                [
                    None,
                ]
                * len(ops)
            )
            self._conjugations.append(conjugations)
        if mpo_only:
            self.modes.append(modes)
            self._conjugations.append(conjugations)
        self._coefficients.append(coeff)
        self._term_types.append(product_of)

    def _check_dtype(self, operands):
        """
        Checks that the operands to be appended to self.term are of the same dtype, and that the latter is the same dtype as self._dtype .
        If self._dtype has not been set yet, this method will set it (unless empty operands are passed)
        """
        # handle case of empty operator
        if len(operands) == 0:
            if self._dtype is None:
                raise TypeError("OperatorTerms consisting of scalar terms need to specify a data type.")
            return
        # check consistency of operands dtypes
        dtypes = {op.dtype for op in operands}
        dtype = dtypes.pop()

        if len(dtypes) != 0:
            raise TypeError(
                "The provided operands have more than one data type, which is not supported. Please cast to same data type."
            )

        # check consistency of operands dtypes with this instances dtype
        if self._dtype is None:
            self._dtype = dtype
        elif dtype is not None:
            if self._dtype != dtype:
                raise TypeError(
                    "The provided operands are required to have the same data type as this OperatorTerm instance."
                )

    def _append_matrix_product(
        self,
        matrix_ops: Sequence[MatrixOperator],
        conjugations: Sequence[bool],
        duals: Sequence[bool],
        coeff: CallbackCoefficient,
        hilbert_space_dims: Optional[Sequence[int]] = None,  # allows checking against hilbert space dim of upstream user
    ):
        ptrs = []
        batch_size = coeff.batch_size

        with nvmath_utils.device_ctx(self._ctx.device_id):
            for matrix_op in matrix_ops:
                matrix_op._maybe_instantiate(self._ctx)
                assert matrix_op.data.flags["F_CONTIGUOUS"]
                _batch_size = check_and_get_batchsize(matrix_op.batch_size, batch_size)
                _ = check_and_get_batchsize(self._batch_size, _batch_size)

                if hilbert_space_dims is not None:
                    if not all(
                        map(
                            lambda item: item[0] == item[1],
                            zip(hilbert_space_dims, matrix_op.hilbert_space_dims),
                        )
                    ):
                        raise RuntimeError(
                            "Hilbert space dimensions of matrix operators in product are inconsistent with Hilbert space dimensions of an Operator which contains this OperatorTerm, {self}."
                        )
                self._using_ops.add(matrix_op)
                utils.register_with(self, matrix_op, self._ctx.logger)
                ptrs.append(matrix_op._validated_ptr)
            if batch_size > 1:
                cudm.operator_term_append_matrix_product_batch(
                    self._ctx._handle._validated_ptr,
                    self._ptr,
                    len(matrix_ops),
                    ptrs,
                    conjugations,
                    duals,
                    batch_size,
                    coeff.static_coeff_ptr,
                    coeff.dynamic_coeff_ptr,
                    coeff.wrapper,
                    coeff.gradient_wrapper,
                )
            else:
                cudm.operator_term_append_matrix_product(
                    self._ctx._handle._validated_ptr,
                    self._ptr,
                    len(matrix_ops),
                    ptrs,
                    conjugations,
                    duals,
                    coeff.static_coeff,
                    coeff.wrapper,
                    coeff.gradient_wrapper,
                )

    def _append_elementary_product(
        self,
        elem_ops: Sequence[ElementaryOperator],
        modes: Sequence[int],
        duals: Sequence[bool],
        coeff: CallbackCoefficient,
    ):
        """
        Appends `term`, i.e. product of ElementaryOperator to C-API counterpart of this OperatorTerm.
        Before appending, the creation of the C-API counterpart for any ElementaryOperator in `term` is triggered if necessary.
        """
        ptrs = []
        flattened_modes = []
        flattened_duals = []
        batch_size = coeff.batch_size
        with nvmath_utils.device_ctx(self._ctx.device_id):
            for elem_op, _modes, _duals in zip(elem_ops, modes, duals):
                elem_op._maybe_instantiate(self._ctx)
                _batch_size = check_and_get_batchsize(elem_op.batch_size, batch_size)
                _ = check_and_get_batchsize(self._batch_size, _batch_size)
                assert elem_op.data.flags["F_CONTIGUOUS"]
                self._using_ops.add(elem_op)
                utils.register_with(self, elem_op, self._ctx.logger)
                ptrs.append(elem_op._validated_ptr)
                flattened_modes.extend(_modes)
                flattened_duals.extend(map(lambda i: int(i), _duals))
            if batch_size > 1:
                cudm.operator_term_append_elementary_product_batch(
                    self._ctx._handle._validated_ptr,
                    self._ptr,
                    len(elem_ops),
                    ptrs,
                    flattened_modes,
                    flattened_duals,
                    batch_size,
                    coeff.static_coeff_ptr,
                    coeff.dynamic_coeff_ptr,
                    coeff.wrapper,
                    coeff.gradient_wrapper,
                )
            if batch_size == 1:
                cudm.operator_term_append_elementary_product(
                    self._ctx._handle._validated_ptr,
                    self._ptr,
                    len(elem_ops),
                    ptrs,
                    flattened_modes,
                    flattened_duals,
                    coeff.static_coeff,
                    coeff.wrapper,
                    coeff.gradient_wrapper,
                )

    def _append_mpo_product(
        self,
        mpo_ops: Sequence[MatrixProductOperator],
        modes: Sequence[Sequence[int]],
        conjugations: Sequence[bool],
        duals: Sequence[Sequence[bool]],
        coeff: CallbackCoefficient,
        hilbert_space_dims: Optional[Sequence[int]] = None,
    ):
        """
        Appends an MPO product to C-API counterpart of this OperatorTerm.
        Before appending, the creation of the C-API counterpart for any MatrixProductOperator is triggered if necessary.
        """
        ptrs = []
        flattened_modes = []
        flattened_duals = []

        with nvmath_utils.device_ctx(self._ctx.device_id):
            for mpo_op, _modes, _duals in zip(mpo_ops, modes, duals):
                mpo_op._maybe_instantiate(self._ctx)
                if hilbert_space_dims is not None:
                    if not all(
                        hilbert_space_dims[m] == mpo_op.hilbert_space_dims[j]
                        for j, m in enumerate(_modes)
                    ):
                        raise RuntimeError(
                            "Hilbert space dimensions of MPO operators in product are inconsistent with Hilbert space dimensions of an Operator which contains this OperatorTerm."
                        )
                self._using_ops.add(mpo_op)
                utils.register_with(self, mpo_op, self._ctx.logger)
                ptrs.append(mpo_op._validated_ptr)
                flattened_modes.extend(_modes)
                flattened_duals.extend(map(lambda i: int(i), _duals))
            cudm.operator_term_append_mpo_product(
                self._ctx._handle._validated_ptr,
                self._ptr,
                len(mpo_ops),
                ptrs,
                conjugations,
                flattened_modes,
                flattened_duals,
                coeff.static_coeff,
                coeff.wrapper,
                coeff.gradient_wrapper,
            )

    def _maybe_instantiate(self, ctx: "WorkStream", hilbert_space_dims: Tuple[int]) -> None:
        """
        Create C-API equivalent of this instance (and potentially of its downstream dependencies) and store pointer as attribute.

        Args:
            ctx: WorkStream
                Library context, workspace, stream and other configuration information.
            hilbert_space_dims: Tuple[int]
                The local hilbert space dimensions as an iterable.
            stream: Optional[int]
                The stream to use for moving tensor storage from host to device,
                which is potentially triggered in downstream dependencies.
        """
        if not self._valid_state:
            self._ctx = ctx
            self._hilbert_space_dims = tuple(hilbert_space_dims)
            num_space_modes = len(hilbert_space_dims)
            if self._dtype is None:
                raise RuntimeError("Cannot use an OperatorTerm with unspecified datatype.")
            self._ptr = cudm.create_operator_term(self._ctx._handle._validated_ptr, num_space_modes, self.hilbert_space_dims)
            self._finalizer = weakref.finalize(
                self,
                utils.generic_finalizer,
                self._ctx.logger,
                self._upstream_finalizers,
                (cudm.destroy_operator_term, self._ptr),
                msg=f"Destroying OperatorTerm instance {self}, ptr: {self._ptr}",
            )
            utils.register_with(self, self._ctx, self._ctx.logger)
            for term, term_type, modes, conjugations, duals, coeff in zip(
                self.terms,
                self._term_types,
                self.modes,
                self._conjugations,
                self.duals,
                self._coefficients,
            ):
                if term_type == ElementaryOperator:
                    self._append_elementary_product(term, modes, duals, coeff)
                elif term_type == MatrixOperator:
                    self._append_matrix_product(term, conjugations, duals, coeff, hilbert_space_dims)
                elif term_type == MatrixProductOperator:
                    self._append_mpo_product(term, modes, conjugations, duals, coeff, hilbert_space_dims)

        else:
            try:
                assert self._ctx == ctx
            except AssertionError as e:
                raise ValueError(
                    "Using an object with a different WorkStream than it was originally used with is not supported."
                ) from e
            try:
                assert self._hilbert_space_dims == tuple(hilbert_space_dims)
            except AssertionError as e:
                raise ValueError(
                    "Using an object from an object with different Hilbert space dimensions is not supported."
                ) from e

    def __add__(self, other: "OperatorTerm") -> "OperatorTerm":
        """
        Return a new :class:`OperatorTerm` equal to the sum of this :class:`OperatorTerm` and another :class:`OperatorTerm`.
        """
        if not isinstance(other, OperatorTerm):
            raise TypeError(f"Cannot add {type(other)} to OperatorTerm. OperatorTerm only supports addition of OperatorTerm.")
        if self._dtype is None or self._dtype != other.dtype:
            raise TypeError(f"Cannot add OperatorTerm of datatype {self._dtype}  and datatype {other._dtype}.")
        new_terms = [*self.terms, *other.terms]
        new_modes = [*self.modes, *other.modes]
        new_duals = [*self.duals, *other.duals]
        new_conjugations = [*self._conjugations, *other._conjugations]
        new_coefficients = [*self._coefficients, *other._coefficients]
        new_opterm = OperatorTerm(dtype=self._dtype)
        # append method will raise error if dtypes are not compatible
        for term, modes, conjugations, duals, coeff in zip(new_terms, new_modes, new_conjugations, new_duals, new_coefficients):
            new_opterm._append(term, modes, conjugations, duals, coeff)
        return new_opterm

    def __iadd__(self, other: "OperatorTerm") -> "OperatorTerm":
        """
        Inplace add another :class:`OperatorTerm` into this :class:`OperatorTerm`.
        """
        if self._valid_state:
            raise RuntimeError(
                "Cannot in-place add to this OperatorTerm after either\n\
                               a) a prepare or compute method has been executed on an Operator depending on this instance, or\n\
                               b) an OperatorAction has been created that depends on an Operator that depends on this instance."
            )
        if not isinstance(other, OperatorTerm):
            raise TypeError(
                f"Cannot in-place add {type(other)} to OperatorTerm. OperatorTerm only supports in-place addition of OperatorTerm."
            )
        if self._dtype is None and other._dtype is not None:
            self._dtype = other._dtype
        if self._dtype is not None and other._dtype is not None and self._dtype != other._dtype:
            raise TypeError(
                f"Cannot in-place add OperatorTerm of dtype {other._dtype} into OperatorTerm of dtype {self._dtype}."
            )
        for term, modes, conjugations, duals, coeff in zip(
            other.terms, other.modes, other._conjugations, other.duals, other._coefficients
        ):
            self._append(term, modes, conjugations, duals, coeff)
        return self

    def __mul__(self, other: CoefficientType | "OperatorTerm") -> "OperatorTerm":
        """
        Multiply this :class:`OperatorTerm` with another OperatorTerm or with a coefficient.
        Note that multiplication by a Callable that outputs a batched coefficient vector requires all static coefficients to have the the same `batch_size` as the output of the callable.
        """
        if isinstance(other, _CoefficientTypeRuntimeCheckable):
            other_coeff = CallbackCoefficient.create(other)
            new_opterm = OperatorTerm(dtype=self._dtype)
            for term, modes, conjugations, duals, coeff in zip(
                self.terms, self.modes, self._conjugations, self.duals, self._coefficients
            ):
                # what about batch size passed to callback_helper here?
                new_opterm._append(term, modes, conjugations, duals, other_coeff * coeff)
        elif isinstance(other, OperatorTerm):
            if other.dtype is not None:
                if self._dtype is None:
                    dtype = other.dtype
                elif self._dtype != other.dtype:
                    raise ValueError(
                        f"Data types of OperatorTerms to be multiplied, {self.dtype} and {other.dtype}, do not match."
                    )
                else:
                    dtype = self._dtype
            else:
                dtype = self._dtype
            new_opterm = OperatorTerm(dtype=dtype)
            for term_l, modes_l, conjugations_l, duals_l, coeff_l in zip(
                self.terms, self.modes, self._conjugations, self.duals, self._coefficients
            ):
                for term_r, modes_r, conjugations_r, duals_r, coeff_r in zip(
                    other.terms, other.modes, other._conjugations, other.duals, other._coefficients
                ):
                    new_terms = [*term_l, *term_r]
                    new_modes = [*modes_l, *modes_r]
                    new_conjugations = [*conjugations_l, *conjugations_r]
                    new_duals = [*duals_l, *duals_r]
                    new_opterm._append(new_terms, new_modes, new_conjugations, new_duals, coeff_l * coeff_r)
        else:
            raise TypeError(
                f"Cannot multiply OperatorTerm by {type(other)}. OperatorTerm only supports multiplication by CoefficientType or OperatorTerm."
            )
        return new_opterm

    def __rmul__(self, other: CoefficientType | "OperatorTerm") -> "OperatorTerm":
        """
        Multiply this :class:`OperatorTerm` with a number, callable or another :class:`OperatorTerm` on the right.
        """
        return self * other

    def dag(self) -> "OperatorTerm":
        """
        Return a new :class:`OperatorTerm` equal to the conjugate transpose (Hermitian adjoint) of this :class:`OperatorTerm`.

        The coefficients are complex-conjugated. A coefficient given by an out-of-place callback is conjugated by
        wrapping that callback: the new coefficient currently has no gradient callback, so it does not contribute to
        backward differentiation. A coefficient given by an in-place callback raises :class:`RuntimeError`.

        .. warning::
            A error will be raised if the :class:`OperatorTerm` contains tensor products of elementary operators acting on both bra and ket modes at the same time.
        """
        if not all([all(len(set(_dual)) == 1 for _dual in dual) for dual in self.duals[::-1]]):
            raise NotImplementedError(
                "OperatorTerm's `dag` method is only supported if none of its products contains ElementaryOperators acting on both bra and ket modes at the same time."
            )
        new_opterm = OperatorTerm(self._dtype)
        for term, term_type, modes, conjugations, duals, coeff in zip(
            self.terms,
            self._term_types,
            self.modes,
            self._conjugations,
            self.duals,
            self._coefficients,
        ):
            if term_type is ElementaryOperator:
                new_opterm._append(
                    [op.dag() for op in term[::-1]],
                    modes[::-1],
                    conjugations[::-1],
                    duals[::-1],
                    coeff.conjugate(),
                )
            elif term_type is MatrixOperator:
                new_opterm._append(
                    [op for op in term[::-1]],
                    modes[::-1],
                    [not conjugation for conjugation in conjugations[::-1]],
                    duals[::-1],
                    coeff.conjugate(),
                )
            elif term_type is MatrixProductOperator:
                new_opterm._append(
                    [op for op in term[::-1]],
                    modes[::-1],
                    [not conjugation for conjugation in conjugations[::-1]],
                    duals[::-1],
                    coeff.conjugate(),
                )
        return new_opterm

    def dual(self) -> "OperatorTerm":
        """
        Return a new :class:`OperatorTerm` with duality reversed.
        """
        new_opterm = OperatorTerm(self._dtype)
        for term, modes, conjugations, duals, coeff in zip(
            self.terms, self.modes, self._conjugations, self.duals, self._coefficients
        ):
            recursive_logical_not = lambda x: (not x if isinstance(x, bool) else list(map(recursive_logical_not, x)))
            new_opterm._append(
                term[::-1],
                modes[::-1],
                conjugations[::-1],
                recursive_logical_not(duals[::-1]),
                coeff,
            )
        return new_opterm

    def _sync(self):
        if self._last_compute_event is not None:
            self._last_compute_event.synchronize()
            self._last_compute_event = None


class Operator:
    """
    Operator(hilbert_space_dims, *terms)

    Operator representing a collection of :class:`OperatorTerm` objects.

    The action of an :class:`Operator` maps a ``State`` to another ``State``.
    An :class:`Operator` acts on an instance of ``State`` through its :meth:`compute_action` method (and its expectation
    value is computed by :meth:`compute_expectation`) after its :meth:`prepare_action` (or :meth:`prepare_expectation`)
    method has been called once.

    Args:
        hilbert_space_dims: Hilbert space dimensions of the physical system.
        terms: A sequence of tuples specifying each term.
            Each tuple can consist of a single element (:class:`OperatorTerm`), two elements (:class:`OperatorTerm` and coefficient),
            three elements (:class:`OperatorTerm`, coefficient and duality) or four elements (:class:`OperatorTerm`, coefficient, duality and batch size).
            If less than four elements are given, the remaining ones will be set to their default values (``coefficient=1``, ``duality=False``, ``batch_size=1``).
    """

    # override to avoid calling into ndarray dundered methods instead of this classes
    __array_ufunc__ = None

    def __init__(
        self,
        hilbert_space_dims: Sequence[int],
        *terms: Tuple[OperatorTerm]
        | Tuple[OperatorTerm, CoefficientType]
        | Tuple[OperatorTerm, CoefficientType, bool]
        | Tuple[OperatorTerm, CoefficientType, bool, int],
    ) -> None:
        """
        Initialize an operator representing a collection of :class:`OperatorTerm` objects.
        """
        self._finalizer = weakref.finalize(self, lambda: None)
        self._finalizer.detach()
        self._using_terms: Set[OperatorTerm] = set()
        self._using_ops: Set[ElementaryOperator | MatrixOperator | MatrixProductOperator] = set()
        self._ctx = None

        self._hilbert_space_dims: Tuple[int] = tuple(hilbert_space_dims)
        self._batch_size: int = 1
        self._prepared_compute_batch_size: Optional[int] = None
        self._prepared_expectation_batch_size: Optional[int] = None
        self._prepared_gradient_batch_size: Optional[int] = None


        self._dtype = None  # str
        self.terms: List[OperatorTerm] = []
        self._coefficients: List[CallbackCoefficient] = []
        self.dualities: List[bool] = []

        self._ptr = None
        self._expectation_ptr = None
        self._work_size = None
        self._expectation_work_size = None
        self._last_compute_event = None

        self._current_expectation_compute_type = None
        self._current_action_compute_type = None
        self._current_action_gradient_compute_type = None
        self._requested_action_gradient_compute_type = None  # None: follows the compute type of the action

        self._upstream_finalizers = collections.OrderedDict()

        self._gradient_dir = cudm.DifferentiationDir.BACKWARD
        self._gradient_dir_str = "backward"

        for term in terms:
            self.append(*term)

    def _check_valid_state(self, *args, **kwargs):
        """ """
        if not self._valid_state:
            raise InvalidObjectState("The operator cannot be used after resources have been freed!")

    @property
    def _valid_state(self):
        return self._finalizer.alive

    @property
    def dtype(self):
        """
        Data type of this :class:`Operator`.
        """
        return self._dtype

    @property
    def hilbert_space_dims(self):
        """
        Hilbert space dimension of this :class:`Operator`.
        """
        return self._hilbert_space_dims

    @property
    @nvmath_utils.precondition(_check_valid_state)
    def _validated_ptr(self):
        """
        The pointer to this instance's C-API counterpart.
        """
        return self._ptr

    @property
    @nvmath_utils.precondition(_check_valid_state)
    def _validated_expectation_ptr(self):
        """
        The pointer to this instance's C-API counterpart.
        """
        return self._expectation_ptr

    def _sync(self):
        if self._last_compute_event is not None:
            self._last_compute_event.synchronize()
            self._last_compute_event = None

    def append(
        self,
        term: OperatorTerm,
        coeff: CoefficientType = 1.0,
        duality: bool = False,
        batch_size: Optional[int] = 1,
    ) -> None:
        """
        Append an :class:`OperatorTerm` to this :class:`Operator`.

        Args:
            term: The :class:`OperatorTerm` to be appended.
            coeff: The coefficient associated with this :class:`OperatorTerm`.
            duality: If ``True``, the duality of every operator in ``term`` is flipped: operators specified to act on
                ket modes act on bra modes, and vice versa. Defaults to ``False`` (the dualities as specified in
                ``term``).
            batch_size: Batch size associated with the operator term.
        """
        coeff = CallbackCoefficient.create(coeff, batch_size)
        self._append(term, coeff, duality)

    def _append(
        self,
        term: OperatorTerm,
        coeff: CallbackCoefficient,
        duality: bool = False,
    ) -> None:
        """
        Appends an OperatorTerm to this Operator.

        Args:
            term: OperatorTerm
                The OperatorTerm to be appended.
            coeff: Union[Number, Callable, CallbackCoefficient]
                The coefficient associated with this term.
                A static coefficient is provided as a number.
                A dynamic coefficient is provided as a callable with signature (t,args: Tuple) -> Number.
            duality: Optional[bool]
                Specifies whether the tensor operators in ``term`` are applied on ket or bra modes
                as specified for its constituents (False) or the opposite (True).
        """
        if self._valid_state:
            raise RuntimeError(
                "Cannot inplace add to this Operator after either\n\
                               a) its prepare or compute method has been called or\n\
                               b) an OperatorAction has been created that depends on this Operator."
            )
        else:
            if term.dtype is not None:
                if self._dtype is None:
                    self._dtype = term.dtype
                elif self._dtype != term.dtype:
                    raise ValueError(
                        "Data type of OperatorTerm to be appended to Operator does not match data type of Operator."
                    )
            elif self._dtype is None:
                raise ValueError("Cannot append OperatorTerm without definite datatype to Operator without definite datatype.")
            self._batch_size = check_and_get_batchsize(self._batch_size, coeff.batch_size)
            self._batch_size = check_and_get_batchsize(self._batch_size, term._batch_size)
            self.terms.append(term)
            self._coefficients.append(coeff)
            self.dualities.append(duality)

    def _append_internal(self, term: OperatorTerm, coeff: CallbackCoefficient, dual: bool):
        """
        Appends `term` to C-API counterpart.
        If OperatorTerm instances in self.terms are not instantiated,
        this method will instantiate them.
        """
        if not isinstance(term, OperatorTerm):
            raise TypeError("Can only append instances of OperatorTerm to Operator.")
        # side effect on entries of self.terms
        term._maybe_instantiate(self._ctx, self.hilbert_space_dims)
        utils.register_with(self, term, self._ctx.logger)
        self._using_terms.add(term)
        self._using_ops = self._using_ops.union(term._using_ops)
        if coeff.batch_size > 1:
            cudm.operator_append_term_batch(
                self._ctx._handle._validated_ptr,
                self._ptr,
                term._validated_ptr,
                int(dual),
                coeff.batch_size,
                coeff.static_coeff_ptr,
                coeff.dynamic_coeff_ptr,
                coeff.wrapper,
                coeff.gradient_wrapper,
            )
        else:
            cudm.operator_append_term(
                self._ctx._handle._validated_ptr,
                self._ptr,
                term._validated_ptr,
                int(dual),
                coeff.static_coeff,
                coeff.wrapper,
                coeff.gradient_wrapper,
            )

    def _maybe_instantiate(self, ctx: "WorkStream") -> None:
        """
        Creates the C-API counterpart of this instance, stores its pointer as attribute and appends the terms in
        self.terms to this instance's C-API counterpart, triggering the terms' instantiations if they haven't been
        instantiated yet.

        Args:
            ctx: WorkStream
                Library context, workspace, stream and other configuration information.
        """
        if self._valid_state:
            if self._ctx != ctx:
                raise ValueError(
                    "Operator objects can only be used with a single WorkStream, and this instance was originally used with another WorkStream (either directly or via an OperatorAction). Switching WorkStream is not supported."
                )
        else:
            self._ctx = ctx

            try:
                assert self.dtype is not None
            except AssertionError as e:
                raise RuntimeError(
                    "Operator must have a definite data type before indirect usage through OperatorAction or calls to its prepare or compute methods."
                ) from e

            self._ptr = cudm.create_operator(
                self._ctx._handle._validated_ptr,
                len(self.hilbert_space_dims),
                self.hilbert_space_dims,
            )

            self._expectation_ptr = cudm.create_expectation(self._ctx._handle._validated_ptr, self._ptr)

            self._finalizer = weakref.finalize(
                self,
                utils.generic_finalizer,
                self._ctx.logger,
                self._upstream_finalizers,
                (cudm.destroy_expectation, self._expectation_ptr),
                (cudm.destroy_operator, self._ptr),
                msg=f"Destroying Operator instance {self}, ptr: {self._ptr}",
            )
            utils.register_with(self, self._ctx, self._ctx.logger)

            for term, coeff, dual in zip(self.terms, self._coefficients, self.dualities):
                self._append_internal(term, coeff, dual)

    def dual(self) -> "Operator":
        """
        Return a shallow copy of this :class:`Operator` with flipped duality for each term.
        """
        dual_op = Operator(self._hilbert_space_dims)
        for args in zip(self.terms, self._coefficients, [not (duality) for duality in self.dualities]):
            dual_op._append(*args)
        return dual_op

    def prepare_action(
        self,
        ctx: "WorkStream",
        state: "State",
        state_out: Optional["State"] = None,
        compute_type: Optional[ComputeTypeLike] = None,
    ) -> None:
        """
        Prepare the action of this :class:`Operator` on an input state and accumulate into the output state.

        Args:
            ctx: Library context, which contains workspace, stream and other configuration information.
            state: The input quantum state to which the :class:`Operator` is to be applied.
            state_out: The output quantum state to which the action is to be accumulated. Defaults to ``state``.
            compute_type: The compute type to be used by the computation: a data type name (``"float32"``,
                ``"float64"``, ``"complex64"``, ``"complex128"``) for its default compute type, or a
                :class:`cuquantum.bindings.cudensitymat.ComputeType` enumerator (or the :class:`cuquantum.ComputeType`
                enumerator of the same name; its integer compute types are not supported).
                ``None`` or ``cuquantum.ComputeType.COMPUTE_DEFAULT`` (default) select the default compute type of the
                data type of this :class:`Operator`. The tensor
                contractions of the action on dense states honor the compute type where they support it for the data
                type on the GPU; otherwise, and for contractions of tensors of different data types, they use the
                default compute type of the data type. The implicit preparations of :meth:`compute_action` (and, by
                default, of :meth:`compute_action_gradient_backward`) reuse the compute type of the last call of
                this method, for any kind of states.
        """
        # The compute type is validated before any state change
        compute_type = effective_compute_type(compute_type, self.dtype)
        resolved_compute_type = resolve_compute_type(compute_type, self.dtype)

        if not self._valid_state:
            self._maybe_instantiate(ctx)
        else:
            if self._ctx != ctx:
                raise ValueError(
                    "Operator objects can only be used with a single WorkStream, and this instance was originally used with another WorkStream. Switching WorkStream is not supported."
                )

        if self.hilbert_space_dims != state.hilbert_space_dims:
            raise ValueError(
                f"Hilbert space dimensions of Operator, {self.hilbert_space_dims}, and input State, {state.hilbert_space_dims}, instances are not matching."
            )
        if state_out is not None and self.hilbert_space_dims != state_out.hilbert_space_dims:
            raise ValueError(
                f"Hilbert space dimensions of Operator, {self.hilbert_space_dims}, and output State, {state.hilbert_space_dims}, instances are not matching."
            )
        self._prepared_compute_batch_size = check_and_get_batchsize(self._batch_size, state.batch_size)


        cudm.operator_prepare_action(
            self._ctx._handle._validated_ptr,
            self._ptr,
            state._validated_ptr,
            state_out._validated_ptr if state_out else state._validated_ptr,
            resolved_compute_type,
            self._ctx._memory_limit,
            self._ctx._validated_ptr,
            0,
        )
        self._current_action_compute_type = compute_type  # recorded after a successful preparation
        self._expectation_work_size = None
        self._work_size, _ = self._ctx._update_required_size_upper_bound()
    
    def prepare_action_gradient_backward(
        self,
        ctx: "WorkStream",
        state_in: "State",
        state_out_adj: Optional["State"] = None,
        compute_type: Optional[ComputeTypeLike] = None,
    ) -> None:
        """
        Prepare the evaluation of the operator action gradient of this :class:`Operator`.

        Args:
            ctx: Library context, which contains workspace, stream and other configuration information.
            state_in: The input quantum state to which the :class:`Operator` is to be applied.
            state_out_adj: The output quantum state adjoint with respect to which the gradient is evaluated. Defaults to ``state_in``.
            compute_type: The compute type to be used by the computation (see :meth:`prepare_action`), which must be
                the compute type the action of this :class:`Operator` was prepared with for states of this kind.
                ``None`` or ``COMPUTE_DEFAULT`` (default) select the compute type of the last preparation of the action
                of this :class:`Operator` (also by the implicit re-preparations of
                :meth:`compute_action_gradient_backward`, which thus follow later changes of the compute type of the
                action), otherwise the default compute type of the data type.
                An explicitly requested compute type is reused by the implicit re-preparations of
                :meth:`compute_action_gradient_backward`; it raises ``cuDensityMatError`` when it no longer matches the
                compute type of the action. Since the compute type of the action is tracked per :class:`Operator`,
                prepare the gradient explicitly when the action is prepared on states of different kinds with
                different compute types.
        """
        # The backward differentiation is prepared on the plan of the operator action, hence with its compute type
        # (validated before any state change)
        default_compute_type = (
            self._current_action_compute_type if self._current_action_compute_type is not None else self.dtype
        )
        current_compute_type = effective_compute_type(compute_type, default_compute_type)
        resolved_compute_type = resolve_compute_type(current_compute_type, self.dtype)

        if not self._valid_state:
            self._maybe_instantiate(ctx)
        else:
            if self._ctx != ctx:
                raise ValueError(
                    "Operator objects can only be used with a single WorkStream, and this instance was originally used with another WorkStream. Switching WorkStream is not supported."
                )

        if self.hilbert_space_dims != state_in.hilbert_space_dims:
            raise ValueError(
                f"Hilbert space dimensions of Operator, {self.hilbert_space_dims}, and input state, {state_in.hilbert_space_dims}, instances are not matching."
            )
        if state_out_adj is not None and self.hilbert_space_dims != state_out_adj.hilbert_space_dims:
            raise ValueError(
                f"Hilbert space dimensions of Operator, {self.hilbert_space_dims}, and output state adjoint, {state_out_adj.hilbert_space_dims}, instances are not matching."
            )

        self._prepared_gradient_batch_size = check_and_get_batchsize(self._batch_size, state_in.batch_size)
        if state_out_adj is not None:
            self._prepared_gradient_batch_size = check_and_get_batchsize(self._batch_size, state_out_adj.batch_size)

        if self._gradient_dir == cudm.DifferentiationDir.BACKWARD:
            cudm.operator_prepare_action_backward_diff(
                self._ctx._handle._validated_ptr,
                self._ptr,
                state_in._validated_ptr, # input state
                state_out_adj._validated_ptr if state_out_adj else state_in._validated_ptr, # adjoint of output state
                resolved_compute_type,
                self._ctx._memory_limit,
                self._ctx._validated_ptr,
                0,
            )
        else:
            raise NotImplementedError(f"Gradient direction {self._gradient_dir_str} not currently supported.")
        # Recorded after a successful preparation (a rejected request does not stick to later computations)
        self._requested_action_gradient_compute_type = compute_type
        self._current_action_gradient_compute_type = current_compute_type
        self._expectation_work_size = None
        self._work_size, _ = self._ctx._update_required_size_upper_bound()

    def prepare_expectation(
        self,
        ctx: "WorkStream",
        state: "State",
        compute_type: Optional[ComputeTypeLike] = None,
    ) -> None:
        """
        Prepare the computation of an expectation value of this :class:`Operator` on a state.

        Args:
            ctx: Library context, which contains workspace, stream and other configuration information.
            state: The quantum state on which the expectation value is evaluated.
            compute_type: The compute type to be used by the computation: a data type name (``"float32"``,
                ``"float64"``, ``"complex64"``, ``"complex128"``) for its default compute type, or a
                :class:`cuquantum.bindings.cudensitymat.ComputeType` enumerator (or the :class:`cuquantum.ComputeType`
                enumerator of the same name; its integer compute types are not supported).
                ``None`` or ``cuquantum.ComputeType.COMPUTE_DEFAULT`` (default) select the default compute type of the
                data type of this :class:`Operator`. The tensor
                contractions of the action on dense states honor the compute type where they support it for the data
                type on the GPU; otherwise, and for contractions of tensors of different data types, they use the
                default compute type of the data type. The implicit preparations of :meth:`compute_expectation`
                reuse the compute type of the last call of this method, for any kind of states.
        """
        # The compute type is validated before any state change
        compute_type = effective_compute_type(compute_type, self.dtype)
        resolved_compute_type = resolve_compute_type(compute_type, self.dtype)

        if not self._valid_state:
            self._maybe_instantiate(ctx)
        else:
            if self._ctx != ctx:
                raise ValueError(
                    "Operator objects can only be used with a single WorkStream, and this instance was originally used with another WorkStream. Switching WorkStream is not supported."
                )

        if self.hilbert_space_dims != state.hilbert_space_dims:
            raise ValueError(
                f"Hilbert space dimensions of Operator, {self.hilbert_space_dims}, and State, {state.hilbert_space_dims}, instances are not matching."
            )

        self._prepared_expectation_batch_size = check_and_get_batchsize(self._batch_size, state.batch_size)


        cudm.expectation_prepare(
            self._ctx._handle._validated_ptr,
            self._expectation_ptr,
            state._validated_ptr,
            resolved_compute_type,
            self._ctx._memory_limit,
            self._ctx._validated_ptr,
            0,
        )
        self._current_expectation_compute_type = compute_type  # recorded after a successful preparation
        self._work_size = None
        self._expectation_work_size, _ = self._ctx._update_required_size_upper_bound()
        return

    # we don't want to precondition here to avoid hard to parse error message, instead a check for self._ctx is done inside the function body
    # @nvmath_utils.precondition(_check_valid_state)
    def compute_action(
        self,
        t: float,
        params: NDArrayType | Sequence[float] | None,
        state_in: "State",
        state_out: "State",
    ) -> None:
        """
        Compute the action of this :class:`Operator` on an input state and accumulate into the output state.

        Supported states are dense pure and dense mixed states (batched or not, single-process or distributed);
        :class:`MPSPureState` states and operators containing MPO products are not supported (use
        :class:`OperatorAction` with ``scope="split"`` for matrix product states).

        Args:
            t: Time argument to be passed to all callback functions.
            params: Additional arguments to be passed to all callback functions: ``None``, a sequence of floats
                (non-batched), or a 2-dimensional ``float64`` array of shape ``(num_params, batch_size)``, the last
                dimension of which is the batch size (arrays of other dimensions raise :class:`ValueError`).
                To avoid copy of the argument array, it can be passed as a fortran-contiguous cp.ndarray.
            state_in: The input quantum state to which the :class:`Operator` is to be applied.
            state_out: The output quantum state to which the action is to be accumulated. It is required and must be
                a different quantum state than ``state_in`` (this is not checked).
        """
        # lack of preceding prepare_action call
        if self._ctx is None:
            raise RuntimeError(
                "This instance has not been used with a WorkStream, please call its ``prepare_expectation`` or ``_prepare_action`` method once before calls to this method."
            )
        _ = self._validated_ptr  # just check the instance hasn't been finalized yet
        if self._ctx != state_in._ctx:
            raise ValueError("This Operator's WorkStream and the WorkStream of State on which to compute action do not match.")
        if self._ctx != state_out._ctx:
            raise ValueError(
                "This Operator's WorkStream and the WorkStream of State in which to accumulate action do not match."
            )
        self.prepare_action(self._ctx, state_in, state_out, self._current_action_compute_type)
        # unnecessary due to prepare call in each compute call, but keep in case we decide to only prepare here if required
        if not self._prepared_compute_batch_size == check_and_get_batchsize(self._batch_size, state_in.batch_size):
            raise ValueError("This Operator's prepared batchsize does not match the input state's batchsize.")
        if not self._prepared_compute_batch_size == check_and_get_batchsize(self._batch_size, state_out.batch_size):
            raise ValueError("This Operator's prepared batchsize does not match the output state's batchsize.")

        self._ctx._maybe_allocate()

        with nvmath_utils.device_ctx(self._ctx.device_id), utils.cuda_call_ctx(self._ctx) as (
            self._last_compute_event,
            elapsed,
        ):

            params, num_params, batch_size = _handle_callback_params(params, self._batch_size)
            params_ptr = wrap_operand(params).data_ptr

            # update last event in participating elementary/general operators to ensure proper stream synchronization and shutdown order
            self._ctx._last_compute_event = self._last_compute_event
            state_in._last_compute_event = self._last_compute_event
            state_out._last_compute_event = self._last_compute_event
            self._update_last_compute_event_downstream()

            _ = check_and_get_batchsize(self._batch_size, batch_size)
            cudm.operator_compute_action(
                self._ctx._handle._validated_ptr,
                self._validated_ptr,
                t,
                self._batch_size,
                num_params,
                params_ptr,
                state_in._validated_ptr,
                state_out._validated_ptr,
                self._ctx._validated_ptr,
                self._ctx._stream_holder.ptr,
            )

    def compute_action_gradient_backward(
        self,
        t: float,
        params: NDArrayType | Sequence[float],
        state_in: "State",
        state_out_adj: "State",
        state_in_adj: "State",
    ) -> cp.ndarray:
        """
        Compute the action gradient of this :class:`Operator` through backward differentiation.
        The input to the backward pass is the output state adjoint ``state_out_adj``, and this call accumulates the
        result of the backward pass into ``state_in_adj``.

        Args:
            t: Time argument to be passed to all callback functions.
            params: Additional arguments to be passed to all callback functions: ``None``, a sequence of floats
                (non-batched), or a 2-dimensional ``float64`` array of shape ``(num_params, batch_size)``, the last
                dimension of which is the batch size (arrays of other dimensions raise :class:`ValueError`).
                To avoid copy of the argument array, it can be passed as a fortran-contiguous cp.ndarray.
            state_in: The input quantum state to which the :class:`Operator` is to be applied.
            state_out_adj: The adjoint of the output quantum state.
            state_in_adj: The adjoint of the input quantum state, into which the result of the backward pass is
                accumulated (it is not overwritten). Zero its storage before the call to obtain the adjoint of the input
                state alone.

        Returns:
            Gradients with respect to the callback arguments, as a ``float64`` :class:`cupy.ndarray` of the shape of
            ``params``, each element being the sum of the contributions ``2*Re(adj * dQ/dp)`` of the gradient
            callbacks (see :class:`GPUCallback`).

        .. note::
            Backward differentiation currently supports dense (pure or mixed) quantum states on a single process.
            It does not support matrix product states and operators containing :class:`MultidiagonalOperator`
            instances.
        """
        # lack of preceding prepare_action call
        if self._ctx is None:
            raise RuntimeError(
                "This instance has not been used with a WorkStream, please call its ``prepare_expectation`` or ``_prepare_action`` method once before calls to this method."
            )
        _ = self._validated_ptr  # just check the instance hasn't been finalized yet
        if self._ctx != state_out_adj._ctx:
            raise ValueError("This Operator's WorkStream and the WorkStream of State corresponding to adjoint of the output quantum state do not match.")
        if self._ctx != state_in._ctx:
            raise ValueError("This Operator's WorkStream and the WorkStream of State corresponding to the input quantum state do not match.")
        if self._ctx != state_in_adj._ctx:
            raise ValueError("This Operator's WorkStream and the WorkStream of State corresponding to the adjoint of the input quantum state do not match.")
        
        # Re-prepared with the requested compute type, if any, otherwise with the current one of the action
        self.prepare_action_gradient_backward(self._ctx, state_in, state_out_adj, self._requested_action_gradient_compute_type)
        # unnecessary due to prepare call in each compute call, but keep in case we decide to only prepare here if required
        if not self._prepared_gradient_batch_size == check_and_get_batchsize(self._batch_size, state_out_adj.batch_size):
            raise ValueError("This Operator's prepared batchsize does not match the adjoint of the output state's batchsize.")
        if not self._prepared_gradient_batch_size == check_and_get_batchsize(self._batch_size, state_in.batch_size):
            raise ValueError("This Operator's prepared batchsize does not match the input state's batchsize.")
        if not self._prepared_gradient_batch_size == check_and_get_batchsize(self._batch_size, state_in_adj.batch_size):
            raise ValueError("This Operator's prepared batchsize does not match the adjoint of the input state's batchsize.")

        self._ctx._maybe_allocate()

        with nvmath_utils.device_ctx(self._ctx.device_id), utils.cuda_call_ctx(self._ctx) as (
            self._last_compute_event,
            elapsed,
        ):

            params, num_params, batch_size = _handle_callback_params(params, self._batch_size)
            params_gradient = cp.zeros_like(params) 
            params_ptr = wrap_operand(params).data_ptr
            params_gradient_ptr = wrap_operand(params_gradient).data_ptr

            # update last event in participating elementary/general operators to ensure proper stream synchronization and shutdown order
            self._ctx._last_compute_event = self._last_compute_event
            state_out_adj._last_compute_event = self._last_compute_event
            state_in._last_compute_event = self._last_compute_event
            state_in_adj._last_compute_event = self._last_compute_event
            self._update_last_compute_event_downstream()
            if self._gradient_dir == cudm.DifferentiationDir.BACKWARD:
                cudm.operator_compute_action_backward_diff(
                    self._ctx._handle._validated_ptr,
                    self._validated_ptr,
                    t,
                    check_and_get_batchsize(self._batch_size, state_in.batch_size),
                    num_params,
                    params_ptr,
                    state_in._validated_ptr,
                    state_out_adj._validated_ptr,
                    state_in_adj._validated_ptr,
                    params_gradient_ptr,
                    self._ctx._validated_ptr,
                    self._ctx._stream_holder.ptr,
                )
            else:
                raise NotImplementedError(f"Gradient direction {self._gradient_dir_str} not currently supported.")
        return params_gradient

    @nvmath_utils.precondition(_check_valid_state)
    def compute_expectation(
        self,
        t: float,
        params: NDArrayType | Sequence[float] | None,
        state: "State",
        out: Optional[cp.ndarray] = None,
    ) -> cp.ndarray:
        """
        Compute the expectation value of this :class:`Operator` on a state.

        The expectation value is not normalized: for a pure state ``psi`` it is the inner product of ``psi`` with the
        action of this :class:`Operator` on ``psi``, and for a mixed state ``rho`` it is the trace of the action on
        ``rho``. Divide it by the squared norm (:meth:`DensePureState.norm`) or the trace
        (:meth:`DenseMixedState.trace`) of the state if the state is not normalized. Supported states are dense pure
        and dense mixed states; :class:`MPSPureState` states and operators containing MPO products are not supported.

        Args:
            t: Time argument to be passed to all callback functions.
            params: Additional arguments to be passed to all callback functions: ``None``, a sequence of floats
                (non-batched), or a 2-dimensional ``float64`` array of shape ``(num_params, batch_size)``, the last
                dimension of which is the batch size (arrays of other dimensions raise :class:`ValueError`).
                To avoid copy of the argument array, it can be passed as a fortran-contiguous cp.ndarray.
            state: The quantum state on which the expectation value is evaluated.
            out: Optional :class:`cupy.ndarray` into which the expectation value(s) are written: one element per
                instance of the batch, with the data type of the state (otherwise :class:`ValueError` is raised).
                If not provided, a new array is allocated.

        Returns:
            The computed expectation value(s) as a one-dimensional :class:`cupy.ndarray` of length equal to the batch
            size (``out``, if provided).

        .. note::
            Currently, this method executes in blocking manner, returning the expectation value only after the computation is finished.
        """
        if self._ctx is None:
            raise RuntimeError(
                "This instance has not been used with a WorkStream, please call its ``prepare_expectation`` or ``_prepare_action`` method once before calls to this method."
            )
        elif self._ctx != state._ctx:
            raise RuntimeError(
                "This Operator's WorkStream and the WorkStream of ``state`` for which to compute expectation value do not match."
            )
        _ = self._validated_expectation_ptr  # just check the instance hasn't been finalized yet
        self.prepare_expectation(self._ctx, state, self._current_expectation_compute_type)
        if not self._prepared_expectation_batch_size == check_and_get_batchsize(self._batch_size, state.batch_size):
            raise ValueError("This Operator's prepared expectation batchsize does not match state's batchsize.")
        if out is not None and self._prepared_expectation_batch_size != out.size:
            raise ValueError(
                f"The array to which to write the (batched) expectation value is of incorrect shape.\
                Expected shape is ({self._prepared_expectation_batch_size},), received output array of shape {out.shape}."
            )
        if out is not None and out.dtype != state.dtype:
            raise ValueError(
                f"The array to which to write the (batched) expectation value has dtype {out.dtype}, "
                f"but expected dtype {state.dtype}."
            )

        self._ctx._maybe_allocate()

        with nvmath_utils.device_ctx(self._ctx.device_id), utils.cuda_call_ctx(self._ctx, blocking=True) as (
            self._last_compute_event,
            elapsed,
        ):

            params, num_params, batch_size = _handle_callback_params(params, self._batch_size)
            params_ptr = wrap_operand(params).data_ptr

            # update last event in participating elementary/general operators to ensure proper stream synchronization and shutdown order
            self._ctx._last_compute_event = self._last_compute_event
            state._last_compute_event = self._last_compute_event
            self._update_last_compute_event_downstream()

            if out is None:
                out = cp.ndarray((self._prepared_expectation_batch_size,), dtype=state.dtype)

            cudm.expectation_compute(
                self._ctx._handle._validated_ptr,
                self._validated_expectation_ptr,
                t,
                self._batch_size,
                len(params),
                params_ptr,
                state._validated_ptr,
                out.data.ptr,
                self._ctx._validated_ptr,
                self._ctx._stream_holder.ptr,
            )
        return out


    def _update_last_compute_event_downstream(self, last_compute_event: cp.cuda.Event | None = None):
        if last_compute_event is not None:
            self._last_compute_event = last_compute_event
        else:
            last_compute_event = self._last_compute_event
        for _op in self._using_ops:
            _op._last_compute_event =last_compute_event
        for term in set(self.terms):
            term._last_compute_event =last_compute_event

    def __add__(self, other: "Operator") -> "Operator":
        """
        Return a new :class:`Operator` equal to the sum of this :class:`Operator` with another :class:`Operator`.
        """
        if not isinstance(other, Operator):
            raise TypeError("Only Operator instances can be out-of-place added to Operator")
        if self.hilbert_space_dims != other.hilbert_space_dims:
            raise ValueError("Addition of two Operators with mismatching Hilbert space dimensions is not supported.")
        return Operator(self.hilbert_space_dims, *_unpack_operator(self), *_unpack_operator(other))

    def __iadd__(self, other: Union["Operator", "OperatorTerm"]) -> None:
        """
        Inplace add another :class:`Operator` or :class:`OperatorTerm` into this :class:`Operator`.
        """
        if isinstance(other, OperatorTerm):
            self.append(other)
        elif isinstance(other, Operator):
            for term, coeff, duality in _unpack_operator(other):
                self.append(term, coeff=coeff, duality=duality)
        else:
            raise TypeError("Only Operator and OperatorTerm instances can be in-place added to Operator")
        return self

    def __neg__(self) -> "Operator":
        """
        Return a new :class:`Operator` equal to this :class:`Operator` with all terms negated.
        """
        return self * -1

    def __sub__(self, other: "Operator") -> "Operator":
        """
        Return the difference of this :class:`Operator` with another :class:`Operator`.
        """
        return Operator(self.hilbert_space_dims, *_unpack_operator(self), *_unpack_operator(-other))

    def __mul__(self, factor: CoefficientType) -> "Operator":
        """
        Return a new :class:`Operator` equal to this :class:`Operator` multiplied by a scalar or a batch of scalars on the left.
        """
        factor = CallbackCoefficient.create(factor)

        return Operator(
            self.hilbert_space_dims,
            *(
                tuple(
                    zip(
                        self.terms,
                        ((factor * coeff).unpack() for coeff in self._coefficients),  # convert back to CoefficientType
                        self.dualities,
                    )
                )
            ),
        )

    def __rmul__(self, scalar) -> "Operator":
        """
        Return a new :class:`Operator` equal to this :class:`Operator` multiplied by a scalar on the right.
        """
        return self * scalar


class OperatorAction:
    """
    OperatorAction(ctx, operators, scope="full", approach="linsolve", scope_config=None, approach_config=None)

    Operator action representing the action of a set of :class:`Operator` objects on a set of input states, accumulated into a single output state.

    Args:
        ctx: Library context, which contains workspace, stream and other configuration information.
        operators: A sequence of :class:`Operator` objects, the length of which is identical to the length of sequence of input states accepted when computing this instance's action.
        scope: State-fitting scope. Accepts ``"full"``, ``"split"``, or
            a ``cudm.StateFittingScopeKind`` enum value. The action on :class:`MPSPureState` states requires
            ``"split"``.
        approach: State-fitting approach. Accepts ``"linsolve"`` or a
            ``cudm.StateFittingApproachKind`` enum value.
        scope_config: Optional scope-specific configuration, which must be an
            :class:`ALSConfig` object (a ``dict`` raises :class:`TypeError`).
        approach_config: Optional approach-specific configuration, which must be a
            :class:`StateFittingApproachLinSolveConfig` object (a ``dict`` raises :class:`TypeError`).

    .. note::
        The action on matrix product states (``scope="split"``, ``approach="linsolve"``) applies a single matrix
        product operator to an :class:`MPSPureState` by variational ALS fitting. Currently, each operator must
        contain exactly one MPO product (built with :func:`mpo_product`), consisting of one
        :class:`MatrixProductOperator` acting on all sites, in a single operator term and no other products; the
        states must be non-batched :class:`MPSPureState` states with at least two sites, the output state must have
        the same maximum bond dimensions as the input states, and the execution must be single-process. The sum of
        the output state and the actions of the operators (with their coefficients applied) is fitted within the
        current bond extents of the output state, which it keeps; the current content of the output state is both
        accumulated into and used as the starting point of the fitting, so it affects the result. Gradients are not
        supported.
    """

    def __init__(
        self,
        ctx: WorkStream,
        operators: Tuple[Operator],
        scope: Union[str, "cudm.StateFittingScopeKind"] = "full",
        approach: Union[str, "cudm.StateFittingApproachKind"] = "linsolve",
        scope_config: Optional[ALSConfig] = None,
        approach_config: Optional[StateFittingApproachLinSolveConfig] = None,
    ):
        """
        Initialize an operator action representing the action of a set of :class:`Operator` objects on a set of input states, accumulated into a single output state.
        """
        self._finalizer = weakref.finalize(self, lambda: None)
        self._finalizer.detach()
        self.operators = []

        self._dtype = None
        self._set_or_check_dtype(operators)
        self.operators = operators
        if self.dtype is None:
            raise ValueError("Datatype of OperatorAction cannot be inferred from its constituent Operators.")
        _hilbert_space_dims = set(op.hilbert_space_dims for op in operators)
        if len(_hilbert_space_dims) != 1:
            raise RuntimeError("Operator's constituting this OperatorAction have mismatching Hilbert space dimensions.")
        self._hilbert_space_dims = tuple(_hilbert_space_dims.pop())

        self._scope_kind = _resolve_enum(scope, _FITTING_SCOPE_KIND_MAP, "scope")
        self._approach_kind = _resolve_enum(approach, _FITTING_APPROACH_KIND_MAP, "approach")
        self._scope_config = scope_config
        self._approach_config = approach_config
        self._requires_configuration = scope_config is not None or approach_config is not None

        self._ctx = ctx
        self._current_compute_type = None
        self._last_compute_event = None
        self._work_size = None
        self._upstream_finalizers = collections.OrderedDict()  # future proofing
        self._ptr = None
        operators = []
        self._batch_size = 1
        self._prepared_batch_size: Optional[int] = None
        for op in self.operators:
            op._maybe_instantiate(self._ctx)
            self._batch_size = check_and_get_batchsize(self._batch_size, op._batch_size)
            operators.append(op._validated_ptr)
        self._ptr = cudm.create_operator_action(
            self._ctx._handle._validated_ptr,
            len(self.operators),
            operators,
            self._scope_kind,
            self._approach_kind,
        )
        self._finalizer = weakref.finalize(
            self,
            utils.generic_finalizer,
            self._ctx.logger,
            self._upstream_finalizers,
            (cudm.destroy_operator_action, self._ptr),
            msg=f"Destroying OperatorAction instance {self}, ptr: {self._ptr}",
        )
        utils.register_with(self, self._ctx, self._ctx.logger)

        for op in self.operators:
            utils.register_with(self, op, self._ctx.logger)
            # op._upstream_finalizers[self._finalizer] = weakref.ref(self)

        self._using_tensor_ops = set()
        self._using_terms = set()
        for op in self.operators:
            self._using_terms = self._using_terms.union(set(op.terms))
            self._using_tensor_ops = self._using_tensor_ops.union(op._using_ops)

        if self._requires_configuration:
            self._apply_configs()

    def _check_valid_state(self, *args, **kwargs) -> None:
        """ """
        if not self._valid_state:
            raise InvalidObjectState("The operator action cannot be used after resources are free'd")

    @property
    def _valid_state(self):
        return self._finalizer.alive

    @property
    @nvmath_utils.precondition(_check_valid_state)
    def _validated_ptr(self) -> int:
        """
        The pointer to this instances C-API counterpart.
        """
        return self._ptr

    def _configure_oa_attribute(self, attr_enum, config_ptr):
        """Pass a config handle to the operator action via operator_action_configure."""
        handle = self._ctx._handle._validated_ptr
        dtype = cudm.get_state_fitting_attribute_dtype(attr_enum)
        val_arr = np.array([config_ptr], dtype=dtype)
        cudm.operator_action_configure(
            handle, self._ptr, attr_enum,
            val_arr.ctypes.data, val_arr.dtype.itemsize,
        )

    def _apply_configs(self):
        """Materialize sub-config C handles, attach them via Configure, and destroy them. 
        """
        handle = self._ctx._handle._validated_ptr

        # --- Scope (ALS) config ---
        if self._scope_config is not None:
            if not isinstance(self._scope_config, ALSConfig):
                raise TypeError(
                    f"scope_config must be an ALSConfig instance, got "
                    f"{type(self._scope_config).__name__}."
                )
            als_ptr = _build_als_config_handle(handle, self._scope_config)
            try:
                self._configure_oa_attribute(
                    cudm.StateFittingAttribute.FITTING_SPLIT_SCOPE_ALS_CONFIG, als_ptr,
                )
            finally:
                cudm.destroy_state_fitting_scope_split_als_config(als_ptr)

        # --- Approach (LinSolve) config ---
        if self._approach_config is not None:
            if not isinstance(self._approach_config, StateFittingApproachLinSolveConfig):
                raise TypeError(
                    f"approach_config must be a StateFittingApproachLinSolveConfig "
                    f"instance, got {type(self._approach_config).__name__}."
                )
            linsolve_ptr = _build_lin_solve_config_handle(handle, self._approach_config)
            try:
                self._configure_oa_attribute(
                    cudm.StateFittingAttribute.FITTING_APPROACH_LINSOLVE_CONFIG, linsolve_ptr,
                )
            finally:
                cudm.destroy_state_fitting_approach_lin_solve_config(linsolve_ptr)

        self._requires_configuration = False

    @nvmath_utils.precondition(_check_valid_state)
    def configure(
        self,
        scope_config: Optional[ALSConfig] = None,
        approach_config: Optional[StateFittingApproachLinSolveConfig] = None,
    ) -> None:
        """
        Update the operator-action (state-fitting) configuration.

        :meth:`prepare` must be invoked before the next :meth:`compute` call.

        Args:
            scope_config: Scope-specific configuration (:class:`ALSConfig`).
            approach_config: Approach-specific configuration
                (:class:`StateFittingApproachLinSolveConfig`).
        """
        if scope_config is not None:
            self._scope_config = scope_config
        if approach_config is not None:
            self._approach_config = approach_config
        if scope_config is None and approach_config is None:
            return
        self._apply_configs()

    @property
    def hilbert_space_dims(self):
        """
        Hilbert space dimension of this :class:`OperatorAction`.
        """
        return self._hilbert_space_dims

    @property
    def dtype(self):
        """
        Data type of this :class:`OperatorAction`.
        """
        return self._dtype

    def _sync(self):
        if self._last_compute_event:
            self._last_compute_event.synchronize()
            self._last_compute_event = None

    def _set_or_check_dtype(self, operands) -> None:
        """
        Checks that the operands to be appended to self.term are of the same dtype, and that the latter is the same dtype as self.dtype .
        If self.dtype has not been set yet, this method will set it (unless empty operands are passed)
        """
        # check consistency of operands dtypes
        dtypes = {op.dtype for op in operands}
        try:
            dtype = dtypes.pop()
        except KeyError:
            dtype = None
        if len(dtypes) != 0:
            raise ValueError(
                "The provided operands have more than one dtype, which is not supported. Please cast to same dtype."
            )
        # check consistency of operands dtypes with this instances dtype
        if self.dtype is None:
            self._dtype = dtype
        elif dtype is not None and self.dtype != dtype:
            raise TypeError(
                "The provided operands are required to have the same dtype as this OperatorAction instance."
            )

    @nvmath_utils.precondition(_check_valid_state)
    def prepare(
        self,
        ctx: "WorkStream",
        states_in: Sequence["State"],
        state_out: Optional["State"] = None,
        compute_type: Optional[ComputeTypeLike] = None,
    ) -> None:
        """
        Prepare the action of this instance on input states.

        Args:
            ctx: Library context, which contains workspace, stream and other configuration information.
            states_in: The input quantum states to which the action is to be applied.
            state_out: The output quantum state to which the action is to be accumulated. Defaults to the first
                element of ``states_in``, which then only describes the output state: the output state passed to
                :meth:`compute` must not be one of the input states.
            compute_type: The compute type to be used by the computation (see :meth:`Operator.prepare_action`).
                ``None`` or ``COMPUTE_DEFAULT`` (default) select the default compute type of the
                data type of the operator. The fitting of the action on matrix product
                states honors ``COMPUTE_32F`` and ``COMPUTE_9X16BF`` for single precision, ``COMPUTE_64F`` and
                ``COMPUTE_64F_FIXEDPOINT_EMULATED`` for double precision (the emulated compute types from Hopper on), and uses the
                default compute type of the data type otherwise (see :class:`WorkStream`). The compute type is reused
                by the implicit preparations of the subsequent :meth:`compute` calls.
        """
        if self._ctx != ctx:
            raise ValueError(
                "OperatorAction objects can only be used with a single WorkStream, and this instance was originally used with another WorkStream. Switching WorkStream is not supported."
            )
        compute_type = effective_compute_type(compute_type, self._dtype)
        resolved_compute_type = resolve_compute_type(compute_type, self._dtype)  # validated before the preparation

        if self._requires_configuration:
            self._apply_configs()

        _state_hilbert_spaces = set(state.hilbert_space_dims for state in states_in)
        if len(_state_hilbert_spaces) != 1:
            raise ValueError("Input states have mismatching Hilbert space dimensions.")
        elif state_out is not None:
            _state_hilbert_spaces.add(state_out.hilbert_space_dims)
            if len(_state_hilbert_spaces) != 1:
                raise ValueError("Output state's Hilbert space dimensions do not match input states'.")
        if set((self.hilbert_space_dims,)) != _state_hilbert_spaces:
            raise ValueError(
                f"Hilbert space dimensions of OperatorAction, {self.hilbert_space_dims}, and of input states, {_state_hilbert_spaces.pop()},  are not matching."
            )
        for state_in in states_in:
            _batch_size = check_and_get_batchsize(self._batch_size, state_in.batch_size)
            if _batch_size != state_in.batch_size:
                raise ValueError("Inconsistent input state batch size.")
        if state_out and _batch_size != state_out.batch_size:
            raise ValueError("Inconsistent output state batch size.")
        self._prepared_batch_size = _batch_size

        # MPS scope-kind check: the action on MPS states requires the OperatorAction
        # to have been constructed with `scope="split"` AND `approach="linsolve"`
        # (the only currently supported combination for MPS state fitting).
        # The C API rejects other combinations with NOT_SUPPORTED as well; raising
        # here gives Python users a precise error message.
        _resolved_state_out = state_out if state_out is not None else states_in[0]
        _has_mps_state = isinstance(_resolved_state_out, MPSPureState) or any(
            isinstance(s, MPSPureState) for s in states_in
        )
        if _has_mps_state:
            if self._scope_kind != cudm.StateFittingScopeKind.FITTING_SCOPE_SPLIT:
                raise NotImplementedError(
                    "MPO-on-MPS operator action requires the OperatorAction to be constructed "
                    "with scope='split' (CUDENSITYMAT_FITTING_SCOPE_SPLIT). "
                    f"Got scope={self._scope_kind!r}."
                )
            if self._approach_kind != cudm.StateFittingApproachKind.FITTING_APPROACH_LINSOLVE:
                raise NotImplementedError(
                    "MPO-on-MPS operator action requires the OperatorAction to be constructed "
                    "with approach='linsolve' (CUDENSITYMAT_FITTING_APPROACH_LINSOLVE). "
                    f"Got approach={self._approach_kind!r}."
                )

        cudm.operator_action_prepare(
            self._ctx._handle._validated_ptr,
            self._ptr,
            [state._validated_ptr for state in states_in],
            state_out._validated_ptr if state_out else states_in[0]._validated_ptr,
            resolved_compute_type,
            self._ctx._memory_limit,
            self._ctx._validated_ptr,
            0,
        )
        self._current_compute_type = compute_type  # recorded after a successful preparation
        self._work_size, _ = self._ctx._update_required_size_upper_bound()

        return

    @nvmath_utils.precondition(_check_valid_state)
    def compute(
        self,
        t: float,
        params: NDArrayType | Sequence[float] | None,
        states_in: Sequence["State"],
        state_out: "State",
    ) -> None:
        """
        Compute the action of this instance on a sequence of input states and accumulate the results into an output state.

        Args:
            t: Time argument to be passed to all callback functions.
            params: Additional arguments to be passed to all callback functions: ``None``, a sequence of floats
                (non-batched), or a 2-dimensional ``float64`` array of shape ``(num_params, batch_size)``, the last
                dimension of which is the batch size (arrays of other dimensions raise :class:`ValueError`).
                To avoid copy of the argument array, it can be passed as a fortran-contiguous cp.ndarray.
            states_in: The quantum states to which the :class:`OperatorAction` is applied.
            state_out: The quantum state into which the result is accumulated. It must not be one of the input states
                (this is not checked).
                For matrix product states, its current content also serves as the starting point of the fitting (see
                :class:`OperatorAction`).
        """
        for state_in in states_in:
            if self._ctx != state_in._ctx:
                raise ValueError("This OperatorAction's WorkStream and the WorkStream of an input state do not match.")
        if self._ctx != state_out._ctx:
            raise ValueError("This OperatorAction's WorkStream and the WorkStream of output state do not match.")
        _ = self._ctx._validated_ptr
        self.prepare(self._ctx, states_in, state_out, self._current_compute_type)
        for state_in in states_in:
            if self._prepared_batch_size != state_in.batch_size:
                raise ValueError("Inconsistent input state batch size.")
        if self._prepared_batch_size != state_out.batch_size:
            raise ValueError("Inconsistent output state batch size.")
        self._ctx._maybe_allocate()

        with nvmath_utils.device_ctx(self._ctx.device_id), utils.cuda_call_ctx(self._ctx) as (
            self._last_compute_event,
            elapsed,
        ):

            params, num_params, batch_size = _handle_callback_params(params, self._batch_size)
            params_ptr = wrap_operand(params).data_ptr

            # update last event in participating elementary/general operators to ensure proper stream synchronization and shutdown order
            self._ctx._last_compute_event = self._last_compute_event
            for state_in in states_in:
                state_in._last_compute_event = self._last_compute_event
            state_out._last_compute_event = self._last_compute_event
            self._update_last_compute_event_downstream()

            cudm.operator_action_compute(
                self._ctx._handle._validated_ptr,
                self._ptr,
                t,
                self._batch_size,
                len(params),
                params_ptr,
                [state._validated_ptr for state in states_in],
                state_out._validated_ptr,
                self._ctx._validated_ptr,
                self._ctx._stream_holder.ptr,
            )

    def _update_last_compute_event_downstream(self, last_compute_event: cp.cuda.Event | None = None):
        if last_compute_event is not None:
            self._last_compute_event = last_compute_event
        else:
            last_compute_event = self._last_compute_event
        for _op in self._using_tensor_ops:
            _op._last_compute_event = last_compute_event
        for _term in self._using_terms:
            _term._last_compute_event = self._last_compute_event
        for op in self.operators:
            op._last_compute_event = self._last_compute_event

def _unpack_operator(op):
    return zip(op.terms, (coeff.unpack() for coeff in op._coefficients), op.dualities)


def full_matrix_product(
    *operands: Tuple[MatrixOperator, Optional[bool], Optional[bool]],
    coeff: CoefficientType = 1.0,
    batch_size: int = 1,
) -> OperatorTerm:
    """
    Return an :class:`OperatorTerm` from a product of matrix operators defined on the full Hilbert space.

    Args:
        operands: Operands in the product. Each operand is a tuple of length 1 to 3 of the form ``(matrix, conjugation, dual)``, where ``matrix`` is an instance of :class:`MatrixOperator` and ``conjugation`` and ``dual`` are optional booleans and default to ``False``.

            - ``conjugation=True`` implies that the complex conjugate transpose of the :class:`MatrixOperator` is applied.
            - ``dual=True`` implies that the MatrixOperator acts from the right on the bra modes of a mixed quantum state, while ``dual=False`` (default) the :class:`MatrixOperator` acts from the left on the ket modes of the pure or mixed quantum state.
                
        coeff: Coefficient(s) associated with this :class:`OperatorTerm`.
        batch_size: Batch size of coefficient ``coeff``, needs to be specified only if ``coeff`` is a :class:`Callback`.

    Returns:
        An :class:`OperatorTerm` constructed from the product of :class:`MatrixOperator` instances.
    """
    matrices = []
    conjugations = []
    duals = []
    if len(operands) == 0:
        raise ValueError(
            "Empty matrix product is not supported. If you intend to express a term proportional to the identity, this is possibly by calling ``tensor_product`` with keyword arguments only."
        )
    _hilbert_space_dims = None
    dtype = None
    _batch_size = 1
    if not isinstance(coeff, _CoefficientTypeRuntimeCheckable):
        raise TypeError(f"Unsupported input type, {type(coeff)}, for ``coeff``.")

    for op in operands:
        matrices.append(op[0])
        _batch_size = check_and_get_batchsize(_batch_size, matrices[-1].batch_size)
        if _hilbert_space_dims is not None:
            if not all(
                map(
                    lambda item: item[0] == item[1],
                    zip(_hilbert_space_dims, matrices[-1].hilbert_space_dims),
                )
            ):
                raise ValueError("Matrices in matrix product act on inconsistent Hilbert spaces.")
        if dtype is None:
            dtype = matrices[-1].dtype
        elif dtype != matrices[-1].dtype:
            raise ValueError("Matrices in matrix product have inconsistent numerical data types.")
        if len(op) > 1:
            conjugations.append(op[1])
            if len(op) > 2:
                duals.append(op[2])
            else:
                duals.append(False)
        else:
            conjugations.append(False)
            duals.append(False)

    term = OperatorTerm(dtype=dtype)
    term.append_matrix_product(matrices, conjugations, duals, coeff=coeff, batch_size=batch_size)
    return term


def mpo_product(
    *operands: Tuple[MatrixProductOperator, Sequence[int], Optional[bool], Optional[Sequence[bool]]],
    coeff: CoefficientType = 1.0,
    batch_size: int = 1,
) -> OperatorTerm:
    """
    Return an :class:`OperatorTerm` from a product of matrix product operators (MPOs).

    MPO factors act in argument order: the first operand acts first. Thus,
    ``mpo_product((A, modes), (B, modes))`` represents the composed action
    :math:`B A`.

    Args:
        operands: Operands in the product. Each operand is a tuple of length 2 to 4 of the form ``(mpo, modes, conjugation, duals)``, where ``conjugation`` and ``duals`` are optional.

            - ``mpo`` is an instance of :class:`MatrixProductOperator`.
            - ``modes`` is a sequence of state mode indices specifying which modes of the quantum state the MPO acts on.
              Its length must equal the number of sites in the MPO.
            - ``conjugation=True`` implies that the complex conjugate transpose of the MPO is applied. Defaults to ``False``.
            - ``duals`` is a sequence of booleans specifying mode duality: ``False`` (default) for ket modes, ``True`` for bra modes.
              Its length must equal the number of sites in the MPO. MPO products act only on :class:`MPSPureState`
              states, which support only ``False`` (currently not checked, except by shift-invert DMRG, which
              rejects ``True``).

        coeff: Coefficient associated with this :class:`OperatorTerm`. MPO products are not batched: the coefficient
            must be a scalar or a non-batched callback.
        batch_size: Batch size of coefficient ``coeff``, which must be 1.

    Returns:
        An :class:`OperatorTerm` constructed from the product of :class:`MatrixProductOperator` instances.
    """
    mpos = []
    modes = []
    conjugations = []
    duals = []
    dtype = None
    _batch_size = 1

    if len(operands) == 0:
        raise ValueError(
            "Empty MPO product is not supported."
        )
    if not isinstance(coeff, _CoefficientTypeRuntimeCheckable):
        raise TypeError(f"Unsupported input type, {type(coeff)}, for ``coeff``.")

    for op in operands:
        if not isinstance(op, tuple) or len(op) < 2 or len(op) > 4:
            raise ValueError(
                "`mpo_product` expects 2-tuple, 3-tuple, or 4-tuple as inputs for operands: (mpo, modes[, conjugation[, duals]])."
            )
        mpo = op[0]
        _modes = op[1]
        if not isinstance(mpo, MatrixProductOperator):
            raise TypeError(f"First element of each operand must be a MatrixProductOperator, got {type(mpo)}.")
        if len(_modes) != mpo.num_sites:
            raise ValueError(
                f"Number of modes ({len(_modes)}) does not match number of sites ({mpo.num_sites}) of the MatrixProductOperator."
            )

        mpos.append(mpo)
        modes.append(tuple(_modes))
        _batch_size = check_and_get_batchsize(_batch_size, mpo.batch_size)

        if dtype is None:
            dtype = mpo.dtype
        elif dtype != mpo.dtype:
            raise ValueError("MPOs in product have inconsistent numerical data types.")

        if len(op) > 2:
            conjugations.append(op[2])
        else:
            conjugations.append(False)

        if len(op) > 3:
            _duals = op[3]
            if len(_duals) != mpo.num_sites:
                raise ValueError(
                    f"Number of duality flags ({len(_duals)}) does not match number of sites ({mpo.num_sites}) of the MatrixProductOperator."
                )
            duals.append(tuple(_duals))
        else:
            duals.append(tuple(False for _ in range(mpo.num_sites)))

    check_and_get_batchsize(_batch_size, batch_size)
    term = OperatorTerm(dtype=dtype)
    term.append_mpo_product(mpos, modes, conjugations, duals, coeff=coeff, batch_size=batch_size)
    return term


def tensor_product(
    *operands: Tuple[
        Union[ElementaryOperator, NDArrayType, Tuple[NDArrayType, Callback]], Sequence[int], Optional[Sequence[bool]]
    ],
    coeff: CoefficientType = 1,
    batch_size: int = 1,
    dtype: Optional[str] = None,
) -> OperatorTerm:
    """
    Return an :class:`OperatorTerm` from a tensor product of elementary operators.

    Args:
        operands: Operands in the tensor product. Each operand is a tuple of length 2 or 3 of the form ``(tensor, modes, dual)``, where ``dual`` is optional. ``tensor`` contains the numerical data of the elementary operator and an optional callback function providing the tensor data. Accepted inputs for ``tensor`` are

            - Subclass of ``ElementaryOperator``, i.e. :class:`DenseOperator` and :class:`MultidiagonalOperator`
            - ``NDArrayType``, which will be converted to a :class:`DenseOperator`
            - ``Tuple[NDArrayType, Callable]``, which will be passed to the initializer of :class:`DenseOperator`

        coeff: Coefficient(s) associated with this :class:`OperatorTerm`.
        dtype: Data type of this :class:`OperatorTerm`. Default value is inferred from input operands unless this function returns a scalar :class:`OperatorTerm`, in which case ``dtype`` is required.
        batch_size: Batch size of coefficient `coeff`, needs to be specified only if `coeff` is a :class:`Callback`.

    Returns:
        An :class:`OperatorTerm` constructed from the tensor product of elementary operators.
    """
    tensors = []
    modes = []
    duals = []
    _batch_size = 1
    if not isinstance(coeff, _CoefficientTypeRuntimeCheckable):
        raise ValueError("Unsupported input type for `coeff`.")
    for op in operands:
        if not isinstance(op, tuple):
            raise TypeError("`tensor_product` expect 2-tuple or 3-tuple as inputs for operands.")

        if len(op) == 2:
            tensor, _modes = op
            _duals = (False,) * len(_modes)
        elif len(op) == 3:
            tensor, _modes, _duals = op
            assert len(modes) == len(duals)
        else:
            raise ValueError(
                f"`tensor_product` expect 2-tuple or 3-tuple as inputs for operands. Received a tuple of length {len(op)}"
            )

        if not isinstance(tensor, ElementaryOperator):
            # MultidiagonalOperators need to be wrapped before passing
            # safe to specialize to DenseOperator here
            if isinstance(tensor, tuple):
                tensor = DenseOperator(*tensor)
            else:
                tensor = DenseOperator(tensor)
            _batch_size = check_and_get_batchsize(_batch_size, tensor.batch_size)
        check_and_get_batchsize(_batch_size, batch_size)
        tensors.append(tensor)
        modes.append(_modes)
        duals.append(_duals)

    if len(operands) == 0 and dtype is None:
        raise ValueError("A data type needs to be specified when creating an OperatorTerm proportional to the identity.")
    term = OperatorTerm(dtype=dtype)
    term.append_elementary_product(tensors, modes, duals, coeff=coeff, batch_size=batch_size)
    return term


def _handle_callback_params(params, user_batch_size, prepared_batch_size=None):
    if params is None:
        params_ptr = 0
        num_params = 0
        batch_size = user_batch_size
        params = cp.asarray([])
    elif not (isinstance(params, NDArrayType)):
        num_params = len(params)
        batch_size = 1
        params = cp.asarray(params)
    else:
        if params.ndim != 2:
            raise ValueError(
                f"`params` must be a 2-D array, got an array with {params.ndim} dimensions."
            )
        num_params, batch_size = params.shape
        params = cp.asarray(params, order="F")
    return params, num_params, batch_size
