# SPDX-FileCopyrightText: Copyright (c) 2023-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

import copy
import dataclasses
import itertools
import sys

import pytest
import numpy as np

from nvmath.internal.utils import infer_object_package

from cuquantum import ComputeType, MemoryLimitExceeded
from cuquantum.bindings import cutensornet as cutn
from cuquantum.tensornet import tensor
from cuquantum.tensornet._internal import decomposition_utils
from cuquantum.tensornet._internal.decomposition_utils import DECOMPOSITION_DTYPE_NAMES

from .test_options import _OptionsBase, TestNetworkOptions
from .utils.approxTN_utils import tensor_decompose, verify_split_QR, verify_split_SVD, SingularValueDegeneracyError
from .utils.data import BACKEND_MEMSPACE, tensor_decomp_expressions
from .utils.data import mismatched_svd_compute_type_cases, svd_compute_type_cases
from .utils.helpers import DecomposeFactory
from .utils.helpers import get_svd_methods_for_test
from .utils.helpers import get_stream_for_backend
from .utils.helpers import _BaseTester


NUM_TESTS_PER_CASE = 3


class BaseDecomposeTester(_BaseTester):
    
    def _test_config_iterator(self, decompose_expr, xp, dtype, test_type):
        assert test_type in ("QR", "SVD")

        rng = self._get_rng(decompose_expr, xp, dtype, test_type)

        if test_type == "QR":
            TEST_CONFIGS = list(itertools.product(
                [None, True], # stream
                ['C', 'F'], # order
                [True, 'auto'], # blocking
            ))
        else:
            TEST_CONFIGS = list(itertools.product(
                [None, True], # stream
                ['C', 'F'], # order
                [True, 'auto'], # blocking
                [False, True], # return_info
                get_svd_methods_for_test(NUM_TESTS_PER_CASE, dtype, rng), # method
            ))
        rng.shuffle(TEST_CONFIGS)
        yield from TEST_CONFIGS
    
    def _run_decompose(
            self, decompose_expr, xp, dtype, order, stream, method, rng, **kwargs):
        decompose_expr, shapes = copy.deepcopy(decompose_expr)
        factory = DecomposeFactory(decompose_expr, rng, shapes=shapes)
        operand = factory.generate_operands(factory.input_shapes, xp, dtype, order)[0]
        backend = sys.modules[infer_object_package(operand)]

        if stream:
            stream = get_stream_for_backend(backend)
        
        return_info = kwargs.pop("return_info", False)        
        outputs = tensor.decompose(decompose_expr, 
                                   operand, 
                                   method=method,
                                   options={"blocking": kwargs["blocking"]},
                                   stream=stream,
                                   return_info=return_info)
        if stream:
            stream.synchronize()
        
        if isinstance(method, tensor.QRMethod):
            q, r = outputs
            assert type(q) is type(r)
            assert type(q) is type(operand)
            assert verify_split_QR(decompose_expr, operand, q, r, None, None)
        elif isinstance(method, tensor.SVDMethod):
            svd_kwargs = dataclasses.asdict(method)
            try:
                outputs_ref = tensor_decompose(decompose_expr, operand, method="svd", return_info=return_info, **svd_kwargs)
            except SingularValueDegeneracyError:
                pytest.skip("Test skipped due to singular value degeneracy issue")
            if return_info:
                u, s, v, info = outputs
                u_ref, s_ref, v_ref, info_ref = outputs_ref
                assert isinstance(info, tensor.SVDInfo)
                info = dataclasses.asdict(info)
            else:
                u, s, v = outputs
                u_ref, s_ref, v_ref = outputs_ref
                info = {'algorithm': method.algorithm}
                info_ref = None
            
            assert type(u) is type(v)
            assert type(u) is type(operand)
            if method.partition is None:
                assert type(u) is type(s)
            else:
                assert s is None

            assert verify_split_SVD(decompose_expr, 
                                    operand, 
                                    u, s, v, 
                                    u_ref, s_ref, v_ref,
                                    info=info,
                                    info_ref=info_ref,
                                    **svd_kwargs)


@pytest.mark.parametrize("xp", BACKEND_MEMSPACE)
@pytest.mark.parametrize("method", [tensor.QRMethod(), tensor.SVDMethod(),tensor.SVDMethod(max_extent=4)])
class TestDecomposeFunctionality(BaseDecomposeTester):

    @pytest.mark.parametrize("stream", [None, True])
    def test_stream(self, xp, method, stream):
        decompose_expr = ('ab->ax,xb', [(8, 8)])
        rng = self._get_rng(decompose_expr, xp, method, stream, "stream")
        self._run_decompose(
            decompose_expr, xp, "float32", "C", stream, method,
            rng, blocking=True)


    @pytest.mark.parametrize("order", ["C", "F"])
    def test_order(self, xp, method, order):
        decompose_expr = ('abcd->bxd,cxa', [(4, 4, 6, 6)])
        rng = self._get_rng(decompose_expr, xp, method, order, "order")
        self._run_decompose(
            decompose_expr, xp, "float64", order, None, method,
            rng, blocking="auto")


    @pytest.mark.parametrize("blocking", [True, "auto"])
    def test_blocking(self, xp, method, blocking):
        decompose_expr = ('ab->ax,xb', [(8, 8)])
        rng = self._get_rng(decompose_expr, xp, method, blocking, "blocking")
        self._run_decompose(
            decompose_expr, xp, "complex64", "F", True, method,
            rng, blocking=blocking)


    @pytest.mark.parametrize("return_info", [False, True])
    def test_return_info(self, xp, method, return_info):
        if isinstance(method, tensor.QRMethod):
            pytest.skip("QRMethod does not support return_info")
        decompose_expr = ('abcd->bxd,cxa', [(4, 4, 6, 6)])
        rng = self._get_rng(decompose_expr, xp, method, return_info, "return_info")
        self._run_decompose(
            decompose_expr, xp, "complex128", "C", None, method,
            rng, blocking="auto", return_info=return_info)


@pytest.mark.parametrize("decompose_expr", tensor_decomp_expressions)
@pytest.mark.parametrize("xp", BACKEND_MEMSPACE)
@pytest.mark.parametrize("dtype", DECOMPOSITION_DTYPE_NAMES)
class TestDecomposeCorrectness(BaseDecomposeTester):

    def test_qr(self, decompose_expr, xp, dtype):
        rng = self._get_rng(decompose_expr, xp, dtype, "QR")
        test_config_iterator = self._test_config_iterator(decompose_expr, xp, dtype, "QR")
        for _ in range(NUM_TESTS_PER_CASE):
            stream, order, blocking = next(test_config_iterator)
            self._run_decompose(
                decompose_expr, xp, dtype, order, stream, tensor.QRMethod(),
                rng, blocking=blocking)
        return


    def test_svd(self, decompose_expr, xp, dtype):
        rng = self._get_rng(decompose_expr, xp, dtype, "SVD")
        test_config_iterator = self._test_config_iterator(decompose_expr, xp, dtype, "SVD")
        for _ in range(NUM_TESTS_PER_CASE):
            stream, order, blocking, return_info, method = next(test_config_iterator)
            self._run_decompose(
                decompose_expr, xp, dtype, order, stream, method,
                rng, blocking=blocking, return_info=return_info)
        return
    

@pytest.mark.parametrize("dtype,compute_type", svd_compute_type_cases)
class TestDecomposeComputeType(BaseDecomposeTester):

    @pytest.mark.parametrize("max_extent", [None, 4])
    def test_svd_compute_type(self, dtype, compute_type, max_extent):
        decompose_expr = ('ijab->ixb,jax', [(4, 4, 4, 4)])
        xp = self._get_xp(decompose_expr, dtype, compute_type, max_extent, "compute_type")
        rng = self._get_rng(decompose_expr, xp, dtype, compute_type, max_extent, "compute_type")
        method = tensor.SVDMethod(max_extent=max_extent, compute_type=compute_type)
        self._run_decompose(decompose_expr, xp, dtype, "C", None, method, rng, blocking=True, return_info=True)

    def test_svd_config_compute_type(self, dtype, compute_type):
        handle = cutn.create()
        svd_config = cutn.create_tensor_svd_config(handle)
        try:
            decomposition_utils.parse_svd_config(handle, svd_config, tensor.SVDMethod(compute_type=compute_type))
            value = decomposition_utils.get_svd_config_info_scalar_attr(
                handle, 'config', svd_config, cutn.TensorSVDConfigAttribute.COMPUTE_TYPE)
            assert ComputeType(value.item()) == compute_type
        finally:
            cutn.destroy_tensor_svd_config(svd_config)
            cutn.destroy(handle)


@pytest.mark.parametrize("dtype,compute_type", mismatched_svd_compute_type_cases)
def test_decompose_mismatched_compute_type_raises(dtype, compute_type):
    operand = np.ones((4, 4), dtype=dtype)
    with pytest.raises(ValueError, match=f"SVD compute_type {compute_type.name} is not supported for {dtype} operands"):
        tensor.decompose('ij->ix,xj', operand, method=tensor.SVDMethod(compute_type=compute_type))


def test_memory_limit():
    decompose_expr, shapes = ('ab->ax,xb', [(8, 8)])
    factory = DecomposeFactory(decompose_expr, np.random.default_rng(100), shapes=shapes)
    operand = factory.generate_operands(factory.input_shapes, "numpy", "float64", "C")[0]
    with pytest.raises(MemoryLimitExceeded):
        tensor.decompose(decompose_expr, operand, options={'memory_limit': 1})


def test_decompose_output_only_mode_raises_value_error():
    """A mode appearing only in the outputs must be the shared mid extent mode.

    Regression for expressions like 'ab->axd,xb' where infer_output_mode_labels drops
    multi-occurrence labels, so the contracted-outcome check used to pass and the
    expression then crashed with a KeyError while computing the mid extent.
    """
    from cuquantum.tensornet._internal.decomposition_utils import parse_decomposition

    operand = np.zeros((2, 3))
    # Public API path (user-facing wrapper).
    with pytest.raises(ValueError, match="contracted outcome"):
        tensor.decompose("ab->axd,xb", operand)
    # Internal parser path (where the validation lives).
    with pytest.raises(ValueError, match="contracted outcome"):
        parse_decomposition("ab->axd,xb", operand)


@pytest.mark.parametrize(
    "decompose_expr, shape", [
        ('a->ax,xx', (4,)),      # mid extent mode repeated in one output term
        ('ab->ax,xbb', (4, 4)),  # input mode repeated in one output term
    ]
)
def test_decompose_repeated_output_mode_raises_value_error(decompose_expr, shape):
    """The modes of each output tensor must be distinct.

    Mode labels are compared as sets when validating the outputs against the inputs,
    so multiplicity has to be checked separately, otherwise these expressions are
    silently accepted.
    """
    operand = np.zeros(shape)
    with pytest.raises(ValueError):
        tensor.decompose(decompose_expr, operand)


class TestDecompositionOptions(TestNetworkOptions):

    options_type = tensor.DecompositionOptions
    
    def test_compute_type(self):
        pass  # Skip this test for DecompositionOptions


class TestSVDMethod(_OptionsBase):

    options_type = tensor.SVDMethod

    def test_max_extent(self):
        self.create_options({'max_extent': 6})
    
    def test_abs_cutoff(self):
        self.create_options({'abs_cutoff': 0.2})
    
    def test_rel_cutoff(self):
        self.create_options({'rel_cutoff': 0.1})
    
    def test_discarded_weight_cutoff(self):
        self.create_options({'discarded_weight_cutoff': 0.1})
    
    @pytest.mark.parametrize(
        'partition', [None, 'U', 'V', 'UV']
    )
    def test_partition(self, partition):
        self.create_options({'partition': partition})
    
    @pytest.mark.parametrize(
        'normalization', [None, 'L1', 'L2', 'LInf']
    )
    def test_normalization(self, normalization):
        self.create_options({'normalization': normalization})

    @pytest.mark.parametrize(
        'algorithm', ['gesvd', 'gesvdj', 'gesvdp', 'gesvdr']
    )
    def test_algorithm(self, algorithm):
        options = {'algorithm': algorithm}
        if algorithm == 'gesvdj':
            options['gesvdj_tol'] = 1e-16
            options['gesvdj_max_sweeps'] = 80
        elif algorithm == 'gesvdr':
            options['gesvdr_oversampling'] = 4
            options['gesvdr_niters'] = 8
        self.create_options(options)


    @pytest.mark.parametrize(
        'compute_type', [None, *decomposition_utils.SVD_COMPUTE_TYPES]
    )
    def test_compute_type(self, compute_type):
        self.create_options({'compute_type': compute_type})

    @pytest.mark.parametrize(
        'compute_type', [ComputeType.COMPUTE_4X16F, ComputeType.COMPUTE_TF32, ComputeType.COMPUTE_3XTF32]
    )
    def test_unsupported_compute_type(self, compute_type):
        with pytest.raises(ValueError, match="compute_type"):
            tensor.SVDMethod(compute_type=compute_type)

    def test_compute_type_from_int(self):
        method = tensor.SVDMethod(compute_type=int(ComputeType.COMPUTE_9X16BF))
        assert method.compute_type is ComputeType.COMPUTE_9X16BF
        assert "COMPUTE_9X16BF" in str(method)


class TestSVDInfo(_OptionsBase):

    options_type = tensor.SVDInfo

    # All fields are required. Therefore we test them all at once.
    @pytest.mark.parametrize(
        'algorithm', ['gesvd', 'gesvdj', 'gesvdp', 'gesvdr']
    )
    def test_svd_info(self, algorithm):
        info = {'reduced_extent': 6, 'full_extent': 8, 'discarded_weight': 0.02, 'algorithm': algorithm}
        if algorithm == 'gesvdj':
            info['gesvdj_sweeps'] = 12
            info['gesvdj_residual'] = 1e-12
        elif algorithm == 'gesvdp':
            info['gesvdp_err_sigma'] = 1e-8
        self.create_options(info)
