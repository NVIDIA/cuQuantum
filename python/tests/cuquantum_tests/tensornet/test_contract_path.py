# SPDX-FileCopyrightText: Copyright (c) 2021-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

import copy
import pytest

from cuquantum.bindings import cutensornet as cutn
from cuquantum.tensornet import contract_path, einsum_path, OptimizerInfo

from .utils.data import einsum_expressions
from .utils.helpers import compute_and_normalize_numpy_path, _BaseTester
from .utils.helpers import EinsumFactory
from .utils.helpers import set_path_to_optimizer_options
from .utils.helpers import GRAPH_PARTITIONERS
from .utils.helpers import set_graph_partitioner_to_optimizer_options
from .utils.helpers import skip_if_graph_partitioner_unsupported


@pytest.mark.parametrize(
    "einsum_expr_pack", einsum_expressions
)
class TestContractPath(_BaseTester):

    def _test_runner(
            self, func, einsum_expr_pack, use_numpy_path, rng, partitioner=None, **kwargs):
        einsum_expr = copy.deepcopy(einsum_expr_pack)
        if isinstance(einsum_expr_pack, list):
            einsum_expr, network_opts, optimizer_opts, overwrite_dtype = einsum_expr
            dtype = overwrite_dtype
        else:
            network_opts = optimizer_opts = None
            dtype = "float32"
        assert isinstance(einsum_expr, (str, tuple))

        factory = EinsumFactory(einsum_expr, rng)
        # backend/dtype/order do not matter, so we just pick one here
        operands = factory.generate_operands(
            factory.input_shapes, "numpy", dtype, "C")

        path = None
        if use_numpy_path:
            try:
                path = compute_and_normalize_numpy_path(
                    factory.convert_by_format(operands, dummy=True),
                    len(operands))
            except NotImplementedError:
                # we can't support the returned NumPy path, just skip
                pytest.skip("NumPy path is either not found or invalid")

        data = factory.convert_by_format(operands)
        try:
            if func is contract_path:
                if path is not None:
                    optimizer_opts = set_path_to_optimizer_options(
                        optimizer_opts, path)
                if partitioner is not None:
                    optimizer_opts = set_graph_partitioner_to_optimizer_options(
                        optimizer_opts, partitioner)
                path, info = func(
                    *data, options=network_opts, optimize=optimizer_opts)
                assert isinstance(path, list)
                assert isinstance(info, OptimizerInfo)
            else:  # einsum_path()
                optimize = kwargs.pop('optimize')
                assert optimize == True
                path, info = func(*data, optimize=optimize)
                assert path[0] == "einsum_path"
                path = path[1:]
        except MemoryError as e:
            if "Insufficient memory" in str(e):
                # not enough memory available to process, just skip
                pytest.skip("Insufficient workspace memory available.")
            else:
                raise

        # sanity checks; the correctness checks are done in the contract() tests
        assert len(path) == len(operands)-1
        operand_ids = list(range(len(operands))) if path else [-1]    # handle single operand case.
        for i, j in path:
            op_i, op_j = operand_ids[i], operand_ids[j]
            operand_ids.remove(op_i)
            operand_ids.remove(op_j)
            operand_ids.append(-1)  # placeholder for intermediate
        # all input tensors are contracted
        assert len(operand_ids) == 1
        assert operand_ids[0] == -1

    # The path either comes from NumPy or from the cuTensorNet path finder with
    # one of its graph partitioners. Only networks larger than the default
    # cutoff_size (8) reach the partitioner; the smaller ones check that the
    # option is accepted on every expression shape.
    @pytest.mark.parametrize(
        "path_source", ("numpy", *(p.name for p in GRAPH_PARTITIONERS))
    )
    def test_contract_path(self, einsum_expr_pack, path_source):
        use_numpy_path = path_source == "numpy"
        partitioner = None if use_numpy_path else cutn.GraphPartitioner[path_source]
        if partitioner is not None:
            skip_if_graph_partitioner_unsupported(partitioner)
        rng = self._get_rng(einsum_expr_pack, path_source, "contract_path")
        self._test_runner(
            contract_path, einsum_expr_pack, use_numpy_path, rng, partitioner=partitioner)

    def test_einsum_path(self, einsum_expr_pack):
        rng = self._get_rng(einsum_expr_pack, "einsum_path")
        # We only support optimize=True and don't allow setting the path
        self._test_runner(
            einsum_path, einsum_expr_pack, False, rng, optimize=True)
