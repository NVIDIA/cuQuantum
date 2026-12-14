# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES
#
# SPDX-License-Identifier: BSD-3-Clause

"""Configuration and reconfiguration of the public spectrum solver."""

from dataclasses import asdict, replace

import cupy as cp
import numpy as np
import pytest

from cuquantum.densitymat import (
    DensePureState,
    LocalDenseMatrixOperator,
    Operator,
    OperatorSpectrumConfig,
    OperatorSpectrumSolver,
    WorkStream,
    full_matrix_product,
)


@pytest.fixture
def spectrum_operator():
    matrix = cp.asarray(np.diag(np.arange(1, 17)).astype("complex128", order="F"))
    local_operator = LocalDenseMatrixOperator(matrix)
    return Operator((16,), (full_matrix_product((local_operator,)),))


@pytest.mark.parametrize("as_dict", [False, True], ids=["dataclass", "dict"])
@pytest.mark.parametrize("explicit_config", [False, True], ids=["default", "pending"])
def test_configure_equal_preserves_pending_configuration(spectrum_operator, as_dict, explicit_config):
    config = OperatorSpectrumConfig() if explicit_config else None
    solver = OperatorSpectrumSolver(spectrum_operator, "SA", True, config)
    original = solver.config
    equivalent = replace(original)

    solver.configure(asdict(equivalent) if as_dict else equivalent)

    assert solver.config is original
    assert solver._requires_configuration is explicit_config


@pytest.mark.parametrize("as_dict", [False, True], ids=["dataclass", "dict"])
@pytest.mark.parametrize("field,value", [
    ("min_krylov_block_size", 2),
    ("max_buffer_ratio", 3),
    ("max_restarts", 0),
])
def test_configure_changed_marks_configuration_pending(spectrum_operator, as_dict, field, value):
    solver = OperatorSpectrumSolver(spectrum_operator, "SA", True)
    changed = replace(solver.config, **{field: value})

    solver.configure(asdict(changed) if as_dict else changed)

    assert solver.config == changed
    assert solver._requires_configuration is True
    # An equal call must not discard an update that prepare has yet to apply.
    solver.configure(asdict(changed) if as_dict else replace(changed))
    assert solver._requires_configuration is True


@pytest.mark.parametrize("config,error", [
    ({"max_buffer_ratio": 1}, ValueError),
    ({"unknown_option": 1}, TypeError),
])
def test_configure_rejects_invalid_options_without_changing_config(spectrum_operator, config, error):
    solver = OperatorSpectrumSolver(spectrum_operator, "SA", True)
    original = solver.config

    with pytest.raises(error):
        solver.configure(config)

    assert solver.config is original
    assert solver._requires_configuration is False


@pytest.mark.parametrize("as_dict", [False, True], ids=["dataclass", "dict"])
def test_configure_reprepare_and_compute(spectrum_operator, as_dict):
    ctx = WorkStream()
    state = DensePureState(ctx, (16,), 1, "complex128")
    state.allocate_storage()
    initial = cp.asarray(np.eye(16, dtype="complex128")[:, 0])
    solver = OperatorSpectrumSolver(spectrum_operator, "SA", True)

    def compute_and_check():
        state.storage[:] = initial
        solver.prepare(ctx, state, max_num_eigvals=1)
        assert solver._requires_configuration is False
        state.storage[:] = initial
        result = solver.compute(0.0, [], [state], tol=1e-10)
        cp.testing.assert_allclose(result.evals[0, 0], 1.0, atol=1e-7)
        vector = result.evecs[0].storage
        diagonal = cp.asarray(np.arange(1, 17))
        cp.testing.assert_allclose(cp.linalg.norm(vector), 1.0, atol=1e-7)
        cp.testing.assert_allclose(cp.linalg.norm(diagonal * vector - result.evals[0, 0] * vector), 0.0, atol=1e-7)

    compute_and_check()
    for ratio, restarts in ((2, 0), (5, 1)):
        config = OperatorSpectrumConfig(min_krylov_block_size=1, max_buffer_ratio=ratio, max_restarts=restarts)
        solver.configure(asdict(config) if as_dict else config)
        assert solver.config == config
        assert solver._requires_configuration is True
        compute_and_check()
        solver.configure(asdict(config) if as_dict else replace(config))
        assert solver._requires_configuration is False
        compute_and_check()
