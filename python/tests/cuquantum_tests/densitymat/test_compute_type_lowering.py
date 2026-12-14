# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""The lowering of the compute types of the Python API: ``None`` and ``cuquantum.ComputeType.COMPUTE_DEFAULT`` request
the default compute type of the data type of the object, and nothing else (a WorkStream may serve several data types)."""

import pytest

import cuquantum
import cuquantum.bindings.cudensitymat as cudm
from cuquantum.densitymat._internal.typemaps import effective_compute_type, resolve_compute_type

DEFAULTS = [None, cuquantum.ComputeType.COMPUTE_DEFAULT, 0]
DTYPE_DEFAULTS = {
    "float32": cudm.ComputeType.COMPUTE_32F,
    "complex64": cudm.ComputeType.COMPUTE_32F,
    "float64": cudm.ComputeType.COMPUTE_64F,
    "complex128": cudm.ComputeType.COMPUTE_64F,
}


@pytest.mark.parametrize("default", DEFAULTS)
@pytest.mark.parametrize("dtype", sorted(DTYPE_DEFAULTS))
def test_default_request_gives_the_default_compute_type_of_the_data_type(default, dtype):
    assert effective_compute_type(default, dtype) == dtype
    assert resolve_compute_type(default, dtype) == DTYPE_DEFAULTS[dtype]


@pytest.mark.parametrize("default", DEFAULTS)
def test_default_request_gives_the_default_of_the_caller(default):
    # The backward differentiation defaults to the compute type of the action
    assert effective_compute_type(default, cudm.ComputeType.COMPUTE_TF32) == cudm.ComputeType.COMPUTE_TF32


def test_explicit_request_is_kept():
    for request in ("complex64", cudm.ComputeType.COMPUTE_TF32, cuquantum.ComputeType.COMPUTE_9X16BF):
        assert effective_compute_type(request, "complex128") is request
    assert resolve_compute_type(cuquantum.ComputeType.COMPUTE_9X16BF, "complex64") == cudm.ComputeType.COMPUTE_9X16BF
    assert resolve_compute_type(int(cudm.ComputeType.COMPUTE_3XTF32), "complex64") == cudm.ComputeType.COMPUTE_3XTF32
    assert resolve_compute_type("float32", "complex128") == cudm.ComputeType.COMPUTE_32F


@pytest.mark.parametrize(
    "unsupported",
    [cuquantum.ComputeType.COMPUTE_8U, cuquantum.ComputeType.COMPUTE_32I, "int8", 1 << 30],
)
def test_values_which_are_no_cudensitymat_compute_type_raise_a_value_error(unsupported):
    with pytest.raises(ValueError):
        resolve_compute_type(unsupported, "complex64")


@pytest.mark.parametrize("wrong_type", [1.5, [], True])
def test_values_of_another_type_raise_a_type_error(wrong_type):
    with pytest.raises(TypeError):
        resolve_compute_type(wrong_type, "complex64")
