# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Configuration dataclasses for the State-Fitting (``OperatorAction``) family."""

from dataclasses import dataclass
from typing import Optional

from cuquantum.bindings import cudensitymat as cudm

from .svd import SVDConfig, _as_svd_config, _build_svd_config_handle
from ._internal.utils import set_config_attribute as _set_config_attribute


__all__ = [
    "ALSConfig",
    "StateFittingApproachLinSolveConfig",
]


@dataclass
class ALSConfig:
    """Configuration for ALS (Alternating Least Squares) split-scope state fitting.

    Args:
        num_sites: Number of sites swept per local update. Defaults to ``1``
            when ``None``. Only ``1`` (1-site ALS) is currently supported;
            other values, including ``2`` for 2-site ALS, are rejected when the
            operator action is prepared.
        svd_config: SVD truncation policy for multi-site sweeps
            (:class:`SVDConfig`, or a ``dict`` of its fields). Currently has
            no effect because only 1-site ALS is supported.
        max_sweeps: Maximum number of full forward+backward sweeps. Defaults
            to ``20`` when ``None``.
        tolerance: Tolerance on the relative sweep-to-sweep change of the
            squared norm ``n(k)`` of the fitted state: the fitting stops after
            the first sweep ``k >= 2`` with
            ``|n(k) - n(k-1)| / max(n(k-1), eps) < tolerance`` (``eps`` being
            the machine epsilon of double precision), or after ``max_sweeps``
            sweeps, which is not an error. It must be non-negative;
            :meth:`MPSPureState.inplace_accumulate` rejects a non-finite value,
            whereas :class:`OperatorAction` currently rejects only NaN. Defaults
            to ``1e-10`` when ``None``.
    """
    num_sites: Optional[int] = None
    svd_config: Optional[SVDConfig] = None
    max_sweeps: Optional[int] = None
    tolerance: Optional[float] = None

    def __post_init__(self) -> None:
        self.svd_config = _as_svd_config(self.svd_config, "ALSConfig")


@dataclass
class StateFittingApproachLinSolveConfig:
    """Configuration for the LinSolve state-fitting approach.

    Args:
        tolerance: Orthonormality residual tolerance. Defaults to ``0`` when
            ``None``, resolved to the machine epsilon of double precision.
            Currently has no effect.
    """
    tolerance: Optional[float] = None


def _build_als_config_handle(handle: int, als_config: "ALSConfig") -> int:
    """Materialize a temporary cudensitymatStateFittingScopeSplitALSConfig_t. Caller owns the handle."""
    ptr = cudm.create_state_fitting_scope_split_als_config(handle)
    try:
        _ALS_SCALAR_FIELDS = {
            "num_sites": cudm.StateFittingScopeSplitALSConfigAttribute.FITTING_SPLIT_SCOPE_ALS_NUM_SITES,
            "max_sweeps": cudm.StateFittingScopeSplitALSConfigAttribute.FITTING_SPLIT_SCOPE_ALS_MAX_SWEEPS,
            "tolerance": cudm.StateFittingScopeSplitALSConfigAttribute.FITTING_SPLIT_SCOPE_ALS_TOLERANCE,
        }
        for field_name, enum_val in _ALS_SCALAR_FIELDS.items():
            value = getattr(als_config, field_name)
            if value is None:
                continue
            _set_config_attribute(
                cudm.state_fitting_scope_split_als_config_set_attribute,
                cudm.get_state_fitting_scope_split_als_config_attribute_dtype,
                handle, ptr, enum_val, value,
            )
        svd_config = _as_svd_config(als_config.svd_config, "ALSConfig")
        if svd_config is not None:
            svd_ptr = _build_svd_config_handle(handle, svd_config)
            try:
                _set_config_attribute(
                    cudm.state_fitting_scope_split_als_config_set_attribute,
                    cudm.get_state_fitting_scope_split_als_config_attribute_dtype,
                    handle, ptr,
                    cudm.StateFittingScopeSplitALSConfigAttribute.FITTING_SPLIT_SCOPE_ALS_SVD_CONFIG,
                    svd_ptr,
                )
            finally:
                cudm.destroy_svd_config(svd_ptr)
    except Exception:
        cudm.destroy_state_fitting_scope_split_als_config(ptr)
        raise
    return ptr


def _build_lin_solve_config_handle(handle: int, lin_solve_config: "StateFittingApproachLinSolveConfig") -> int:
    """Materialize a temporary cudensitymatStateFittingApproachLinSolveConfig_t. Caller owns the handle."""
    ptr = cudm.create_state_fitting_approach_lin_solve_config(handle)
    try:
        if lin_solve_config.tolerance is not None:
            _set_config_attribute(
                cudm.state_fitting_approach_lin_solve_config_set_attribute,
                cudm.get_state_fitting_approach_lin_solve_config_attribute_dtype,
                handle, ptr,
                cudm.StateFittingApproachLinSolveConfigAttribute.FITTING_APPROACH_LINSOLVE_TOLERANCE,
                lin_solve_config.tolerance,
            )
    except Exception:
        cudm.destroy_state_fitting_approach_lin_solve_config(ptr)
        raise
    return ptr
