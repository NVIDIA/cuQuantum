# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Conversion of nested ``svd_config`` dictionaries in ``ALSConfig``, ``TDVPConfig`` and ``DMRGConfig``."""

import numpy as np
import pytest

from cuquantum.densitymat import (
    ALSConfig,
    DMRGConfig,
    EigenDecomposition,
    Operator,
    SVDConfig,
    TDVPConfig,
    TimePropagation,
    WorkStream,
    tensor_product,
)
from cuquantum.densitymat import eigen_decomposition, state_fitting, time_propagation
from cuquantum.densitymat.state_fitting import _build_als_config_handle
from cuquantum.bindings import cudensitymat as cudm


CONFIG_CLASSES = [ALSConfig, TDVPConfig, DMRGConfig]
SVD_FIELDS = {"max_extent": 8, "rel_cutoff": 1e-12}


@pytest.fixture
def ctx():
    return WorkStream()


def _record_svd_configs(monkeypatch, module):
    """Record the ``SVDConfig`` objects that ``module`` turns into C SVD configuration handles."""
    recorded = []
    build = module._build_svd_config_handle

    def recording_build(handle, svd_config):
        recorded.append(svd_config)
        return build(handle, svd_config)

    monkeypatch.setattr(module, "_build_svd_config_handle", recording_build)
    return recorded


def _identity_operator():
    term = tensor_product((np.eye(2, dtype="complex128"), (0,)), dtype="complex128")
    return Operator((2, 2), [term])


@pytest.mark.parametrize("config_class", CONFIG_CLASSES)
class TestConstruction:
    def test_dict_is_converted(self, config_class):
        config = config_class(svd_config=dict(SVD_FIELDS))
        assert config.svd_config == SVDConfig(**SVD_FIELDS)

    def test_instance_is_kept(self, config_class):
        svd_config = SVDConfig(**SVD_FIELDS)
        assert config_class(svd_config=svd_config).svd_config is svd_config

    def test_none_is_kept(self, config_class):
        assert config_class().svd_config is None

    def test_whole_config_from_nested_dict(self, config_class):
        config = config_class(**{"svd_config": dict(SVD_FIELDS)})
        assert config == config_class(svd_config=SVDConfig(**SVD_FIELDS))

    @pytest.mark.parametrize("bad_value", ["max_extent=8", 8, [("max_extent", 8)]])
    def test_invalid_type_raises(self, config_class, bad_value):
        with pytest.raises(TypeError, match=f"{config_class.__name__}.svd_config"):
            config_class(svd_config=bad_value)

    def test_unknown_key_raises(self, config_class):
        with pytest.raises(TypeError):
            config_class(svd_config={"max_extnt": 8})


class TestApply:
    """A ``dict`` assigned after construction is converted when the configuration is applied."""

    def test_als_config(self, ctx, monkeypatch):
        recorded = _record_svd_configs(monkeypatch, state_fitting)
        config = ALSConfig()
        config.svd_config = dict(SVD_FIELDS)
        handle = ctx._handle._validated_ptr
        cudm.destroy_state_fitting_scope_split_als_config(_build_als_config_handle(handle, config))
        assert recorded == [SVDConfig(**SVD_FIELDS)]

    def test_als_config_invalid_type(self, ctx):
        config = ALSConfig()
        config.svd_config = "max_extent=8"
        with pytest.raises(TypeError, match="ALSConfig.svd_config"):
            _build_als_config_handle(ctx._handle._validated_ptr, config)

    def test_tdvp_config(self, ctx, monkeypatch):
        recorded = _record_svd_configs(monkeypatch, time_propagation)
        config = TDVPConfig(order=2)
        config.svd_config = dict(SVD_FIELDS)
        propagation = TimePropagation(_identity_operator(), scope="split", scope_config=config)
        propagation._maybe_instantiate(ctx)
        assert recorded == [SVDConfig(**SVD_FIELDS)]

    def test_tdvp_config_invalid_type(self, ctx):
        config = TDVPConfig(order=2)
        config.svd_config = "max_extent=8"
        propagation = TimePropagation(_identity_operator(), scope="split", scope_config=config)
        with pytest.raises(TypeError, match="TDVPConfig.svd_config"):
            propagation._maybe_instantiate(ctx)

    def test_dmrg_config(self, ctx, monkeypatch):
        recorded = _record_svd_configs(monkeypatch, eigen_decomposition)
        config = DMRGConfig()
        config.svd_config = dict(SVD_FIELDS)
        decomposition = EigenDecomposition(_identity_operator(), scope="split", split="dmrg", scope_config=config)
        decomposition._maybe_instantiate(ctx)
        assert recorded == [SVDConfig(**SVD_FIELDS)]

    def test_dmrg_config_invalid_type(self, ctx):
        config = DMRGConfig()
        config.svd_config = "max_extent=8"
        decomposition = EigenDecomposition(_identity_operator(), scope="split", split="dmrg", scope_config=config)
        with pytest.raises(TypeError, match="DMRGConfig.svd_config"):
            decomposition._maybe_instantiate(ctx)
