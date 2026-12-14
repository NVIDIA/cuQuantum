# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Translation of cuQuantum options and qualifiers to those of nvmath's distributed contraction."""

from __future__ import annotations

import numpy as np
from nvmath.distributed.tensor import ComputeDesc, Operator, tensor_qualifiers_dtype
from nvmath.distributed.tensor import ContractionOptions as NvmathContractionOptions

from cuquantum.bindings import cutensornet as cutn
from cuquantum.bindings._utils import ComputeType

from ...._internal import helpers

__all__ = ["compute_descriptor", "contraction_options", "contraction_qualifiers"]


def compute_descriptor(compute_type):
    """Translate a :class:`cuquantum.ComputeType` to the cuTENSOR compute descriptor of nvmath.

    ``None`` and ``COMPUTE_DEFAULT`` select the data-type-dependent default (``None``).
    """
    if compute_type is None or compute_type == ComputeType.COMPUTE_DEFAULT:
        return None
    try:
        name = ComputeType(compute_type).name
    except ValueError:
        name = None
    factory = getattr(ComputeDesc, name, None) if name is not None else None
    if factory is None:
        supported = sorted(m.name for m in ComputeType if m.name != "COMPUTE_DEFAULT" and hasattr(ComputeDesc, m.name))
        raise ValueError(
            f"compute_type {compute_type!r} is not supported by the distributed contraction; "
            f"supported values are COMPUTE_DEFAULT and {', '.join(supported)}"
        )
    return factory()


def contraction_options(*, compute_type=None, logger=None, blocking=True, allocator=None, memory_limit="80%"):
    """The nvmath options for a contraction, from the fields cuQuantum's ``NetworkOptions`` shares with it.

    The result layout is column-major: uneven output shards need matching or compact
    column-major local strides on every process.
    """
    return NvmathContractionOptions(
        compute_type=compute_descriptor(compute_type),
        logger=logger,
        blocking=blocking,
        allocator=allocator,
        memory_limit=memory_limit,
        result_layout="F",
    )


def contraction_qualifiers(qualifiers, num_operands):
    """Translate cuQuantum tensor qualifiers to nvmath's per-operand operators.

    nvmath expects one operator per operand plus one for the addend, which the
    network does not have. ``is_conjugate`` becomes the conjugation operator,
    ``is_constant`` has no counterpart here and is ignored, and gradients are not
    supported. Returns ``None`` when no qualifiers are given.
    """
    if qualifiers is None:
        return None
    helpers.check_tensor_qualifiers(qualifiers, cutn.tensor_qualifiers_dtype, num_operands)
    if np.any(qualifiers["requires_gradient"]):
        raise NotImplementedError("gradients are not yet supported for distributed networks")
    operators = [Operator.OP_CONJ if conjugate else Operator.OP_IDENTITY for conjugate in qualifiers["is_conjugate"]]
    operators.append(Operator.OP_IDENTITY)  # the addend, absent here
    return np.array([int(op) for op in operators], dtype=tensor_qualifiers_dtype)
