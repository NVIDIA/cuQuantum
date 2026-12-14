# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Tensor network contraction over operands distributed across processes (experimental).

:class:`Network` and :func:`contract` here are the distributed counterparts of
:class:`cuquantum.tensornet.Network` and :func:`cuquantum.tensornet.contract`. Each
operand, and the output, is the local shard of a global tensor, described by an
nvmath-python distribution (:mod:`nvmath.distributed.distribution`). The
contraction is executed by nvmath-python's distributed contraction.
"""

from __future__ import annotations

from nvmath.distributed.tensor import BinaryContraction as _BinaryContraction

from ._internal import layout as _layout
from ._internal import network_utils as _network_utils
from ._internal import operand_utils as _utils
from ._internal import runtime as _runtime
from ._internal import shapes as _shapes

__all__ = ["Network", "contract"]


class Network:
    """A tensor network contraction whose operands and output are distributed across processes.

    This is the distributed counterpart of :class:`cuquantum.tensornet.Network`. Every
    process of the ``nvmath.distributed`` runtime passes its local shard of each operand
    together with the distribution that describes the global tensor, and receives its
    local shard of the output. The distributions are
    :class:`nvmath.distributed.distribution.Distribution` objects (for example ``BlockCyclic``,
    ``Slab`` or ``FullyReplicated``); each shard must have the local shape its distribution
    implies.

    Operands are given as in :class:`cuquantum.tensornet.Network`, with each array
    replaced by a tuple ``(array, distribution)``::

        out_shard, out_dist = Network("ik,kj->ij", (a, a_dist), (b, b_dist), out=(None, out_dist)).contract()

    The output must always be described: ``out=(array, distribution)`` writes the local
    shard into ``array``, and ``out=(None, distribution)`` allocates it. A bare distribution,
    ``out=distribution``, is shorthand for ``(None, distribution)``. The result is returned
    in the same format, as the tuple ``(array, distribution)``, so that it can be passed on
    as an operand.

    The network is created and executed collectively: every process must make the same
    calls in the same order, with consistent arguments. Argument errors are agreed
    across the processes, so every process raises.

    .. note::
        More than two operands, gradients (``requires_gradient`` qualifiers), the ``slices``
        argument of :meth:`contract`, and PyTorch operands or output arrays are not yet supported
        and raise :class:`NotImplementedError`. The operands and the output array are CuPy or
        NumPy arrays.

        Unlike :class:`cuquantum.tensornet.Network`, this class has no ``contract_path``,
        ``autotune`` or ``gradients`` methods. The first :meth:`contract` plans the
        contraction.

    .. warning:: This API is experimental and subject to future changes.

    Args:
        operands: The expression and the operands, in the string or interleaved format,
            each operand a tuple ``(array, distribution)``.
        out: The output, a tuple ``(array or None, distribution)`` or a bare distribution (shorthand
            for ``(None, distribution)``). Required.
        qualifiers: Tensor qualifiers as in :class:`cuquantum.tensornet.Network`, one entry
            per operand: ``is_conjugate`` conjugates the operand, ``is_constant`` has no
            effect, and ``requires_gradient`` is not supported.
        options: A :class:`cuquantum.tensornet.NetworkOptions` object or a `dict`. The
            ``compute_type``, ``logger``, ``blocking``, ``allocator`` and ``memory_limit``
            options apply. The device is that of the ``nvmath.distributed`` runtime: ``device_id``,
            if set, must be equal to it. ``handle`` is not accepted: nvmath-python creates and caches
            the cuTENSORMp handle, and the cuTensorNet handle of :func:`decompose` is a
            different object.
        stream: The CUDA stream, as in :class:`cuquantum.tensornet.Network`.
    """

    def __init__(self, *operands, out=None, qualifiers=None, options=None, stream=None):
        process_group = _runtime.get_nvmath_context().process_group
        rank, nranks = process_group.rank, process_group.nranks

        # nvmath-python reduces the call across the processes, checks the shards of each process,
        # and then creates its descriptors, which is collective again: a process that fails
        # between these steps leaves its peers waiting. Everything that can fail on some processes
        # only is therefore checked here, and agreed on, before nvmath-python is called.
        spec = local_error = fingerprint = None
        try:
            spec = _network_utils.prepare(operands, out, qualifiers, options)
            fingerprint = _runtime.spec_fingerprint(
                spec.expression,
                [len(shape) for shape in spec.local_shapes],
                [_layout.distribution_signature(distribution) for distribution in spec.block_cyclic],
            )
        except Exception as exc:
            local_error = exc
        _runtime.agree(process_group, local_error, fingerprint=fingerprint, what="Network()")

        summed_shapes = _shapes.sum_local_shapes(process_group, spec.local_shapes)
        local_error = None
        try:
            _network_utils.check_shards(spec, summed_shapes, rank, nranks)
        except Exception as exc:
            local_error = exc
        _runtime.agree(process_group, local_error, what="Network()")

        self._impl = _BinaryContraction(
            spec.expression,
            *spec.arrays,
            distributions=spec.distributions,
            out=spec.out_array,
            qualifiers=spec.qualifiers,
            stream=stream,
            options=spec.options,
        )
        self._operand_metadata = [_network_utils.metadata(operand) for operand in spec.wrapped]
        self._out_metadata = None if spec.wrapped_out is None else _network_utils.metadata(spec.wrapped_out)
        self._out_distribution = spec.distributions[-1]
        self._planned = False
        self._released = False
        self._freed = False

    def release_operands(self):
        """Release the references to the operands, and to the output array if one was given.

        The memory of the arrays becomes available for other use. :meth:`contract` cannot be
        used again until the operands are provided with :meth:`reset_operands`.
        """
        if self._freed:
            raise RuntimeError("the network has been freed")
        self._impl.release_operands()
        self._released = True

    def reset_operands(self, *operands, out=None, stream=None):
        """Replace the operands, the output array, or both, with new local shards.

        The new arrays must have the shape, data type, strides, array package, and device of
        the ones they replace; the distributions are those given at construction. Pass either
        both operands or none, and ``out`` only for a network created with an output array
        (not with ``(None, distribution)``). After :meth:`release_operands`, pass both
        operands, and ``out`` too if the network was created with an output array.

        The call is all-or-nothing across the processes: if any process passes unsuitable
        arguments, or arguments of a different kind than its peers, every process raises and
        none of them replaces anything.

        Args:
            operands: The two new local shards (arrays, not tuples), or none.
            out: The new array for the local shard of the output, or ``None`` to keep the current one.
            stream: The CUDA stream, as in :meth:`contract`.
        """

        def check():
            if self._freed:
                raise RuntimeError("the network has been freed")
            _network_utils.check_replacement(
                operands,
                out,
                operand_metadata=self._operand_metadata,
                out_metadata=self._out_metadata,
                released=self._released,
            )

        # The checks of nvmath-python are local and replace the arrays one by one; here they are
        # agreed first, so that the processes keep replacing the same arrays.
        _runtime.agree_on(
            "Network.reset_operands()",
            check,
            fingerprint=_runtime.spec_fingerprint("reset_operands", len(operands), out is not None),
        )
        self._impl.reset_operands_unchecked(
            a=operands[0] if operands else None, b=operands[1] if operands else None, out=out, stream=stream
        )
        self._released = False

    def contract(self, *, slices=None, stream=None, release_workspace=False):
        """Contract the network and return this process's local shard of the output.

        The first call plans the contraction. The result is the tuple ``(array, distribution)``,
        where ``distribution`` is the one passed in ``out``, and ``array`` is the ``array`` passed
        in ``out``, or a new array of the operands' type if ``out`` was ``(None, distribution)``.

        Args:
            slices: Not yet supported; must be ``None``.
            stream: The CUDA stream, as in :class:`cuquantum.tensornet.Network`.
            release_workspace: Whether to release the workspace memory back to the allocator
                on return, as in :class:`cuquantum.tensornet.Network`.
        """

        def check():
            if self._freed:
                raise RuntimeError("the network has been freed")
            if self._released:
                raise RuntimeError("the operands have been released: provide them with reset_operands() first")
            if slices is not None:
                _utils.not_yet_supported("the slices argument of contract")

        _runtime.agree_on("Network.contract()", check)
        if not self._planned:
            self._impl.plan(stream=stream)
            self._planned = True
        return self._impl.execute(release_workspace=release_workspace, stream=stream), self._out_distribution

    def free(self):
        """Release the resources held by the network."""
        if not self._freed:
            self._freed = True
            self._impl.free()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.free()


def contract(*operands, out=None, qualifiers=None, options=None, optimize=None, stream=None, return_info=False):
    """Contract a network whose operands and output are distributed across processes.

    The function form of :class:`Network`: it creates the network, contracts it, and
    returns this process's local shard of the output. See :class:`Network` for the
    arguments, the restrictions, and the collective semantics.

    Args:
        operands: The expression and the operands, each operand a tuple ``(array, distribution)``.
        out: The output, a tuple ``(array or None, distribution)`` or a bare distribution. Required.
        qualifiers: Tensor qualifiers, one entry per operand.
        options: A :class:`cuquantum.tensornet.NetworkOptions` object or a `dict`.
        optimize: Not yet supported; must be ``None``.
        stream: The CUDA stream.
        return_info: Not yet supported; must be ``False``.

    Returns:
        This process's local shard of the output and its distribution, as the tuple
        ``(array, distribution)``.

    .. warning:: This API is experimental and subject to future changes.
    """
    _runtime.agree_on("contract()", lambda: (
        _utils.not_yet_supported("the optimize argument") if optimize is not None
        else _utils.not_yet_supported("return_info") if return_info
        else None
    ))
    with Network(*operands, out=out, qualifiers=qualifiers, options=options, stream=stream) as network:
        return network.contract(stream=stream)
