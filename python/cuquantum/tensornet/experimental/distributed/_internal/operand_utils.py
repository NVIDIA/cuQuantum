# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Operand, output, and expression handling shared by the distributed Network and decompose."""

from __future__ import annotations

import string

from nvmath.distributed.distribution import Distribution

from ...._internal import einsum_parser

__all__ = [
    "check_distribution",
    "check_out",
    "check_factor_distribution",
    "expression",
    "is_distributed_operand",
    "not_yet_supported",
    "parse_operand",
    "split_operands",
]


def not_yet_supported(what):
    raise NotImplementedError(f"{what} is not yet supported for distributed networks")


def is_distributed_operand(operand):
    return isinstance(operand, tuple) and len(operand) == 2 and isinstance(operand[1], Distribution)


def check_distribution(distribution, name):
    if not isinstance(distribution, Distribution):
        raise TypeError(
            f"the distribution of {name} must be an nvmath.distributed.distribution.Distribution "
            f"(for example BlockCyclic, Slab, or FullyReplicated), got {type(distribution).__name__}"
        )


def parse_operand(operand, name="the operand"):
    """Return ``(array, distribution)`` from the tuple that describes one distributed operand."""
    if not is_distributed_operand(operand):
        raise TypeError(
            f"{name} must be a tuple (array, distribution), the local shard and its "
            f"nvmath.distributed.distribution.Distribution; got {type(operand).__name__}"
        )
    return operand


def check_factor_distribution(distribution, name):
    """Validate the placement of a factor that the library allocates (an output of ``decompose``).

    The factors are always allocated, so only a distribution is accepted; an array or ``None``,
    as ``Network`` takes for its output, gets an explanation.
    """
    if not isinstance(distribution, Distribution) and (distribution is None or hasattr(distribution, "shape")):
        raise TypeError(
            f"{name} must be a distribution: the factors are always allocated, so decompose takes "
            "their distributions only (no arrays and no None)"
        )
    check_distribution(distribution, name)


def split_operands(operands):
    """Separate the ``(array, distribution)`` pairs from an einsum expression.

    Returns the expression arguments with the pairs replaced by their arrays, the
    arrays, and the distributions.
    """
    if not operands:
        raise ValueError("a network needs an expression and its operands")
    count = len(operands)
    if isinstance(operands[0], str):
        slots = range(1, count)  # the string form: subscripts, then operands
    else:
        slots = range(0, count - 1 if count % 2 else count, 2)  # interleaved: operand, modes, ..., [output modes]
    plain = list(operands)
    arrays, distributions = [], []
    for slot in slots:
        pair = operands[slot]
        if not is_distributed_operand(pair):
            raise TypeError(
                "every operand of a distributed network must be a tuple (array, distribution), the local shard "
                f"and its nvmath.distributed.distribution.Distribution; got {type(pair).__name__}"
            )
        plain[slot] = pair[0]
        arrays.append(pair[0])
        distributions.append(pair[1])
    return plain, arrays, distributions


def expression(plain_operands):
    """The einsum expression as a string, from either expression format."""
    if isinstance(plain_operands[0], str):
        return plain_operands[0]
    _, inputs, output = einsum_parser.parse_einsum_interleaved(plain_operands)
    if output is None:
        raise NotImplementedError(
            "the interleaved format of distributed networks needs an explicit output (a trailing list of modes)"
        )
    labels = {}
    for term in (*inputs, output):
        for mode in term:
            if mode is Ellipsis:
                not_yet_supported("an ellipsis in the expression")
            if mode not in labels:
                if len(labels) == len(string.ascii_letters):
                    raise ValueError("an expression can have at most 52 distinct modes")
                labels[mode] = string.ascii_letters[len(labels)]
    spell = lambda term: "".join(labels[mode] for mode in term)
    return ",".join(spell(term) for term in inputs) + "->" + spell(output)


def check_out(out):
    """Return ``(array_or_None, distribution)`` for the output of a network.

    A bare distribution is shorthand for ``(None, distribution)``.
    """
    if out is None:
        raise ValueError(
            "out is required for distributed networks: pass (array, distribution), or a distribution "
            "to have the local shard allocated; use FullyReplicated() for a result held in full by every process"
        )
    if isinstance(out, Distribution):
        return None, out
    if not (isinstance(out, tuple) and len(out) == 2):
        raise TypeError(
            "out must be a tuple (array or None, distribution) or a distribution, "
            f"got {type(out).__name__}"
        )
    check_distribution(out[1], "out")
    return out
