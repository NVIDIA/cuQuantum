# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Access to the required nvmath.distributed runtime and buffer-based
cross-rank agreement."""

from __future__ import annotations

import hashlib

import numpy
from nvmath import distributed as _nvmath_distributed
from nvmath.distributed.process_group import ReductionOp


def get_nvmath_context():
    """Return the initialized nvmath.distributed context, whatever its process group."""
    distributed_context = _nvmath_distributed.get_context()
    if distributed_context is None:
        raise RuntimeError(
            "nvmath.distributed must be initialized before using the cuquantum "
            "distributed APIs. Refer to "
            "https://docs.nvidia.com/cuda/nvmath-python/latest/distributed-apis/"
            "runtime.html for more information."
        )
    return distributed_context


def get_distributed_context():
    """Return the initialized nvmath.distributed context, with an MPI process group.

    The initialized runtime is the single source of truth for the process
    universe (rank/size for all layout math) and the per-process device. The
    process group must be MPI-backed: the cuTensorNet library handle is
    configured with an MPI communicator, and layout math computed against a
    different kind of process group could not be checked against it.
    """
    distributed_context = get_nvmath_context()
    from nvmath.distributed.process_group import MPIProcessGroup

    if not isinstance(distributed_context.process_group, MPIProcessGroup):
        raise RuntimeError(
            "the cuquantum distributed APIs require nvmath.distributed to be "
            "initialized with an MPI process group (an mpi4py communicator); "
            f"got {type(distributed_context.process_group).__name__}"
        )
    return distributed_context


def get_process_group():
    """Return the active process group for layout rank/size queries."""
    return get_distributed_context().process_group


def spec_fingerprint(*items) -> int:
    """Return a 62-bit fingerprint of rank-invariant call metadata.

    Every rank hashes the same canonical text, so equal fingerprints across
    ranks indicate consistent arguments without serializing Python objects
    through the communicator.
    """
    text = "\x1f".join(repr(item) for item in items).encode()
    digest = hashlib.blake2b(text, digest_size=8).digest()
    return int.from_bytes(digest, "little") >> 2


def agree(
    process_group,
    local_error: Exception | None,
    *,
    fingerprint: int | None = None,
    what: str = "the distributed operation",
):
    """Collectively agree that every rank passed its rank-local checks.

    One buffer allreduce carries a failure flag and, optionally, a
    fingerprint of the call metadata (compared through its maximum and
    negated minimum). When any rank failed, or the fingerprints differ,
    every rank raises: a rank re-raises its own exception, the others raise
    a ``RuntimeError`` naming the peer failure. Nobody proceeds into a
    collective native call that a peer will never reach.
    """
    fp = 0 if fingerprint is None else int(fingerprint)
    buf = numpy.array([int(local_error is not None), fp, -fp], dtype=numpy.int64)
    process_group.allreduce_buffer(buf, op=ReductionOp.MAX)
    failed, fp_max, neg_fp_min = (int(v) for v in buf)
    if failed:
        if local_error is not None:
            raise local_error
        raise RuntimeError(
            f"{what} failed on at least one peer rank; every rank raises "
            "together so that no rank waits in a collective call"
        )
    if fp_max != -neg_fp_min:
        raise ValueError(
            f"{what} was called with inconsistent arguments across ranks "
            "(for example different expressions, data types, distributions, or arguments given)"
        )


def agree_on(what, check, *, fingerprint=None):
    """Run the rank-local ``check()`` and agree collectively on its outcome.

    Every process raises when any process fails, so no process is left waiting in
    a later collective call that a peer never reaches. A ``fingerprint`` of
    rank-invariant call metadata is compared across the processes as well.
    """
    process_group = get_nvmath_context().process_group
    result = error = None
    try:
        result = check()
    except Exception as exc:
        error = exc
    agree(process_group, error, fingerprint=fingerprint, what=what)
    return result
