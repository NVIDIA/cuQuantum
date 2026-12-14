# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""
Distributed truncated SVD of a six-mode tensor with MPI and NCCL.

This example demonstrates the distributed ``decompose`` (a distributed
truncated SVD) on the bond-swapping step of the anisotropic tensor
renormalization group (ATRG) [Adachi, Okubo, and Todo, Phys. Rev. B 102,
054432 (2020)], where two half-tensors are contracted over ``i`` and the
result is decomposed:

    Theta[u, v, a, x, y, b] = sum_i B[i, u, v, a] * C[i, x, y, b]
    Theta ~= sum_g X[a, x, y, g] * s[g] * Y[g, u, v, b]

Every process passes its local shard of Theta and receives its local shards
of X and Y. Each tensor's placement is an nvmath ``BlockCyclic``
distribution: along each mode, the block size assigns consecutive blocks
round-robin across process-grid coordinates, and a process-grid extent of
one leaves that mode undistributed.

No process ever holds a whole tensor. Each process builds its shards of B and
C from the global indices it owns (``owned_indices``) and stores them in
compact column-major layout, which is what the distributions imply; here B and
C are defined by a formula of their global indices, a stand-in for data that is
read or computed shard by shard. Each tensor is passed as a tuple of its local
shard and its distribution. Theta is formed by the distributed contraction (the
free function ``contract``) and then decomposed. The result is verified in
place: the factors are contracted back into Theta's own distribution, and every
process compares the shard it gets with the shard of Theta it holds. This uses
a stateful ``Network``, reused with new operands. Only at the end, because the
tensors are small, are
Theta and its singular values compared with a single-GPU computation:
Theta is redistributed to a replicated layout.

Run with::

    mpirun -n 4 python example01_svd_mpi_nccl.py

Use one GPU per process.

Requirements:
    - mpi4py
    - cupy
    - nvmath-python with distributed support (nccl)
    - CUTENSORNET_COMM_LIB pointing at the MPI distributed interface
"""

from __future__ import annotations

import math

import cupy as cp
from mpi4py import MPI
import numpy as np
import nvmath.distributed
from nvmath.distributed.distribution import BlockCyclic, FullyReplicated, ProcessGrid, redistribute

from cuquantum.bindings import cutensornet as cutn
from cuquantum.tensornet import NetworkOptions, get_mpi_comm_pointer
from cuquantum.tensornet.experimental.distributed import Network, contract
from cuquantum.tensornet.experimental.distributed.tensor import (
    DecompositionOptions,
    SVDMethod,
    decompose,
)

D = 7       # spatial degrees of freedom (u, v, x, y) and the kept extent of g
CHI = 13    # vertical bond dimension (a, b), enlarged by bond overspanning
CHI_T = 6   # temporal bond dimension (i), contracted away below
BS = 2      # block size along every distributed mode


def owned_indices(distribution, global_shape, rank):
    """Return, per mode, the global indices that ``rank`` owns, in local storage order.

    Blocks of ``block`` indices are dealt round-robin over the ``nprocs``
    processes of a mode: grid coordinate ``coord`` owns the blocks starting at
    ``coord * block``, ``(coord + nprocs) * block``, ... (the last block may be
    short). This assumes what ``decompose`` and the contraction use here: a
    ``COL_MAJOR`` process grid (the coordinate of mode 0 varies fastest with the
    rank), ``first_process`` at the origin, and explicit block sizes. Ranks
    beyond the grid size are replica layers that hold the same data.
    """
    grid = distribution.process_grid
    rank_in_grid = rank % math.prod(grid.shape)
    indices = []
    for extent, block, nprocs in zip(global_shape, distribution.block_sizes, grid.shape):
        rank_in_grid, coord = divmod(rank_in_grid, nprocs)  # this mode's grid coordinate
        starts = range(coord * block, extent, nprocs * block) if nprocs > 1 else [0]
        step = block if nprocs > 1 else extent
        indices.append([i for s in starts for i in range(s, min(s + step, extent))])
    # nvmath reports the local extents it expects; the indices above must agree.
    assert tuple(len(i) for i in indices) == distribution.shape(rank, global_shape)
    return indices


def element_values(seed, *indices):
    """Pseudo-random values in [-0.5, 0.5) for the elements at the global ``indices``.

    A hash of the indices (integer arithmetic, so identical on every device):
    any process can evaluate any element of a tensor that only exists as a
    formula, without communication.
    """
    h = cp.full(indices[0].shape, seed, dtype=cp.uint64)
    for index in indices:
        h = (h ^ index.astype(cp.uint64)) * cp.uint64(0x9E3779B97F4A7C15)
        h ^= h >> cp.uint64(29)
    return (h >> cp.uint64(11)).astype(cp.float64) / 2.0**53 - 0.5


def mesh(index_lists):
    """Device arrays of all combinations of the given per-mode global indices."""
    return cp.meshgrid(*[cp.asarray(i, dtype=cp.int64) for i in index_lists], indexing="ij")


def make_shard(seed, distribution, global_shape, rank):
    """This rank's compact column-major shard of the tensor ``element_values(seed, ...)``."""
    owned = owned_indices(distribution, global_shape, rank)
    return cp.asfortranarray(element_values(seed, *mesh(owned)))


def full_tensor(seed, global_shape):
    """The whole tensor on this GPU; only for tensors small enough to hold on one device."""
    return element_values(seed, *cp.meshgrid(*[cp.arange(n) for n in global_shape], indexing="ij"))


def describe_mode(distribution, global_shape, rank, axis, name):
    """Render the global indices of one mode owned by ``rank``, e.g. ``u:[0,1,4,5]``."""
    return f"{name}:{owned_indices(distribution, global_shape, rank)[axis]}"


def check(condition: bool, comm: MPI.Comm, message: str) -> None:
    """Abort all ranks when a verification check fails."""
    if not condition:
        print(f"ERROR: {message}", flush=True)
        comm.Abort(1)


comm = MPI.COMM_WORLD.Dup()
rank = comm.Get_rank()
nranks = comm.Get_size()

device = cp.cuda.Device(rank % cp.cuda.runtime.getDeviceCount())
device.use()

# Initialize the distributed runtime and configure cuTensorNet with the same communicator.
nvmath.distributed.initialize(
    device_id=device.id, process_group=comm, backends=["nccl"]
)

handle = cutn.create()
options = DecompositionOptions(handle=handle, blocking="auto")
try:
    cutn.distributed_reset_configuration(handle, *get_mpi_comm_pointer(comm))

    # Block sizes of undistributed modes do not affect the layout; use the extent.
    col_major = ProcessGrid.Layout.COL_MAJOR
    if nranks == 4:
        # Split Theta over a 2x2 grid spanning modes u and x.
        theta_grid = (2, 1, 1, 2, 1, 1)
        theta_blocks = (BS, D, CHI, BS, D, CHI)
    else:
        # Use a one-dimensional grid over mode u for other process counts.
        theta_grid = (nranks, 1, 1, 1, 1, 1)
        theta_blocks = (BS, D, CHI, D, D, CHI)
    theta_dist = BlockCyclic(ProcessGrid(shape=theta_grid, layout=col_major), theta_blocks)
    # Split X over x and Y over u; keep the shared mode g undistributed.
    x_dist = BlockCyclic(ProcessGrid(shape=(1, nranks, 1, 1), layout=col_major), (CHI, BS, D, D))
    y_dist = BlockCyclic(ProcessGrid(shape=(1, nranks, 1, 1), layout=col_major), (D, BS, D, CHI))
    # The operands of the contraction: B is split along u in round-robin blocks, C along x
    # in one contiguous block per process; the contracted bond i stays whole.
    b_dist = BlockCyclic(ProcessGrid(shape=(1, nranks, 1, 1), layout=col_major), (CHI_T, BS, D, CHI))
    c_dist = BlockCyclic(
        ProcessGrid(shape=(1, nranks, 1, 1), layout=col_major), (CHI_T, -(-D // nranks), D, CHI)
    )
    b_shape = c_shape = (CHI_T, D, D, CHI)
    theta_shape = (D, D, CHI, D, D, CHI)
    x_shape = (CHI, D, D, D)
    y_shape = (D, D, D, CHI)

    # Form Theta = sum_i B[i,u,v,a] C[i,x,y,b] with the free function: every process passes
    # its shards of B and C, each with its distribution, and receives its shard of Theta together with
    # the distribution requested by ``out`` (which is always required).
    theta, _ = contract(
        "iuva,ixyb->uvaxyb",
        (make_shard(1, b_dist, b_shape, rank), b_dist),
        (make_shard(2, c_dist, c_shape, rank), c_dist),
        out=(None, theta_dist),
        options=NetworkOptions(blocking="auto"),
    )

    # Display the global indices owned along selected modes on each rank.
    ownership = ", ".join((
        describe_mode(theta_dist, theta_shape, rank, 0, "Theta.u"),
        describe_mode(x_dist, x_shape, rank, 1, "X.x"),
        describe_mode(y_dist, y_shape, rank, 1, "Y.u"),
    ))
    for r in range(nranks):
        if r == rank:
            print(f"rank {rank}: {ownership}", flush=True)
        comm.Barrier()
    if rank == 0:
        print(
            f"Theta{theta_shape} over grid {theta_grid}; "
            f"local shard {tuple(theta.shape)}; "
            f"bond swap keeps g = {D} of {D * D * CHI} singular values",
            flush=True,
        )

    # Compute the distributed truncated SVD; the factors are local shards.
    (x_res, _), s_res, (y_res, _), info = decompose(
        "uvaxyb->axyg,guvb",
        (theta, theta_dist), out_left=x_dist, out_right=y_dist,
        # Distributed SVD requires algorithm='gesvdp' (SVDMethod defaults to 'gesvd').
        method=SVDMethod(algorithm="gesvdp", max_extent=D),
        options=options,
        return_info=True,
    )

    # Theta has no replica layers, so each rank's shard is counted exactly once in the sums below.
    theta_norm2 = comm.allreduce(float(cp.sum(theta ** 2)), op=MPI.SUM)

    def absorb(x_local, s, y_local, kept, power_in_x):
        """Apply the singular values to the local factor shards: ``s**power_in_x`` into X and
        ``s**(1 - power_in_x)`` into Y.

        ``s`` is replicated on every rank, so each rank picks the entries at the global
        indices of the shared mode g that it holds, which ``owned_indices`` gives for the
        distribution of each factor (g is mode 3 of X and mode 0 of Y).
        """
        g_x = cp.asarray(owned_indices(x_dist, (CHI, D, D, kept), rank)[3])
        g_y = cp.asarray(owned_indices(y_dist, (kept, D, D, CHI), rank)[0])
        x_scaled = cp.asfortranarray(x_local * s[g_x] ** power_in_x)
        y_scaled = cp.asfortranarray(y_local * (s[g_y] ** (1.0 - power_in_x)).reshape(-1, 1, 1, 1))
        return x_scaled, y_scaled

    def relative_residual2(product):
        """||Theta - X s Y||^2 / ||Theta||^2 for this rank's shard of the product X s Y.

        The product is formed by the distributed contraction directly in Theta's
        distribution, so every rank compares its shard of it with its shard of Theta and
        no factor is gathered.
        """
        return comm.allreduce(float(cp.sum((product - theta) ** 2)), op=MPI.SUM) / theta_norm2

    # Reconstruct with the free function, which plans and executes in one call.
    x_scaled, y_scaled = absorb(x_res, s_res, y_res, D, 1.0)
    residual = relative_residual2(contract(
        "axyg,guvb->uvaxyb", (x_scaled, x_dist), (y_scaled, y_dist), out=(None, theta_dist),
        options=NetworkOptions(blocking="auto"),
    )[0])
    if rank == 0:
        print(
            f"truncation: relative residual^2 = {residual:.6f}, "
            f"reported discarded weight = {info.discarded_weight:.6f}",
            flush=True,
        )
    check(abs(residual - info.discarded_weight) < 1e-8, comm,
          "reconstruction residual inconsistent with the reported discarded weight")

    # Value-based truncation: rel_cutoff discards sigma < rel_cutoff *
    # sigma_max. The realized extent k is s.shape[0] (also info.reduced_extent);
    # the local factors carry it along the shared mode g, which is owned by a
    # single rank here (process-grid extent 1). Choose the cutoff between the
    # 4th and 5th retained singular values.
    k_target = 4
    s_kept = cp.asnumpy(s_res)
    rel_cutoff = 0.5 * (s_kept[k_target - 1] + s_kept[k_target]) / s_kept[0]
    (x_cut, _), s_cut, (y_cut, _), info_cut = decompose(
        "uvaxyb->axyg,guvb",
        (theta, theta_dist), out_left=x_dist, out_right=y_dist,
        method=SVDMethod(algorithm="gesvdp", rel_cutoff=rel_cutoff),
        options=options,
        return_info=True,
    )
    kred = s_cut.shape[0]
    if rank == 0:
        print(
            f"value-based: rel_cutoff = {rel_cutoff:.3e} -> "
            f"reduced extent {kred} (info: {int(info_cut.reduced_extent)})",
            flush=True,
        )

    # Reconstruct with a stateful object: contract, then reuse the network with new operands
    # of the same shapes and distributions. Absorbing sqrt(s) into both factors
    # instead of s into X changes only the operand values, and must give the same product.
    x_scaled, y_scaled = absorb(x_cut, s_cut, y_cut, kred, 1.0)
    with Network(
        "axyg,guvb->uvaxyb", (x_scaled, x_dist), (y_scaled, y_dist), out=(None, theta_dist),
        options=NetworkOptions(blocking="auto"),
    ) as reconstruction:
        residual_cut = relative_residual2(reconstruction.contract()[0])

        x_split, y_split = absorb(x_cut, s_cut, y_cut, kred, 0.5)
        reconstruction.reset_operands(x_split, y_split)
        residual_split = relative_residual2(reconstruction.contract()[0])
    if rank == 0:
        print(
            f"value-based, plan reuse: s absorbed into X gives residual^2 {residual_cut:.6f}, "
            f"sqrt(s) split over X and Y gives {residual_split:.6f}",
            flush=True,
        )
    check(abs(residual_split - residual_cut) < 1e-10, comm,
          "the product depends on how the singular values are absorbed into the factors")
    if rank == 0:
        print(
            f"value-based: relative residual^2 = {residual_cut:.6f}, "
            f"reported discarded weight = {info_cut.discarded_weight:.6f}",
            flush=True,
        )
    check(kred == k_target == int(info_cut.reduced_extent), comm,
          f"value-based truncation kept {kred} values, expected {k_target}")
    check(abs(residual_cut - info_cut.discarded_weight) < 1e-8, comm,
          "value-based reconstruction inconsistent with the reported discarded weight")
    if rank == 0:
        print("Distributed truncated SVD is consistent with its reconstruction.", flush=True)

    # The tensor is small, so the singular values can also be compared with an SVD on a
    # single GPU: redistribute Theta to a replicated layout (a full copy on every process).
    theta_full = redistribute(theta, theta_dist, FullyReplicated())
    # The contraction that formed Theta is checked the same way, against the full operands.
    theta_ref = cp.einsum("iuva,ixyb->uvaxyb", full_tensor(1, b_shape), full_tensor(2, c_shape))
    theta_err = float(cp.max(cp.abs(theta_full - theta_ref)))
    if rank == 0:
        print(f"single-GPU cross-check: max|Theta - reference contraction| = {theta_err:.3e}", flush=True)
    check(theta_err < 1e-12 * float(cp.max(cp.abs(theta_ref))), comm,
          f"the distributed contraction deviates from the single-GPU reference: {theta_err:.3e}")
    theta_mat = cp.ascontiguousarray(theta_full.transpose(2, 3, 4, 0, 1, 5)).reshape(CHI * D * D, D * D * CHI)
    s_ref = cp.asnumpy(cp.linalg.svd(theta_mat, compute_uv=False))
    s_err = float(np.max(np.abs(cp.asnumpy(s_res) - s_ref[:D])))
    s_err_cut = float(np.max(np.abs(cp.asnumpy(s_cut) - s_ref[:kred])))
    # ||Theta - X s Y||^2 / ||Theta||^2 equals the relative weight of the discarded singular values.
    expected = float(np.sum(s_ref[D:] ** 2)) / theta_norm2
    expected_cut = float(np.sum(s_ref[kred:] ** 2)) / theta_norm2
    if rank == 0:
        print(f"single-GPU cross-check: max|s - s_ref| = {s_err:.3e} (value-based: {s_err_cut:.3e})", flush=True)
        print(
            f"single-GPU cross-check: reference residual^2 = {expected:.6f} "
            f"(value-based: {expected_cut:.6f})",
            flush=True,
        )
    check(s_err < 1e-10 * s_ref[0] and s_err_cut < 1e-10 * s_ref[0], comm,
          f"singular values deviate from the single-GPU SVD: {s_err:.3e}, {s_err_cut:.3e}")
    check(abs(residual - expected) < 1e-8 and abs(residual_cut - expected_cut) < 1e-8, comm,
          "reconstruction residual inconsistent with the single-GPU spectrum")
    if rank == 0:
        print("Distributed truncated SVD matches the single-GPU reference.", flush=True)
    comm.Barrier()
finally:
    cutn.destroy(handle)
    nvmath.distributed.finalize()
    comm.Free()
