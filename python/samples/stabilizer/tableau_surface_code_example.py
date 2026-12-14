# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Surface-code memory on a TableauEnsemble, with detection events from the GF(2) product.

The tableau simulator records measurements only; ``DETECTOR`` and
``OBSERVABLE_INCLUDE`` are annotations. Detector and observable parities are the
GF(2) product of a CSR matrix (one row per detector, columns = measurement rows)
with the measurement table, and detection events are those parities XORed with
the parities of a noiseless reference run — the same convention as stim's
detector sampler, which this script compares against.
"""

import argparse
import time

import cupy as cp
import numpy as np
import stim

from cuquantum.bindings import custabilizer as custab
from cuquantum.stabilizer import Circuit, TableauEnsemble


def record_matrix(circuit: stim.Circuit):
    """CSR rows for every DETECTOR, then every OBSERVABLE_INCLUDE, over absolute measurement rows."""
    detectors, observables, num_measurements = [], {}, 0
    for inst in circuit.flattened():
        name = inst.name
        if name in ("DETECTOR", "OBSERVABLE_INCLUDE"):
            rows = [num_measurements + t.value for t in inst.targets_copy() if t.is_measurement_record_target]
            if name == "DETECTOR":
                detectors.append(rows)
            else:
                observables.setdefault(int(inst.gate_args_copy()[0]), []).extend(rows)
        elif name.startswith("M"):  # M, MX, MY, MR, MRX, MRY, MZ, MRZ, MPP
            num_measurements += len(inst.targets_copy())
    rows = detectors + [observables[k] for k in sorted(observables)]
    offsets = np.zeros(len(rows) + 1, dtype=np.uint64)
    offsets[1:] = np.cumsum([len(r) for r in rows])
    cols = np.array([c for r in rows for c in r], dtype=np.uint64)
    return offsets, cols, len(detectors), len(observables), num_measurements


def gf2_product(handle, offsets, cols, m_table, num_measurements, out, beta):
    """out (= or ^=) A @ m_table over GF(2); m_table/out are bit-packed cupy (rows, stride) uint8."""
    d_off, d_cols = cp.asarray(offsets), cp.asarray(cols)
    custab.gf2_sparse_dense_matrix_multiply(
        handle, len(offsets) - 1, out.shape[1] * 8, num_measurements, len(cols),
        d_cols.data.ptr, d_off.data.ptr, m_table.data.ptr, beta, out.data.ptr, 0,
    )


def main():
    ap = argparse.ArgumentParser(description="Surface-code memory on a TableauEnsemble")
    ap.add_argument("--distance", type=int, default=5)
    ap.add_argument("--rounds", type=int, default=None)
    ap.add_argument("--prob", type=float, default=0.002)
    ap.add_argument("--tableaus", type=int, default=4096)
    ap.add_argument("--seed", type=int, default=0)
    ns = ap.parse_args()
    rounds = ns.distance if ns.rounds is None else ns.rounds

    noisy = stim.Circuit.generated(
        "surface_code:rotated_memory_z",
        distance=ns.distance,
        rounds=rounds,
        after_clifford_depolarization=ns.prob,
        before_round_data_depolarization=ns.prob,
        before_measure_flip_probability=ns.prob,
    )
    clean = noisy.without_noise()
    offsets, cols, num_det, num_obs, nm = record_matrix(noisy)
    assert nm == noisy.num_measurements and num_det == noisy.num_detectors

    circ_noisy, circ_clean = Circuit(noisy), Circuit(clean)
    R = ns.tableaus

    t0 = time.time()
    run = TableauEnsemble.from_circuit(circ_noisy, R, package="cupy", seed=ns.seed)
    ref = TableauEnsemble.from_circuit(circ_clean, R, package="cupy", seed=ns.seed + 1)
    run.apply_circuit(circ_noisy)
    ref.apply_circuit(circ_clean)
    cp.cuda.Device().synchronize()
    t_sim = time.time() - t0

    # Detection events: parities of the noisy run XOR parities of the noiseless reference.
    stride = run.get_measurement_bits().shape[1]
    events = cp.zeros((num_det + num_obs, stride), dtype=cp.uint8)
    gf2_product(run.handle, offsets, cols, run.get_measurement_bits(), nm, events, beta=0)
    gf2_product(run.handle, offsets, cols, ref.get_measurement_bits(), nm, events, beta=1)
    cp.cuda.Device().synchronize()
    t_all = time.time() - t0
    ev = np.unpackbits(events.get(), axis=1, bitorder="little")[:, :R].astype(bool)
    det_rate = ev[:num_det].mean()
    log_err = ev[num_det:].any(axis=0).mean()

    print(f"d={ns.distance} rounds={rounds} p={ns.prob} tableaus={R} "
          f"qubits={circ_noisy.num_qubits} measurements={nm} detectors={num_det}")
    print(f"cuStabilizer: detector fire rate {det_rate:.4f}, logical error rate {log_err:.4f}, "
          f"{t_sim:.2f}s simulate + {t_all - t_sim:.2f}s detectors")

    t0 = time.time()
    sampler = noisy.compile_detector_sampler(seed=ns.seed)
    dets, obs = sampler.sample(R, separate_observables=True)
    t_stim = time.time() - t0
    print(f"stim (frame sampler): detector fire rate {dets.mean():.4f}, "
          f"logical error rate {obs.any(axis=1).mean():.4f}, {t_stim:.2f}s")


if __name__ == "__main__":
    main()
