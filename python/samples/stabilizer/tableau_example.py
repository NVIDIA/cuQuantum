# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""TableauEnsemble tour: stabilizer-state simulation of many independent tableaus.

Each section is self-contained; the stim cross-checks need ``pip install stim``.
"""

import argparse

import numpy as np
import stim

from cuquantum.stabilizer import Circuit, TableauEnsemble


def bell_pair(num_tableaus, seed):
    """Sampled measurement outcomes: perfectly correlated, individually fair."""
    circ = Circuit("H 0\nCX 0 1\nM 0 1\n")
    ens = TableauEnsemble.from_circuit(circ, num_tableaus, package="numpy", seed=seed)
    ens.apply_circuit(circ)
    m = ens.get_measurement_bits(bit_packed=False)  # (num_measurements, num_tableaus)
    print("== Bell pair")
    print(f"  rows agree in every tableau: {bool((m[0] == m[1]).all())}")
    print(f"  fraction of 1s on qubit 0:   {m[0].mean():.3f} (expect ~0.5)")


def inverse_tableau(seed):
    """The ensemble stores the inverse tableau; compare it with stim bit for bit."""
    text = "H 0\nS 1\nCX 0 1\nCZ 1 2\nS_DAG 2\nH 2\n"
    n = 3
    ens = TableauEnsemble(n, 1, package="numpy", seed=seed)
    ens.apply_measurement_free_circuit(Circuit(text))
    x, z, s = ens.get_tableau_bits(bit_packed=False)  # [tableau, generator, qubit]

    t = stim.Tableau.from_circuit(stim.Circuit(text)).inverse()
    print("== Inverse tableau vs stim")
    for i in range(n):
        for label, g, p in (("X", i, t.x_output(i)), ("Z", i + n, t.z_output(i))):
            xs, zs = p.to_numpy()
            ok = (x[0, g] == xs).all() and (z[0, g] == zs).all() and s[0, g] == (p.sign == -1)
            print(f"  U^dag {label}{i} U = {str(p):>6}   match={bool(ok)}")


def circuit_in_parts(num_tableaus, seed):
    """Apply a circuit in pieces: later rows via first_row, a distinct seed per part."""
    whole = Circuit("H 0\nCX 0 1\nM 0\nX_ERROR(0.1) 1\nM 1\n")
    a = TableauEnsemble.from_circuit(whole, num_tableaus, package="numpy", seed=seed)
    a.apply_circuit(whole, seed=1)

    b = TableauEnsemble.from_circuit(whole, num_tableaus, package="numpy", seed=seed)
    b.apply_measurement_free_circuit(Circuit("H 0\nCX 0 1\n"), seed=2)
    p1 = Circuit("M 0\n")
    b.apply_circuit(p1, seed=3, first_row=0)
    b.apply_circuit(Circuit("X_ERROR(0.1) 1\nM 1\n"), seed=4, first_row=p1.num_measurements)

    ma, mb = (e.get_measurement_bits(bit_packed=False) for e in (a, b))
    print("== Circuit applied whole vs in parts")
    for name, m in (("whole", ma), ("parts", mb)):
        print(f"  {name}: disagreement rate between the two measurements = {(m[0] ^ m[1]).mean():.3f} (expect ~0.1)")


def masked_tableaus(num_tableaus, seed):
    """Deactivate tableaus: masked ones keep their state and measurement rows."""
    circ = Circuit("X 0\nM 0\n")
    ens = TableauEnsemble.from_circuit(circ, num_tableaus, package="numpy", seed=seed)
    active = np.arange(num_tableaus) % 2 == 0
    ens.set_mask(active)
    ens.apply_circuit(circ)
    m = ens.get_measurement_bits(bit_packed=False)[0]
    print("== Masked tableaus")
    print(f"  active tableaus measured 1: {bool(m[active].all())}; masked stayed 0: {bool(not m[~active].any())}")


def ghz_with_noise(num_tableaus, num_qubits, seed):
    """GHZ state under depolarizing noise: outcome parity flips with the error rate."""
    lines = ["H 0"] + [f"CX {q} {q + 1}" for q in range(num_qubits - 1)]
    lines += [f"DEPOLARIZE1(0.01) {q}" for q in range(num_qubits)]
    lines.append("M " + " ".join(str(q) for q in range(num_qubits)))
    circ = Circuit("\n".join(lines) + "\n")
    ens = TableauEnsemble.from_circuit(circ, num_tableaus, package="numpy", seed=seed)
    ens.apply_circuit(circ)
    m = ens.get_measurement_bits(bit_packed=False)
    unanimous = (m == m[0]).all(axis=0).mean()
    print(f"== {num_qubits}-qubit GHZ with 1% depolarizing noise")
    print(f"  fraction of tableaus with all outcomes equal: {unanimous:.3f}")


def main():
    ap = argparse.ArgumentParser(description="TableauEnsemble tour")
    ap.add_argument("--tableaus", type=int, default=4096)
    ap.add_argument("--qubits", type=int, default=16, help="GHZ size")
    ap.add_argument("--seed", type=int, default=0)
    ns = ap.parse_args()

    bell_pair(ns.tableaus, ns.seed)
    inverse_tableau(ns.seed)
    circuit_in_parts(ns.tableaus, ns.seed)
    masked_tableaus(ns.tableaus, ns.seed)
    ghz_with_noise(ns.tableaus, ns.qubits, ns.seed)


if __name__ == "__main__":
    main()
