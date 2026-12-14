# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for cuquantum.stabilizer.TableauEnsemble against stim."""

import numpy as np
import pytest
import stim
from nvmath.memory import MemoryPointer

try:
    import cupy as cp
except ImportError:  # pragma: no cover
    cp = None

from cuquantum.bindings import custabilizer as custab
from cuquantum.stabilizer import Circuit, Options, TableauEnsemble

pytestmark = pytest.mark.custabilizer

# Clifford gates the parser accepts (circuit/instruction_spec.h).
CLIFFORD_1Q = ["H", "S", "S_DAG", "H_XY", "SQRT_X", "SQRT_X_DAG", "SQRT_Y", "SQRT_Y_DAG", "X", "Y", "Z", "I"]
CLIFFORD_2Q = ["CX", "CY", "CZ"]


def random_clifford(num_qubits: int, depth: int, rng: np.random.Generator) -> str:
    lines = []
    for _ in range(depth):
        for q in range(num_qubits):
            lines.append(f"{rng.choice(CLIFFORD_1Q)} {q}")
        order = rng.permutation(num_qubits)
        for a, b in zip(order[::2], order[1::2]):
            lines.append(f"{rng.choice(CLIFFORD_2Q)} {a} {b}")
    return "\n".join(lines) + "\n"


def stim_inverse_tableau(text: str, num_qubits: int):
    """(x, z, s) of the inverse tableau in cuStabilizer's generator order."""
    t = stim.Tableau.from_circuit(stim.Circuit(text)).inverse()
    n = num_qubits
    x = np.zeros((2 * n, n), dtype=np.uint8)
    z = np.zeros((2 * n, n), dtype=np.uint8)
    s = np.zeros(2 * n, dtype=np.uint8)
    for i in range(n):
        for g, p in ((i, t.x_output(i)), (i + n, t.z_output(i))):
            xs, zs = p.to_numpy()
            x[g, : len(xs)] = xs
            z[g, : len(zs)] = zs
            s[g] = p.sign == -1
    return x, z, s


def expect_identity(x, z, s, n):
    eye = np.eye(n, dtype=np.uint8)
    assert (x[:, :n, :] == eye).all() and (x[:, n:, :] == 0).all()
    assert (z[:, n:, :] == eye).all() and (z[:, :n, :] == 0).all()
    assert not s.any()


@pytest.mark.parametrize("num_qubits", [1, 5, 33])
def test_initialize_is_identity(num_qubits):
    ens = TableauEnsemble(num_qubits, 3, package="numpy")
    x, z, s = ens.get_tableau_bits(bit_packed=False)
    assert x.shape == (3, 2 * num_qubits, num_qubits)
    expect_identity(x, z, s, num_qubits)


@pytest.mark.parametrize("num_qubits", [2, 31, 33, 65])
def test_clifford_matches_stim(num_qubits):
    rng = np.random.default_rng(num_qubits)
    text = random_clifford(num_qubits, 6, rng)
    ens = TableauEnsemble(num_qubits, 2, package="numpy")
    ens.apply_measurement_free_circuit(Circuit(text))
    x, z, s = ens.get_tableau_bits(bit_packed=False)
    rx, rz, rs = stim_inverse_tableau(text, num_qubits)
    for r in range(2):
        np.testing.assert_array_equal(x[r], rx)
        np.testing.assert_array_equal(z[r], rz)
        np.testing.assert_array_equal(s[r], rs)


def test_known_small_tableau():
    # U = H S: U^dag X U = Z (+), U^dag Z U = -Y
    ens = TableauEnsemble(1, 1, package="numpy")
    ens.apply_measurement_free_circuit(Circuit("S 0\nH 0\n"))
    x, z, s = ens.get_tableau_bits(bit_packed=False)
    assert (x[0, 0, 0], z[0, 0, 0], s[0, 0]) == (0, 1, 0)
    assert (x[0, 1, 0], z[0, 1, 0], s[0, 1]) == (1, 1, 1)


def test_gate_identities():
    # CY = S_t CX S_t^dag; S_DAG^2 = Z; MZ is M. Deterministic on |0..0>, so bit for bit.
    for lhs, rhs in (("H 0\nCY 0 1\n", "H 0\nS_DAG 1\nCX 0 1\nS 1\n"),
                     ("H 0\nS_DAG 0\nS_DAG 0\n", "H 0\nZ 0\n")):
        a, b = TableauEnsemble(2, 2, package="numpy"), TableauEnsemble(2, 2, package="numpy")
        a.apply_measurement_free_circuit(Circuit(lhs))
        b.apply_measurement_free_circuit(Circuit(rhs))
        for u, v in zip(a.get_tableau_bits(bit_packed=False), b.get_tableau_bits(bit_packed=False)):
            np.testing.assert_array_equal(u, v)
    circ = Circuit("X 0\nY 1\nZ 2\nMZ 0 1 2\n")
    ens = TableauEnsemble.from_circuit(circ, num_tableaus=5, package="numpy")
    ens.apply_circuit(circ)
    np.testing.assert_array_equal(ens.get_measurement_bits(bit_packed=False),
                                  np.array([[1] * 5, [1] * 5, [0] * 5], dtype=np.uint8))


@pytest.mark.parametrize("num_tableaus", [65536, 70000])
def test_tableau_count_beyond_grid_y(num_tableaus):
    circ = Circuit("H 0\nCX 0 1\nX 2\nM 0 1 2\n")
    ens = TableauEnsemble.from_circuit(circ, num_tableaus=num_tableaus, package="numpy", seed=5)
    ens.apply_circuit(circ)
    m = ens.get_measurement_bits(bit_packed=False)
    assert m.shape == (3, num_tableaus)
    np.testing.assert_array_equal(m[0], m[1])
    assert (m[2] == 1).all()
    assert 0.4 < m[0].mean() < 0.6


def test_deterministic_measurement_and_detector_annotation():
    circ = Circuit("H 0\nCX 0 1\nM 0 1\nDETECTOR rec[-1] rec[-2]\n")
    ens = TableauEnsemble.from_circuit(circ, num_tableaus=70, package="numpy", seed=1)
    assert ens.num_measurements == 2  # DETECTOR is an annotation: no row
    ens.apply_circuit(circ)
    m = ens.get_measurement_bits(bit_packed=False)
    assert m.shape == (2, 70)
    np.testing.assert_array_equal(m[0], m[1])
    assert 0 < m[0].sum() < 70  # fair bit, not all equal


@pytest.mark.parametrize("measurement_free", [False, True])
def test_seed_reproducibility(measurement_free):
    noise, readout = Circuit("X_ERROR(0.5) 0\n"), Circuit("M 0\n")

    def sample(constructor_seed, apply_seed=None):
        e = TableauEnsemble(1, 256, num_measurements=1, package="numpy", seed=constructor_seed)
        apply = e.apply_measurement_free_circuit if measurement_free else e.apply_circuit
        results = []
        for _ in range(2):
            e.initialize()
            apply(noise, seed=apply_seed)
            e.apply_circuit(readout, seed=0)
            results.append(e.get_measurement_bits(bit_packed=False))
        return np.stack(results)

    np.testing.assert_array_equal(sample(3, 7), sample(4, 7))
    assert not np.array_equal(sample(3, 7), sample(3, 8))
    sequence = sample(3)
    np.testing.assert_array_equal(sequence, sample(3))
    assert not np.array_equal(sequence, sample(4))
    assert not np.array_equal(sequence[0], sequence[1])


def test_measurement_in_parts_with_first_row():
    whole = Circuit("H 0\nCX 0 1\nM 0\nM 1\nX_ERROR(1) 1\nM 1\n")
    a = TableauEnsemble.from_circuit(whole, num_tableaus=40, package="numpy", seed=3)
    a.apply_circuit(whole, seed=7)
    b = TableauEnsemble.from_circuit(whole, num_tableaus=40, package="numpy", seed=3)
    b.apply_measurement_free_circuit(Circuit("H 0\nCX 0 1\n"), 7, None)
    b.apply_circuit(Circuit("M 0\n"), seed=7)
    b.apply_circuit(Circuit("M 1\n"), 8, None, first_row=1)
    b.apply_circuit(Circuit("X_ERROR(1) 1\nM 1\n"), seed=9, first_row=2)
    for m in (a.get_measurement_bits(bit_packed=False), b.get_measurement_bits(bit_packed=False)):
        assert m.shape == (3, 40)
        np.testing.assert_array_equal(m[0], m[1])
        np.testing.assert_array_equal(m[2], 1 - m[1])
        assert 0 < m[0].sum() < 40
    # Without first_row a second call overwrites from row 0.
    c = TableauEnsemble(2, 40, num_measurements=2, package="numpy")
    c.apply_circuit(Circuit("X_ERROR(1) 0\nM 0\n"))
    c.apply_circuit(Circuit("M 1\n"))
    np.testing.assert_array_equal(c.get_measurement_bits(bit_packed=False), np.zeros((2, 40), dtype=np.uint8))
    with pytest.raises(ValueError):
        c.apply_circuit(Circuit("M 0 1\n"), first_row=1)


def test_mask_leaves_tableaus_untouched():
    n, R = 3, 40
    ens = TableauEnsemble(n, R, package="numpy", num_measurements=n)
    mask = np.arange(R) % 2 == 0
    ens.set_mask(mask)
    np.testing.assert_array_equal(ens.get_mask(), mask)
    ens.set_input_tables(m=np.ones((n, R), dtype=np.uint8), bit_packed=False)
    ens.apply_circuit(Circuit("M 0 1 2\n"))
    # Active outcomes become zero; inactive outcomes retain their sentinels.
    x, z, s = ens.get_tableau_bits(bit_packed=False)
    expect_identity(x, z, s, n)
    m = ens.get_measurement_bits(bit_packed=False)
    np.testing.assert_array_equal(m, np.broadcast_to(~mask, (n, R)))
    # Now a state change on active tableaus only.
    ens.apply_measurement_free_circuit(Circuit("H 0\n"))
    x, _, _ = ens.get_tableau_bits(bit_packed=False)
    assert (x[mask, 0, 0] == 0).all()
    assert (x[~mask, 0, 0] == 1).all()


def test_mask_from_herald_records():
    # Lost qubits are heralded into rows 0 and 1; MASK_AND on the inverted records keeps the
    # tableaus with neither lost. Later rows of the dropped tableaus stay untouched.
    circ = Circuit("LOSS1(0.5) 0\nLOSS1(0.5) 1\nHERALD_LOSS_EVENT 0 1\nMASK_AND !rec[-1]\nMASK_AND !rec[-2]\nX_ERROR(1) 2\nM 2\n")
    ens = TableauEnsemble.from_circuit(circ, num_tableaus=70, package="numpy", seed=3)
    ens.apply_circuit(circ)
    m = ens.get_measurement_bits(bit_packed=False)
    kept = (m[0] == 0) & (m[1] == 0)
    np.testing.assert_array_equal(ens.get_mask(), kept)
    np.testing.assert_array_equal(m[2], kept)
    assert 5 < kept.sum() < 40


def test_loss_flags_and_readout():
    # LOSS1(1) marks qubit 0 lost: M records lost_readout (0), HERALD_LOSS_EVENT
    # records 1, LOSS_RESET clears the flag and reloads |0>.
    circ = Circuit("H 0\nLOSS1(1) 0\nM 0\nHERALD_LOSS_EVENT 0\nLOSS_RESET 0\nHERALD_LOSS_EVENT 0\nM 0\n")
    ens = TableauEnsemble.from_circuit(circ, num_tableaus=40, package="numpy", seed=2)
    assert ens.has_leakage_loss and ens.num_measurements == 4
    ens.apply_circuit(Circuit("H 0\nLOSS1(1) 0\n"))
    np.testing.assert_array_equal(ens.get_loss_bits(bit_packed=False), np.ones((1, 40), dtype=np.uint8))
    assert not ens.get_leakage_bits(bit_packed=False).any()
    ens.apply_circuit(Circuit("M 0\nHERALD_LOSS_EVENT 0\nLOSS_RESET 0\nHERALD_LOSS_EVENT 0\nM 0\n"))
    m = ens.get_measurement_bits(bit_packed=False)
    np.testing.assert_array_equal(m, np.array([[0] * 40, [1] * 40, [0] * 40, [0] * 40], dtype=np.uint8))
    assert not ens.get_loss_bits(bit_packed=False).any()
    with pytest.raises(ValueError):
        TableauEnsemble(1, 1, package="numpy", num_measurements=1).apply_circuit(Circuit("LOSS1(1) 0\nM 0\n"))


def test_initialize_clears_flags_of_selected_tableaus():
    n, R = 3, 40
    ens = TableauEnsemble(n, R, package="numpy", num_measurements=1, leakage_loss=True)
    ens.apply_circuit(Circuit("LEAKAGE_MARK1(1) 0\nLOSS1(1) 2\nH 1\n"))
    sel = np.arange(R) % 2 == 0
    ens.set_mask(sel)
    ens.initialize()
    leaked = ens.get_leakage_bits(bit_packed=False)
    lost = ens.get_loss_bits(bit_packed=False)
    np.testing.assert_array_equal(leaked[0], ~sel)
    np.testing.assert_array_equal(lost[2], ~sel)
    assert not leaked[1:].any() and not lost[:2].any()
    x, _, _ = ens.get_tableau_bits(bit_packed=False)
    np.testing.assert_array_equal(x[:, 1, 1], sel)  # H undone where selected, kept elsewhere
    ens.set_mask(None)
    ens.initialize()
    assert not ens.get_leakage_bits(bit_packed=False).any() and not ens.get_loss_bits(bit_packed=False).any()


@pytest.mark.parametrize("bit_packed", [True, False])
def test_cupy_package_returns_cupy(bit_packed):
    if cp is None:
        pytest.skip("cupy required")
    ens = TableauEnsemble(2, 5, package="cupy", num_measurements=1)
    ens.apply_circuit(Circuit("M 0\n"))
    x, z, s = ens.get_tableau_bits(bit_packed=bit_packed)
    m = ens.get_measurement_bits(bit_packed=bit_packed)
    assert all(isinstance(a, cp.ndarray) for a in (x, z, s, m))
    if not bit_packed:
        assert m.shape == (1, 5)
        assert x.shape == (5, 4, 2)


def test_rejects_mismatched_circuit():
    ens = TableauEnsemble(1, 2, package="numpy")
    with pytest.raises(ValueError):
        ens.apply_measurement_free_circuit(Circuit("H 3\n"))
    with pytest.raises(ValueError):
        ens.apply_circuit(Circuit("M 0\n"))  # no measurement rows
    with pytest.raises(custab.cuStabilizerError) as exc:
        ens.apply_measurement_free_circuit(Circuit("M 0\n"))
    assert exc.value.status == custab.Status.INVALID_VALUE
    with pytest.raises(TypeError):
        ens.apply_circuit(Circuit(""), 0, 0, 0)  # first_row must be a keyword
    with pytest.raises(TypeError):
        ens.initialize(None)  # stream must be a keyword
    with pytest.raises(TypeError):
        ens.set_mask(None, None)


def identity_unpacked(R, n):
    x = np.zeros((R, 2 * n, n), dtype=np.uint8)
    z = np.zeros((R, 2 * n, n), dtype=np.uint8)
    for i in range(n):
        x[:, i, i] = 1
        z[:, n + i, i] = 1
    return x, z, np.zeros((R, 2 * n), dtype=np.uint8)


def test_apply_is_apply_circuit():
    assert TableauEnsemble.apply is TableauEnsemble.apply_circuit


def test_user_tables_bit_packed_cupy_are_used_in_place():
    if cp is None:
        pytest.skip("cupy required")
    R, n = 40, 3
    ts, ss, es = 2 * n * ((n + 31) // 32) * 4, ((2 * n + 31) // 32) * 4, ((R + 31) // 32) * 4
    x, z = (cp.zeros((R, ts), dtype=cp.uint8) for _ in range(2))
    s = cp.zeros((R, ss), dtype=cp.uint8)
    m = cp.zeros((2, es), dtype=cp.uint8)
    mask = cp.full((es,), 0xFF, dtype=cp.uint8)
    ens = TableauEnsemble(n, R, num_measurements=2, x_table=x, z_table=z, s_table=s,
                          mask=mask, measurement_table=m, seed=0)
    assert ens.operands_package == "cupy" and ens.tableau_stride == ts
    assert ens.sign_stride == ss and ens.ensemble_stride == es
    assert not x.any()                     # user tables are taken as the state, not initialized
    ens.initialize()
    assert x.any() and z.any()             # ... and written in place
    gx, gz, gs = ens.get_tableau_bits(bit_packed=False)
    ex, ez, es_ = identity_unpacked(R, n)
    np.testing.assert_array_equal(gx.get(), ex)
    np.testing.assert_array_equal(gz.get(), ez)
    np.testing.assert_array_equal(gs.get(), es_)
    ens.apply(Circuit("X 0\nM 0 1\n"))
    mm = np.unpackbits(m.get(), axis=1, bitorder="little")[:, :R]
    assert mm[0].all() and not mm[1].any()  # outcomes landed in the caller's table
    assert isinstance(ens.get_mask(), cp.ndarray) and bool(ens.get_mask().all())
    assert ens.get_mask(bit_packed=True).shape == (es,)
    s[:, 0] ^= cp.uint8(1)
    np.testing.assert_array_equal(ens.get_tableau_bits()[2].get(), s.get())
    for i in range(3):
        view = ens.get_tableau_bits()[i]
        saved = view.copy()
        view[...] ^= cp.uint8(1)
        np.testing.assert_array_equal(ens.get_tableau_bits()[i].get(), view.get())
        view[...] = saved


def test_user_tables_numpy_unpacked_are_copied():
    R, n = 33, 2
    x, z, s = identity_unpacked(R, n)
    s[:, n] = 1                                   # Z_0 with a minus sign: state |1> on qubit 0
    mask = np.arange(R) % 3 != 0
    m = np.zeros((1, R), dtype=np.uint8)
    ens = TableauEnsemble(n, R, num_measurements=1, x_table=x, z_table=z, s_table=s,
                          mask=mask, measurement_table=m, bit_packed=False, package="cupy")
    assert ens.operands_package == "numpy"       # the inputs decide
    np.testing.assert_array_equal(ens.get_mask(), mask)
    ens.apply(Circuit("M 0\n"))
    out = ens.get_measurement_bits(bit_packed=False)[0]
    assert isinstance(out, np.ndarray)
    assert out[mask].all() and not out[~mask].any()
    assert not m.any()                           # caller's array untouched: it was copied
    gx, gz, gs = ens.get_tableau_bits(bit_packed=False)
    np.testing.assert_array_equal(gs[mask, n], 1)


def test_set_input_tables_switches_package_and_validates():
    if cp is None:
        pytest.skip("cupy required")
    ens = TableauEnsemble(1, 5, num_measurements=1, package="numpy")
    ens.set_input_tables(m=cp.zeros((1, ens.ensemble_stride), dtype=cp.uint8))
    assert ens.operands_package == "cupy"
    with pytest.raises(ValueError):
        ens.set_input_tables(m=cp.zeros((2, ens.ensemble_stride), dtype=cp.uint8))
    with pytest.raises(ValueError):
        ens.set_input_tables(l=cp.zeros((2, ens.ensemble_stride), dtype=cp.uint8))  # no leakage
    with pytest.raises(ValueError):
        TableauEnsemble(1, 5, x_table=np.zeros((5, 4), dtype=np.uint8))          # x without z, s



@pytest.mark.parametrize("attach_in_constructor", [False, True])
def test_user_leakage_tables_preserve_both_planes(attach_in_constructor):
    n, R = 2, 40
    l = np.zeros((2 * n, R), dtype=np.uint8)
    l[0, 3], l[3, 35] = 1, 1
    kwargs = dict(leakage_loss=True, package="numpy")
    if attach_in_constructor:
        x, z, s = identity_unpacked(R, n)
        kwargs.update(x_table=x, z_table=z, s_table=s, leakage_table=l, bit_packed=False)
    ens = TableauEnsemble(n, R, **kwargs)
    if not attach_in_constructor:
        ens.set_input_tables(l=l, bit_packed=False)
    np.testing.assert_array_equal(ens.get_leakage_bits(False), l[:n])
    np.testing.assert_array_equal(ens.get_loss_bits(False), l[n:])


@pytest.mark.parametrize("package", ["numpy", "cupy"])
@pytest.mark.parametrize("bit_packed", [False, True])
def test_constructor_leakage_without_tableaus_preserves_input(package, bit_packed):
    if cp is None:
        pytest.skip("cupy required")
    n, R = 2, 40
    expected = np.zeros((2 * n, R), dtype=np.uint8)
    expected[0, 3], expected[3, 35] = 1, 1
    table = expected.copy()
    if bit_packed:
        table = np.packbits(np.pad(table, ((0, 0), (0, 24))), axis=1, bitorder="little")
    xp = np if package == "numpy" else cp
    table = xp.asarray(table)
    before = table.copy()
    ens = TableauEnsemble(n, R, leakage_table=table, bit_packed=bit_packed, package=package)
    np.testing.assert_array_equal(cp.asnumpy(table), cp.asnumpy(before))
    np.testing.assert_array_equal(cp.asnumpy(ens.get_leakage_bits(False)), expected[:n])
    np.testing.assert_array_equal(cp.asnumpy(ens.get_loss_bits(False)), expected[n:])
    expect_identity(*(cp.asnumpy(a) for a in ens.get_tableau_bits(False)), n)


@pytest.mark.parametrize("package", ["numpy", "cupy"])
def test_constructor_mask_initializes_all_tableaus(package):
    if cp is None:
        pytest.skip("cupy required")
    n, R = 2, 40
    xp = np if package == "numpy" else cp
    mask = xp.arange(R) % 2 == 0
    ens = TableauEnsemble(n, R, mask=mask, bit_packed=False, package=package)
    np.testing.assert_array_equal(cp.asnumpy(ens.get_mask()), cp.asnumpy(mask))
    ens.set_mask(None)
    expect_identity(*(cp.asnumpy(a) for a in ens.get_tableau_bits(False)), n)


@pytest.mark.parametrize("gate", ["CY", "ZCY"])
def test_deltakit_cy_propagates_leakage(gate):
    circuit = Circuit.from_deltakit_stim(f"LEAKAGE(1) 0\n{gate}(1, 0, 0, 0) 0 1\n")
    ens = TableauEnsemble.from_circuit(circuit, num_tableaus=40, package="numpy")
    ens.apply_circuit(circuit)
    assert ens.get_leakage_bits(False).all()
    assert not ens.get_loss_bits(False).any()


def test_noncontiguous_cupy_input_is_copied():
    if cp is None:
        pytest.skip("cupy required")
    ens = TableauEnsemble(1, 40, num_measurements=1)
    backing = cp.full((1, 2 * ens.ensemble_stride), 255, dtype=cp.uint8)
    m = backing[:, ::2]
    ens.set_input_tables(m=m)
    m[:] = 0
    assert bool((ens.get_measurement_bits() == 255).all())
    ens.apply_circuit(Circuit("X 0\nM 0\n"))
    assert not bool(m.any())


@pytest.mark.parametrize("package", ["numpy", "cupy"])
@pytest.mark.parametrize("supplied", ["none", "state", "all"])
def test_allocates_only_owned_tables(package, supplied):
    if cp is None:
        pytest.skip("cupy required")

    class Allocator:
        def __init__(self):
            self.sizes, self.buffers = [], []

        def memalloc(self, size):
            self.sizes.append(size)
            self.buffers.append(cp.cuda.alloc(size))
            return MemoryPointer(self.buffers[-1].ptr, size, None)

    allocator = Allocator()
    xp = np if package == "numpy" else cp
    # N=3, R=40: XYZ strides 24,24,4; ensemble stride 8; L has six rows.
    shapes = dict(x_table=(40, 24), z_table=(40, 24), s_table=(40, 4),
                  mask=(8,), measurement_table=(2, 8), leakage_table=(6, 8))
    names = list(shapes) if supplied == "all" else list(shapes)[:3] if supplied == "state" else []
    tables = {name: xp.zeros(shapes[name], dtype=xp.uint8) for name in names}
    if "mask" in tables:
        tables["mask"][:] = 255
    ens = TableauEnsemble(3, 40, num_measurements=2, leakage_loss=True,
                          options=Options(allocator=allocator), package=package, **tables)
    expected = [int(np.prod(shape)) for name, shape in shapes.items()
                if package == "numpy" or name not in tables]
    assert sorted(allocator.sizes) == sorted(expected)
    ens.initialize()
    x, z, s = ens.get_tableau_bits(bit_packed=False)
    expect_identity(*(cp.asnumpy(a) for a in (x, z, s)), 3)
