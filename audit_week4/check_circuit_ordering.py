#!/usr/bin/env python3
"""Run from the repo root on branch layer1-noise-stimulus (needs qiskit, qiskit-aer, numpy).
1) AVID d=3 circuit: inject the packet test vector and read the syndrome.
2) Priyansh's repetition code: trace Sherbrooke readout P(1|0) of the two ancillas."""
import sys; sys.path.insert(0, ".")
from qiskit import QuantumCircuit, transpile
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, ReadoutError
from simulation.reference.code_model.code_registry import load_code_profile
from simulation.stimulus.hardware.circuits.surface_code_circuit import build_surface_code_circuit
from simulation.stimulus.hardware.circuits.circuit_interface import SurfaceCodeCircuitSpec

p = load_code_profile(3)
spec = SurfaceCodeCircuitSpec(profile_id=p.profile_id, distance=3, rounds=2, logical_basis="Z",
    initial_logical_bit=0, ancilla_strategy="one_per_check",
    injected_faults=((1, "Z", 4), (1, "Z", 5), (1, "X", 0)))
qc = build_surface_code_circuit(p, spec).circuit
sim = AerSimulator(method="stabilizer")
counts = sim.run(transpile(qc, sim, optimization_level=0), shots=200, seed_simulator=1).result().get_counts()
names = [c.name for c in qc.cregs][::-1]          # count strings list the last register first
seen = set()
for key in counts:
    r = {n: int(v, 2) for n, v in zip(names, key.split())}
    seen.add((r["sx_r0"] ^ r["sx_r1"], r["sz_r0"] ^ r["sz_r1"]))
print("AVID circuit (s_x, s_z) changes:", [(hex(a), hex(b)) for a, b in seen],
      "PASS" if seen == {(0x4, 0x1)} else "FAIL")

# Sherbrooke values for physical qubits 125 and 123, read from Priyansh's notebook output
p10 = 0.005371
print("\nRepetition code, readout noise only, no injected error, 4096 shots")
nm = NoiseModel()
for anc in (3, 4):   # logical ancillas q3 (physical 125) and q4 (physical 123)
    nm.add_readout_error(ReadoutError([[1 - p10, p10], [0.010254, 1 - 0.010254]]), [anc])
r = QuantumCircuit(5, 2)
for c, t in ((0, 3), (1, 3), (1, 4), (2, 4)):
    r.cx(c, t)
r.measure(3, 0); r.measure(4, 1)
got = AerSimulator(noise_model=nm).run(r, shots=4096, seed_simulator=1235).result().get_counts()
print("counts:", got, "| predicted '01' and '10': about", round(4096 * p10 * (1 - p10), 1), "each")
