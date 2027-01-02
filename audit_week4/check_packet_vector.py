"""Shared syndrome-to-packet test vector (d=3). Run from the repo root."""
import struct, sys
sys.path.insert(0, ".")
from simulation.reference.code_model.css_code_builder import build_rotated_d3_code
from simulation.stimulus.packet_codec import pack_packet_u64, unpack_packet_u64

code = build_rotated_d3_code()
z_err, x_err = [4, 5], [0]          # Z errors on q4,q5; X error on q0

def syndrome(H, qubits):            # bit c of the result = check c
    return sum((int(sum(H[c][q] for q in qubits)) & 1) << c for c in range(4))

sx, sz = syndrome(code.Hx, z_err), syndrome(code.Hz, x_err)
word = pack_packet_u64(sx, sz, seq_id=0)
raw = struct.pack("<Q", word)
back = unpack_packet_u64(word)

rows = [("s_x", sx, 0x4), ("s_z", sz, 0x1), ("word", word, 0x114),
        ("recovered s_x", back.s_x, 0x4), ("recovered s_z", back.s_z, 0x1)]
ok = all(got == exp for _, got, exp in rows)
for name, got, exp in rows:
    print(f"{name:14} expected {exp:#06x}  got {got:#06x}")
print("bytes (little-endian):", raw.hex(" "))
ok = ok and raw.hex() == "1401000000000000" and back.is_valid
print("PASS" if ok else "FAIL")
