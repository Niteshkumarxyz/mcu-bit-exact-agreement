"""Packs the probes of host/h09 (data/probes.npz) for the boards: flash/probe.bin, written behind the models at 0x3D5000."""
import os, struct, zlib, numpy as np
R = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")); Q = np.load(f"{R}/data/probes.npz"); M = ("ic", "kws", "vww", "ad")
AT = 0x2B5000; assert os.path.getsize(f"{R}/firmware/bench.bin") <= AT
n = 8; body = bytearray(16 + 28 * n); table = []
def put(b, align=16):
    while len(body) % align: body.append(0)
    o = len(body); body.extend(b); return o
import sys; sys.path.insert(0, R + "/host"); import json
SP = json.load(open(R + "/results/spec.json"))
for c, cls in enumerate("DS"):
    for j, m in enumerate(M):
        ops = Q[f"{m}_{cls}_ops"]; bias = Q[f"{m}_{cls}_bias"].astype("<i4"); dig = Q[f"{m}_{cls}_dig"].astype("<u4"); at = 0; rows = []
        for k in ops: ln = SP[m][int(k)]["out_shape"][-1]; rows.append((int(k), ln, put(bias[at: at + ln].tobytes() + bytes(16)))); at += ln
        assert at == len(bias); d = put(dig.tobytes()); l = put(b"".join(struct.pack("<3I", *r) for r in rows)); table.append(struct.pack("<7I", c, j, int(Q[f"{m}_{cls}_in"]), len(dig), d, len(rows), l)); print(m, cls, "bias bytes", 4 * at)
body[16: 16 + 28 * n] = b"".join(table); body[:16] = struct.pack("<4I", 0x42504B4E, n, len(body), zlib.crc32(bytes(body[16:])))
open(f"{R}/flash/probe.bin", "wb").write(body); print("probe.bin", len(body), "bytes; free behind it", 0x2E0000 - AT - len(body))
