"""Rows of every convolution shared between the boards (Sections 7.5 and 7.6, Table 6)."""
from boardlog import *
R, n, bad = load("A3r"); D = {}; runs = ok = digs = eq = 0
for c, o in rows(R["A3r rows shared"], "H"):
    m, i, sh, dk = int(o[1]), int(o[2]), int(o[3]), c.split()[-1]; D.setdefault((m, sh, dk), []).append((int(o[4]) / 1e3, int(o[5]) / 1e3, int(o[6]))); runs += 1; ok += int(o[9], 16) == final(m, i)
    if dk == "1": d = np.array([int(x, 16) for x in o[10:]], np.uint32); digs += len(d); eq += int((d == EXP[MK[m] + "_d"][i]).sum())
print("inferences", runs, "with the output of class D", ok, "| operator digests", digs, "equal to class D", eq)
for m in range(3): print(MN[m], "bytes exchanged", D[(m, 50, "0")][0][2], "| share of the ESP32: median latency, exchange with waiting (ms)", {sh: (round(float(np.median([x[0] for x in D[(m, sh, "0")]])), 1), round(float(np.median([x[1] for x in D[(m, sh, "0")]])), 1)) for sh in (20, 35, 50, 65, 80)})
