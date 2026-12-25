"""Split inference at every cut in both orders, against the latency model (Section 7.6, Figure 4a)."""
from boardlog import *
R, n, bad = load("A1w_A2a", "A2b"); cyc = json.load(open(RES + "board_cycles.json")); OT = {k: np.array(v) / 240 for k, v in cyc.items()}; FL = json.load(open(RES + "board_link.json")); out = {}; errs = []; total = 0
for run, hd, tl, d in (("A2 split head ESP32 tail S3", "E", "S", "ES"), ("A2 split head S3 tail ESP32", "S", "E", "SE"), ("A2 split head ESP32 tail S3 dual", "E", "S2", "ES"), ("A2 split head S3 dual tail ESP32", "S2", "E", "SE")):
    D = {}
    for c, o in rows(R[run], "S"): m, k = int(o[1]), int(o[2]); D.setdefault((m, k), []).append((int(o[3]), int(o[11]), int(o[12]), int(o[13], 16), int(o[-1][1:]) if k < len(SH[MK[m]]["opb"]) else 0))
    total += sum(map(len, D.values()))
    for m in range(4):
        ks = sorted(k for a, k in D if a == m); q = [x for k in ks for x in D[(m, k)]]; good = all(x[3] == final(m, x[0]) for x in q); whole = all(x[2] == 1 for x in q)
        med = np.array([np.median([x[1] for x in D[(m, k)]]) for k in ks]) / 1e3; h, t, cut = OT[f"{hd}|{m}"], OT[f"{tl}|{m}"], SH[MK[m]]["cut"]
        mod = np.array([(h[:k].sum() + (FL[d][0] * cut[k] + FL[d][1] + 4 * cut[k] / 240 if k < len(h) else 0) + t[k:].sum()) / 1e3 for k in ks]); e = np.abs(mod - med)[:-1] / med[:-1] * 100; j = int(med.argmin()); out[f"{run}|{m}"] = dict(cut=ks, median=med.tolist(), model=mod.tolist())
        if "dual" not in run: errs += e.tolist()
        print(f"{run} {MN[m]}: {len(q)} runs, output of class D {good}, tensors intact {whole}, frames sent again {sum(x[4] for x in q)} | median ms: input sent {med[0]:.1f}, best cut {ks[j]} {med[j]:.1f}, all on the first board {med[-1]:.1f} | model error mean {e.mean():.1f}%")
print("inferences", total, "of which split between the boards", total * 70 // 74, "| mean model error, one core per board %.1f%%" % np.mean(errs)); json.dump(out, open(RES + "board_split.json", "w"))
