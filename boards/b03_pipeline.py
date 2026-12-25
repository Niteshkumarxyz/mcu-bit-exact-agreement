"""Pipelined inference at every inner cut (Section 7.6, Figure 4b)."""
from boardlog import *
CHAIN = ["b68d9c3f", "95634ec0", "09bb4d39", "2341238b"]        # FNV-1a over the 40 outputs of class D, from the host
R, n, bad = load("A3a", "A3b"); OT = {k: np.array(v) / 240 for k, v in json.load(open(RES + "board_cycles.json")).items()}; T = json.load(open(RES + "board_times.json")); FL = json.load(open(RES + "board_link.json")); out = {}; errs = []; total = 0
for run, hd, tl, d in (("A3 pipe head ESP32 tail S3", "E", "S", "ES"), ("A3 pipe head S3 tail ESP32", "S", "E", "SE"), ("A3 pipe head ESP32 tail S3 dual", "E", "S2", "ES"), ("A3 pipe head S3 dual tail ESP32", "S2", "E", "SE")):
    for m in range(4):
        q = [o for c, o in rows(R[run], "P") if int(o[1]) == m]; ks = [int(o[2]) for o in q]; N = int(q[0][4]); total += N * len(q); per = np.array([(int(o[5]) - int(o[6])) / (N - 1) for o in q]) / 1e3
        ok = all(int(o[9]) == N and o[10] == "0" and o[11] == "1" for o in q); good = all(o[12] == CHAIN[m] for o in q); hh, tt, cut = OT[f"{hd}|{m}"], OT[f"{tl}|{m}"], SH[MK[m]]["cut"]
        a = np.array([hh[:k].sum() + 4 * cut[k] / 240 for k in ks]) / 1e3; b = np.array([tt[k:].sum() + 4 * cut[k] / 240 for k in ks]) / 1e3; res = FL["SE" if d == "ES" else "ES"][0] * (cut[-1] + 12) + FL[d][1] / 2
        l = np.array([FL[d][0] * cut[k] + FL[d][1] / 2 + res for k in ks]) / 1e3; mod = np.maximum.reduce([a, b, l]); e = np.abs(mod - per) / per * 100; j = int(per.argmin()); fast = min(T[hd][MK[m]], T[tl][MK[m]]); out[f"{run}|{m}"] = dict(cut=ks, period=per.tolist(), model=mod.tolist())
        if "dual" not in run: errs += e.tolist()
        print(f"{run} {MN[m]}: complete and in order {ok}, outputs of class D {good} | best {per[j]:.2f} ms at cut {ks[j]}, faster board alone {fast:.2f} ms, gain {(fast / per[j] - 1) * 100:.0f}% | model error mean {e.mean():.1f}%, best measured / best modelled {per.min() / mod.min():.2f}")
print("pipelined inferences", total, "| mean model error, one core per board %.1f%%" % np.mean(errs)); json.dump(out, open(RES + "board_pipe.json", "w"))
