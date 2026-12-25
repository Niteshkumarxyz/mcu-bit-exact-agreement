"""Injected bit flips on the boards (Section 7.7, Table 7, Figure 5).  With the host libraries built, the faults of the first
scheme are repeated on the host, and detection is compared fault by fault."""
import sys
from boardlog import *
T = json.load(open(RES + "board_times.json"))["E"]; RP = json.load(open(RES + "board_replication.json")); cyc = json.load(open(RES + "board_cycles.json"))
R, n, bad = load("A5a", "A5b", "A5c"); rec = []
try:
    sys.path.insert(0, ROOT + "/host"); import nk; NET = [nk.Lib("cmsis_d").open(m) for m in MK]; X = [np.load(ROOT + f"/data/bench_{m}.npy") for m in MK]
except OSError: NET = None; print("host libraries not built: no comparison with the host")
clean = {}
for c, o in rows(R["A5 faults outputs compared"], "V"):
    f = [int(x) for x in c.split()[1:]]; v = [int(x) for x in o[1:]]; m, i, who, op, by, mk = f[0], f[1], f[5], f[6], f[7], f[8]; ch = -1
    if NET:
        if (m, i) not in clean: clean[(m, i)] = NET[m].run(X[m][i], digest=3)[0].copy()
        ch = int((NET[m].run(X[m][i], digest=3, fault=(op, by, mk))[0] != clean[(m, i)]).any())
    rec.append((m, i, who, op, v[9] != -1, ch, (v[14] - v[6]) / 1e3))
O = np.array(rec, float); np.save(RES + "board_faults_outputs.npy", O)
for m in range(4): q = O[O[:, 0] == m]; print(MN[m], "outputs compared: faults", len(q), "detected", int(q[:, 4].sum()), "| the host says the output changes for", int(q[:, 5].sum()), ", the same faults" if (q[:, 4] == q[:, 5]).all() else ", not the same faults", "| mean time %.1f ms" % q[:, 6].mean())
def seg(name, key):
    rec = []
    for c, o in rows(R[name], "G"):
        f = [int(x) for x in c.split()[1:]]; g = [int(x) for x in o[1:15]]; rec.append((g[0], g[1], f[5], f[6], g[10], g[11], g[12], g[13], g[6] / 1e3, int(int(o[15], 16) == final(g[0], g[1]))))
    Q = np.array(rec, float); np.save(RES + f"board_faults_{key}.npy", Q)
    for m in range(4):
        q = Q[Q[:, 0] == m]; t = np.array(cyc[f"E|{m}"]) / 240e3; b = [0] + RP[MK[m]]["cuts4"] + [len(t)]; Tj = np.array([t[b[j]:b[j + 1]].sum() for j in range(4)])
        print(MN[m], name[3:], "| faults", len(q), "detected", int((q[:, 4] >= 0).sum()), "at the operator hit", int((q[:, 4] == q[:, 3]).sum()), "right node named", int((q[:, 5] == q[:, 2]).sum()), "repaired", int(q[:, 7].sum()), "| mean time %.1f ms, %.2f T, longest %.2f T" % (q[:, 8].mean(), q[:, 8].mean() / T[MK[m]], q[:, 8].max() / T[MK[m]]), "| Eq. (7) with p=1: %.1f ms" % (RP[MK[m]]["mean4"] + (Tj ** 2).sum() / t.sum()) if key == "seg4" else "")
seg("A5 faults digests 1 segment", "seg1"); seg("A5 faults digests 4 segments", "seg4"); seg("A5 persistent faults digests 4 segments", "lasting")
