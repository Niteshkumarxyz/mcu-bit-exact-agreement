"""Commands of the second program version that print one digest over all outputs (RUNS, TWICE, SEGQ): is it the digest of class D?
Needs the host library cmsis_d and the stored inputs of data/make_bench.py."""
import sys; from boardlog import *; sys.path.insert(0, ROOT + "/host"); import nk
memo = {}
def host(m, i0, n):
    if m not in memo: X = np.load(ROOT + f"/data/bench_{MK[m]}.npy"); N = nk.Lib("cmsis_d").open(MK[m]); memo[m] = [N.run(X[i], digest=0)[0].tobytes() for i in range(NIN[m])]
    h = 2166136261
    for j in range(n): h = fnv(memo[m][(i0 + j) % NIN[m]], h)
    return h
R, n, bad = load(*[t for t in ("E0", "E1", "D") if os.path.exists(LOGS + t + ".log.gz")]); assert not bad; ok = tot = runs = 0
for r in R.values():
    for it in r["items"]:
        for o in it["out"]:
            k = o[0].lstrip(">")
            if k in ("U", "Y", "g"): m, i0, c = int(o[1]), int(o[2]), int(o[3]); good = int(o[8] if k == "g" else o[7], 16) == host(m, i0, c); tot += 1; ok += good; runs += c * (2 if k == "Y" else 1); assert k == "U" and o[6] == "0" or k == "Y" and o[6] == "0" or k == "g" and o[6] == o[7] == "0", o
            if k in ("U", "Y", "g") and not good: print("differs", r["name"], it["c"], o)
print("commands", tot, "with the output digest of class D", ok, "| inferences", runs); json.dump(dict(commands=tot, equal=ok, inferences=runs), open(RES + "board_output_digests.json", "w"))
