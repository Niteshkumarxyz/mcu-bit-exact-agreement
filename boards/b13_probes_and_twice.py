"""Admission probes on the boards, and double execution on one board (Sections 7.6 and 7.9)."""
from boardlog import *
OUT = {}; tags = [t for t in ("D", "P") if os.path.exists(LOGS + t + ".log.gz")]; R, n, bad = load(*tags); assert not bad
for name, run in R.items():
    if "probes" not in name: continue
    var = next(o[1].split("=")[1] for it in run["items"] for o in it["out"] if o[0] == "I" and o[1].startswith("variant")); Q = {}
    for c, o in rows(run, "Q"): Q.setdefault((int(o[2]), int(o[1])), []).append((int(o[7]), int(o[8]), int(o[5]) / 1e3, int(o[6]) / 1e3, int(o[4]), len(o) - 9))
    for (cls, m), v in sorted(Q.items()): print(var, "probe of class", "DS"[cls], MN[m], "runs", len(v), "| equal digests", sorted({x[0] for x in v}), "of", v[0][5], "first difference", sorted({x[1] for x in v}), "| run %.1f ms, with everything %.1f ms, biases %d bytes" % (np.median([x[2] for x in v]), np.median([x[3] for x in v]), v[0][4])); OUT[f"{var} {'DS'[cls]} {MK[m]}"] = dict(first=v[0][1], equal=v[0][0], ops=v[0][5], ms=float(np.median([x[2] for x in v])), total=float(np.median([x[3] for x in v])), bytes=v[0][4], runs=len(v), same=len({x[:2] for x in v}) == 1)
    for c, o in rows(run, "Y") + rows(run, "U"): m, cnt = int(o[1]), int(o[3]); print(var, "twice" if o[0] == "Y" else "once", MN[m], "%.2f ms per inference, differing digests %s" % (int(o[5]) / cnt / 1e3, o[6])); OUT[f"{var} {'twice' if o[0] == 'Y' else 'once'} {MK[m]}"] = int(o[5]) / cnt / 1e3
json.dump(OUT, open(RES + "board_probes.json", "w"))
