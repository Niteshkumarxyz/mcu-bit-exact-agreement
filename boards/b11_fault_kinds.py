"""Seven kinds of faults in a replicated pair with four segments (Section 7.8, Table 9)."""
from boardlog import *
R, n, bad = load("D"); assert not bad; run = R["D2 faults of seven kinds"]
KIND = ["one bit", "run of random bytes", "run of zeros", "one bit on each board", "hit again in the repetition", "checkpoint damaged as well", "digest hit, not the tensor"]
F = {}; err = 0; best = {}
for it in run["items"]:                                                            # a command in which an exchange failed was sent again after a reset; the complete answer counts
    k = sum(o[0] == "F" for o in it["out"]); e = sum(o[0] == "#ERR" for o in it["out"]); err += e
    if e: print("failed exchange in", it["c"], "- lines", k)
    if it["c"].startswith("FSEG") and k > best.get(it["c"], (0, None))[0]: best[it["c"]] = (k, it)
for k, it in best.values():
    for o in it["out"]:
        if o[0] != "F": continue
        v = list(map(int, o[1:25])); m, i, kind, who, op, byte, mask, ln, seed, op2, byte2, lo, hi, changed, d, blame, rer, ok, rep, total, rn, wait, ck, mend = v
        if kind == 0: changed = 1                                                    # a flipped bit always changes its byte; the peer reports the count only for the other kinds
        F.setdefault((kind, m), []).append(dict(i=i, who=who, op=op, op2=op2, lo=lo, changed=changed, d=d, blame=blame, rer=rer, ok=ok, rep=rep, total=total / 1e3, mend=mend / 1e3, good=int(o[25], 16) == final(m, i)))
OUT = {}; T = json.load(open(RES + "board_times.json"))["E"]
print("faults", sum(map(len, F.values())), "| commands that failed", err)
for k in range(7):
    tot = dict(faults=0, active=0, seen=0, right_op=0, blamed=0, repaired=0, wrong=0, stopped=0, mended=0, reruns=0, silent=0)
    for m in range(4):
        L = F.get((k, m), []); A = [f for f in L if f["changed"]]                     # faults that changed at least one byte (a zeroed byte may have been zero before)
        tot["faults"] += len(L); tot["active"] += len(A); tot["seen"] += sum(f["d"] >= 0 for f in A); tot["silent"] += sum(f["d"] >= 0 for f in L if not f["changed"])
        first = lambda f: min(f["op"], f["op2"]) if k == 3 else f["op"]
        tot["right_op"] += sum(f["d"] == first(f) for f in A); tot["blamed"] += sum(f["blame"] == f["who"] for f in A); tot["repaired"] += sum(f["ok"] and f["good"] for f in A)
        tot["wrong"] += sum(f["ok"] and not f["good"] for f in L); tot["stopped"] += sum(not f["ok"] for f in L); tot["mended"] += sum(f["rep"] for f in L); tot["mended_as_expected"] = tot.get("mended_as_expected", 0) + sum(f["rep"] == (k == 5 and f["who"] == 1) for f in L);   # the line reports a mended copy of the board that prints it
        tot["reruns"] += sum(f["rer"] for f in A); tot["max_reruns"] = max([tot.get("max_reruns", 0)] + [f["rer"] for f in A])
        if A: tot.setdefault("time", []).append(float(np.median([f["total"] for f in A]) / T[MK[m]])); tot.setdefault("worst", []).append(float(max(f["total"] for f in A) / T[MK[m]]))
    OUT[KIND[k]] = tot; print(k, KIND[k], tot)
    odd = [(MN[m], f) for m in range(4) for f in F.get((k, m), []) if f["changed"] and (f["blame"] != f["who"] or not f["ok"] or not f["good"] or f["d"] < 0)]
    for m, f in odd[:4]: print("      ", m, f)
json.dump(OUT, open(RES + "board_fault_kinds.json", "w"))
