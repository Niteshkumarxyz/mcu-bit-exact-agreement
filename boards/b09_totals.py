"""How many inferences and faults the logs hold (Section 1 and abstract).  A split, pipelined, row-shared or replicated inference counts once.
Campaigns: A one class on both boards; B other kernels; D second program version; E power; P probes on kernels of class S."""
from boardlog import *
R, n, bad = load(); C = {}; F = 0; lost = 0; WR = {"EN", "VIA", "TRACE"}
MODES = {"AGREE": ("single board", 2), "OPS": ("single board", 2), "SPLIT": ("split", 3), "PIPE": ("pipelined", 3), "ROWS": ("rows shared", 2), "REPL": ("replicated", 2), "RUNS": ("single board", 2), "TWICE": ("single board", 2), "PROBE": ("single board", 2), "SEGQ": ("replicated", 2), "SEG": ("replicated", 2)}
def words(c):
    p = c.split()
    while p and p[0] in WR: p = p[1:]
    return p
for r in R.values():
    for it in r["items"]:
        p = words(it["c"]); err = any(o[0] == "#ERR" for o in it["out"])
        if not it["ok"] or err: lost += p[0] in MODES or p[0] == "FSEG"; continue
        a = [int(x) for x in p[1:]] if all(x.lstrip("-").isdigit() for x in p[1:]) else []; kind, k = MODES.get(p[0], (None, None)); num = a[k] if kind else 0
        if p[0] == "TWICE": num *= 2
        if p[0] == "SPLIT" and a[1] == len(SH[MK[a[0]]]["opb"]): kind = "single board"                       # last cut: the whole network on one board
        if p[0] == "SEG" and a[6] >= 0: kind = "replicated, with a fault"; F += num
        if p[0] == "FAULT": num = 1; kind = "replicated, with a fault"; F += 1
        if p[0] == "FSEG": num = a[1]; kind = "replicated, with a fault"; F += num
        if num: C[(r["name"][0], kind)] = C.get((r["name"][0], kind), 0) + num
def want(c):
    """Number of answer lines that a command must give, or None where it varies (traces and commands of the other board)."""
    p = c.split()
    if p[0] in WR or p[0] in ("#", "SCAN", "PINS", "LINK"): return None if p[0] != "LINK" else 1
    if p[0] in ("AGREE", "ROWS", "SEG", "PROBE"): return int(p[3])
    if p[0] == "FSEG": return int(p[2])
    if p[0] == "SPLIT": return int(p[4])
    if p[0] == "REPL": return 1 if p[7] == "1" else int(p[3])
    if p[0] == "OPS": return 1 + len(SH[MK[int(p[1])]]["opb"])
    return 6 if p[0] == "INFO" else 1
done = [it for r in R.values() for it in r["items"] if it["ok"]]; odd = [it["c"] for it in done if want(it["c"]) is not None and len(it["out"]) - 1 != want(it["c"])]
print("completed commands", len(done), "with a wrong number of answer lines", len(odd), odd[:5]); print("inference commands without an answer", lost)
print("log lines", n, "with a wrong CRC", bad, "| commands repeated after a reset", sum(r["repeats"] for r in R.values()))
for (c, k), v in sorted(C.items()): print("campaign", c, k, v)
free = {c: sum(v for (q, k), v in C.items() if q == c and k in ("split", "pipelined", "rows shared", "replicated")) for c in "ADE"}; print("inferences in all", sum(C.values()), "| shared by two boards of one class, without faults", free, sum(free.values()), "| injected faults", F)
json.dump(dict(inferences=sum(C.values()), shared_one_class=sum(free.values()), shared_by_campaign=free, faults=F), open(RES + "totals.json", "w"))
