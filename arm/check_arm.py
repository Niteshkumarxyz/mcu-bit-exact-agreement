"""Compares the operator digests of the six emulated Cortex-M builds (out_*.txt, six inputs per network) with classes D and S (Section 7.2)."""
import glob, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "boards"))
from boardlog import *
for f in sorted(glob.glob(ROOT + "/arm/out_*.txt")):
    eq = {"d": 0, "s": 0}; n = 0
    for l in open(f):
        p = l.split()
        if not p or p[0] != "A": continue
        m, i = int(p[1]), int(p[2]); d = [int(x, 16) for x in p[3:]]; n += len(d)
        for c in eq: eq[c] += sum(a == int(b) for a, b in zip(d, EXP[MK[m] + "_" + c][i]))
    print(os.path.basename(f), "digests", n, "equal to class D", eq["d"], "equal to class S", eq["s"])
