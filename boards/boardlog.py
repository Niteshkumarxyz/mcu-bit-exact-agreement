"""Reads the board logs.  Every line is checked against the CRC-32 that the board appended, then split at blanks."""
import glob, gzip, json, os, zlib, numpy as np
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")); LOGS = ROOT + "/logs/"; RES = ROOT + "/results/"; os.makedirs(RES, exist_ok=True)
MN = ["IC", "KWS", "VWW", "AD"]; MK = ["ic", "kws", "vww", "ad"]; NIN = [200, 400, 40, 248]
SH = json.load(open(ROOT + "/data/shapes.json")); EXP = np.load(ROOT + "/data/expect.npz")     # tensor sizes; digests of classes D and S for the stored inputs
def load(*tags):
    runs, bad, n = {}, 0, 0
    for tag in tags or sorted(os.path.basename(f)[:-7] for f in glob.glob(LOGS + "*.log.gz")):
        cur = None
        for l in gzip.open(LOGS + tag + ".log.gz", "rt"):
            l = l.rstrip("\n")
            if l.startswith("@RUN"): p = l.split("|"); cur = dict(name=p[1], board=int(p[2]), t0=p[3], t1=p[4], state=p[5], repeats=int(p[6]), items=[]); runs[p[1]] = cur
            elif l.startswith("@CMD"): p = l.split("|"); cur["items"].append(dict(c=p[1], ms=int(p[2]), ok=p[3] == "1", att=int(p[4]), out=[]))
            elif l: b, _, c = l.rpartition("~"); n += 1; bad += f"{zlib.crc32(b.encode()):08x}" != c; cur["items"][-1]["out"].append(b.split(" "))
    return runs, n, bad
def rows(run, kind):
    """Output lines of one kind from the commands that completed, with the command."""
    return [(it["c"], o) for it in run["items"] if it["ok"] for o in it["out"] if o[0] == kind]
def final(m, i, cls="d"): return int(EXP[f"{MK[m]}_{cls}"][i % NIN[m]][-1])                     # digest of the final output of class D or S
def fnv(b, h=2166136261):
    for x in b: h = ((h ^ x) * 16777619) & 0xFFFFFFFF
    return h
