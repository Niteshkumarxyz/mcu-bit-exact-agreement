"""Projected time per inference of a pipeline over 1 to 8 ESP32-S3 boards on one radio channel (Section 7.11, Figure 7).  A model, not a measurement."""
from boardlog import *
OT = {k: np.array(v) / 240 for k, v in json.load(open(RES + "board_cycles.json")).items()}; FL = json.load(open(RES + "board_link.json")); B, A = np.mean([FL["ES"][0], FL["SE"][0]]), np.mean([FL["ES"][1], FL["SE"][1]])
def best(m, N):
    """Smallest period: no board may work longer than P, and all transfers together may not occupy the channel longer than P."""
    t = OT[f"S|{m}"]; cut = SH[MK[m]]["cut"]; n = len(t); cs = np.concatenate([[0], np.cumsum(t)]); L = [B * c + A / 2 for c in cut]; cp = [4 * c / 240 for c in cut]; res = B * (cut[-1] + 16) + A / 2
    if N == 1: return cs[-1]
    def feasible(P):
        f = np.full((N + 1, n + 1), np.inf); f[0, 0] = 0                                          # least channel time with j boards up to operator e
        for j in range(1, N + 1):
            for e in range(1, n + 1):
                for b in range(e):
                    if cs[e] - cs[b] + (cp[b] if b else 0) + (cp[e] if e < n else 0) <= P: f[j, e] = min(f[j, e], f[j - 1, b] + (L[e] if e < n else 0))
        return f[1:, n].min() + res <= P
    lo, hi = 0.0, cs[-1] + 1
    for _ in range(40): mid = (lo + hi) / 2; lo, hi = (lo, mid) if feasible(mid) else (mid, hi)
    return min(hi, cs[-1])
P = {MK[m]: [float(best(m, N)) / 1e3 for N in range(1, 9)] for m in range(4)}; json.dump(P, open(RES + "projection.json", "w"))
for m in range(4): q = P[MK[m]]; print(MN[m], "ms per inference", [round(x, 2) for x in q], "gain", [round(q[0] / x, 2) for x in q])
