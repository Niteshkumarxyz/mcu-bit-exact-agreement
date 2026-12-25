"""Size of the admission test: chance that one input exposes a build that follows rule S at one operator, and probes needed (Table 8)."""
import math
from common import *
need = lambda p, eps=1e-6: 1 if p >= 1 - eps else (math.ceil(math.log(eps) / math.log1p(-p)) if p > 0 else None)
if __name__ == "__main__":
    SP = spec(); T = json.load(open(RES + "esp32_cycles.json")); rng = np.random.default_rng(5); ADM = {}; gap = 0; TM = json.load(open(RES + "board_times.json"))
    for m in MODELS:
        E = np.load(RES + f"splits_{m}.npz"); A = nk.Lib("cmsis_d").open(m); B = nk.Lib("cmsis_s").open(m); rows = []; tot = 0
        for k, r in enumerate(SP[m]):
            if "mult" not in r: continue
            p1 = float((E["iso"][:, k] > 0).mean()); p1t = float((1 - np.exp(-lam(E, k, r))).mean()); nr = 400 if r["n"] < 1000 else 20; hit = 0; gap = max(gap, abs(p1 - p1t))
            for _ in range(nr): st = rng.integers(0, 256, A.cut[k], dtype=np.uint8); hit += int(A.run(st, k, k + 1)[1][k] != B.run(st, k, k + 1)[1][k])
            p2 = hit / nr; ms = T[m][k] / 240e3; rows.append((k, r["name"], r["n"], p1, p1t, p2, need(p1), need(p2), ms)); tot += min(x for x in (need(p1), need(p2)) if x) * ms
        ADM[m] = rows; most = max(r[6] for r in rows); print(m, "operators", len(rows), "| one stored input is enough for", sum(r[6] == 1 for r in rows), "| most inputs for one operator", most, "| operator by operator %.2f s, complete inferences %.1f s on the ESP32" % (tot / 1e3, most * TM["E"][m] / 1e3))
    print("largest gap between predicted and observed exposure %.3f" % gap); json.dump(ADM, open(RES + "admission.json", "w"))
