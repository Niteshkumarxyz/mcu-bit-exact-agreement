"""Replicated and split inference while the link loses frames, and over a wire (Section 7.8)."""
from boardlog import *
R, n, bad = load("D"); assert not bad; OUT = {"loss": {}, "wire": {}}
def scan(run, key):
    cur = None; Q = {}
    for it in run["items"]:
        p = it["c"].split()
        if p[0] in ("LOSS", "BAUD"): cur = int(p[1]); continue
        for o in it["out"]:
            q = Q.setdefault(cur, dict(link={}, pair={}, split={}, wrong=0, runs=0, err=0, alarms=0, frames=0, emulated=0))
            if o[0] == "#ERR": q["err"] += 1
            if o[0] == "L": q["link"][int(o[1])] = dict(ok=int(o[2]), of=int(o[3]), median=int(o[5]) / 1e3, p95=int(o[6]) / 1e3, longest=int(o[8]) / 1e3)
            if o[0] == "G":
                m, i, s = int(o[1]), int(o[2]), int(o[3]); q["runs"] += 1; q["wrong"] += int(o[15], 16) != final(m, i); q["alarms"] += o[11] != "-1"; q["pair"].setdefault((m, s), []).append(int(o[7]) / 1e3); q["frames"] += int(o[17]); q["emulated"] += int(o[19])
            if o[0] == "S": m, k, i = int(o[1]), int(o[2]), int(o[3]); q["runs"] += 1; q["wrong"] += int(o[13], 16) != final(m, i); q["alarms"] += o[12] != "1"; q["split"].setdefault((m, k), []).append(int(o[11]) / 1e3)
        if not it["ok"]: cur = "after a reset"                                       # the boards were restarted and the setting was lost
    for c, q in Q.items():
        if not isinstance(c, int): continue
        OUT[key][c] = dict(runs=q["runs"], wrong=q["wrong"], alarms=q["alarms"], errors=q["err"], link={b: v for b, v in q["link"].items()}, pair={f"{MK[m]} {s}": float(np.median(v)) for (m, s), v in q["pair"].items()}, split={f"{MK[m]} {k}": float(np.median(v)) for (m, k), v in q["split"].items()})
        print(key, c, "| inferences", q["runs"], "wrong", q["wrong"], "alarms", q["alarms"], "errors", q["err"], "| link", {b: (v["ok"], v["of"], v["median"], v["longest"]) for b, v in q["link"].items()}); print("    pair ms", {k: round(v, 1) for k, v in OUT[key][c]["pair"].items()}, "split ms", {k: round(v, 1) for k, v in OUT[key][c]["split"].items()})
scan(R["D3 emulated frame loss"], "loss"); scan(R["D4 wire ESP32 to S3"], "wire"); json.dump(OUT, open(RES + "board_loss_wire.json", "w"))
