"""Single boards and the radio link: agreement with class D, run times, cost of digests, round trips, whitening (Tables 3 and 4, Sections 6.3 and 7.2)."""
from boardlog import *
R, n, bad = load("A0_A1w", "A1w_A2a"); print("lines", n, "with a wrong CRC", bad); T, O, AG = {}, {}, {}
for nm, key in (("A0 ESP32 alone", "E"), ("A0 S3 alone", "S")):
    dual = ""
    for it in R[nm]["items"]:
        if it["c"].startswith("DUAL"): dual = "2" if it["c"][-1] == "1" else ""
        for o in it["out"]:
            if o[0] == "T": T[(key + dual, int(o[1]), int(o[4]))] = (float(o[5]) / 1e3, float(o[9]))
            if o[0] == "O" and o[2] == "0": O.setdefault((key + dual, int(o[1])), {})[int(o[3])] = float(o[4])
            if o[0] == "A": d = np.array([int(x, 16) for x in o[5:]], np.uint32); q = AG.setdefault((key + dual, int(o[1])), [0, 0, 0]); q[0] += 1; q[1] += len(d); q[2] += int((d == EXP[MK[int(o[1])] + "_d"][int(o[2])]).sum())
print("agreement with class D (inputs, digests, equal):", {f"{k[0]} {MN[k[1]]}": v for k, v in AG.items()})
for m in range(4):
    print(MN[m], "ms: ESP32 %.3f, S3 %.3f, S3 dual %.3f" % tuple(T[(k, m, 0)][0] for k in ("E", "S", "S2")), "| digest overhead (%), ESP32/S3:", {d: "%.2f/%.2f" % tuple((T[(k, m, j)][0] / T[(k, m, 0)][0] - 1) * 100 for k in "ES") for j, d in ((3, "words"), (1, "FNV bytes"), (2, "CRC"))}, "cycles per byte:", {d: "%.2f/%.2f" % tuple(T[(k, m, j)][1] / sum(SH[MK[m]]["opb"]) for k in "ES") for j, d in ((3, "words"), (1, "FNV bytes"), (2, "CRC"))})
cyc = {f"{k[0]}|{k[1]}": [v[i] for i in sorted(v)] for k, v in O.items()}; json.dump(cyc, open(RES + "board_cycles.json", "w")); json.dump({MK[m]: cyc[f"E|{m}"] for m in range(4)}, open(RES + "esp32_cycles.json", "w")); json.dump({k: {MK[m]: T[(k, m, 0)][0] for m in range(4)} for k in ("E", "S", "S2")}, open(RES + "board_times.json", "w"))
FL = {}
for r, key in (("A1 link ESP32 to S3", "ES"), ("A1 link S3 to ESP32", "SE")):
    cur = None; b, t = [], []
    for it in R[r]["items"]:
        if it["c"].startswith("RATE"): cur = it["c"]
        for o in it["out"]:
            if o[0] == "L" and cur == "RATE 3 1448": b.append(int(o[1])); t.append(float(o[5]))
    FL[key] = np.polyfit(b, t, 1).tolist(); print(r, "median round trip (us)", dict(zip(b, t)), "fit %.4f us/byte + %.0f us, %.1f Mbit/s" % (*FL[key], 8 / FL[key][0]))
json.dump(FL, open(RES + "board_link.json", "w"))
for nm in ("A1w tensors ESP32 to S3", "A1w tensors S3 to ESP32"):
    rate = w = None; S = {}
    for it in R[nm]["items"]:
        c = it["c"].split()
        if c[0] == "RATE": rate = {"3": "65 Mbit/s", "1": "24 Mbit/s"}[c[1]]
        if c[0] == "WHITE": w = "whitened" if c[1] == "1" else "plain"
        if c[0] == "TENS":
            s = S.setdefault((rate, w), dict(tensors=0, lost=0, frames=0, failed=0, stopped=0)); s["stopped"] += not it["ok"]
            for o in it["out"]:
                if o[0] == "W" and it["ok"]: s["tensors"] += int(o[4]); s["lost"] += int(o[5]); s["frames"] += int(o[7]); s["failed"] += int(o[8])
    print(nm, S)
