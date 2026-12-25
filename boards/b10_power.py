"""Power and energy (Section 7.9): one board is supplied by the other one through an INA219 current sensor (0.1 ohm).
Run E0 measures the ESP32-S3 and run E1 the ESP32.  Energy of a command = mean power x time, less the idle power during the
few milliseconds in which the command itself was sent.  Values are medians over the repetitions; the range is given beside them."""
from boardlog import *
NAME = {0: "ESP32-S3", 1: "ESP32"}; OUT = {}
for b in (0, 1):
    if not os.path.exists(LOGS + f"E{b}.log.gz"): continue
    R, n, bad = load(f"E{b}"); base = f"E{b} power of the {NAME[b]}"; run = dict(items=[i for q in (base, base + ", radio") if q in R for i in R[q]["items"]]); assert not bad; Q = {}; phase = None; lost = tried = 0; idle = {}; zero = []; volt = []
    names = [i["c"] for i in run["items"] if i["c"].startswith("# phase")]; k = 0; radio = False; dual = False
    for it in run["items"]:
        c = it["c"]
        if c.startswith("# phase"): continue
        if "ESPNOW" in c or "RADIOOFF" in c: radio = "ESPNOW" in c
        if c.startswith("VIA DUAL"): dual = c.endswith("1")
        if not c.startswith("EN "): continue
        tried += 1; J = [o for o in it["out"] if o[0] == "J"]; A = [o for o in it["out"] if o[0] in (">U", ">Y", "g", ">Z")]
        if not J or not A or any(o[0] == "#ERR" for o in it["out"]): lost += 1; continue
        j, a = J[0], A[0]; P, t = float(j[8]), int(j[1]) / 1e6; volt += [int(j[10]), int(j[11])]; p = c.split()
        if a[0] == ">Z": idle.setdefault(radio, []).append((P, float(j[4]))); continue
        if a[0] == "g": m, cnt, T = int(a[1]), int(a[3]), int(a[4]) / 1e6; key = ("pair", m, 1 if len(p) == 5 else 4, radio); assert a[6] == "0" and a[7] == "0"
        else: m, cnt, T = int(a[1]), int(a[3]), int(a[5]) / 1e6; key = ("twice" if a[0] == ">Y" else "dual" if dual else "run", m, int(a[4]), radio); assert a[6] == "0"
        Q.setdefault(key, []).append((P, t, T, cnt))
    I = {r: float(np.median([x[0] for x in v])) for r, v in idle.items()}; res = {}
    print(NAME[b], "commands", tried, "without an answer", lost, "| supply", min(volt), "to", max(volt), "mV | idle power", {("radio on" if r else "radio off"): f"{np.median([x[0] for x in v]):.1f} mW, {np.median([x[1] for x in v]):.1f} mA (n={len(v)})" for r, v in idle.items()})
    for key, v in sorted(Q.items(), key=str):
        e = [(P * t - I[key[3]] * (t - T)) / cnt for P, t, T, cnt in v]; tm = [T / cnt * 1e3 for P, t, T, cnt in v]; pw = [x * 1e0 / y * 1e3 for x, y in zip(e, tm)]
        res[" ".join(map(str, key))] = dict(mJ=float(np.median(e)), lo=min(e), hi=max(e), ms=float(np.median(tm)), mW=float(np.median(pw)), above_idle=float(np.median(e) - I[key[3]] * np.median(tm) / 1e3), n=len(v))
        print("  ", key[0], MN[key[1]], "digest" if key[0] in ("run", "twice", "dual") else "segments", key[2], "radio on " if key[3] else "radio off", "n=%d  %.3f mJ per inference (%.3f to %.3f), %.2f ms, %.0f mW, above idle %.3f mJ" % (len(v), np.median(e), min(e), max(e), np.median(tm), np.median(pw), res[" ".join(map(str, key))]["above_idle"]))
    OUT[NAME[b]] = dict(idle_mW={("on" if r else "off"): v for r, v in I.items()}, commands=tried, lost=lost, supply=[min(volt), max(volt)], energy=res)
json.dump(OUT, open(RES + "board_power.json", "w"))
if len(OUT) < 2: raise SystemExit("one board so far")
S, E = (OUT[x]["energy"] for x in ("ESP32-S3", "ESP32"))
print("energy per checked inference, mJ: both boards together")
for m in range(4):
    a = S[f"run {m} 0 False"]["mJ"]; b = E[f"run {m} 0 False"]["mJ"]; g = lambda s, r: S[f"pair {m} {s} {r}"]["mJ"] + E[f"pair {m} {s} {r}"]["mJ"] if f"pair {m} {s} {r}" in E else float("nan")
    print("  ", MN[m], "S3 alone %.2f, ESP32 alone %.2f, sum %.2f | twice on S3 %.2f, twice on ESP32 %.2f | pair over the wire 1 segment %.2f, 4 segments %.2f | pair over the radio %.2f, %.2f" % (a, b, a + b, S[f"twice {m} 3 False"]["mJ"], E[f"twice {m} 3 False"]["mJ"], g(1, False), g(4, False), g(1, True), g(4, True)))
