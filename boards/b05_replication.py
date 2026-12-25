"""Replicated inference without faults: cost of the comparison and of segment borders; the long run (Section 7.7, Table 7)."""
from boardlog import *
R, n, bad = load("A4"); T = json.load(open(RES + "board_times.json"))["E"]; V, G = {}, {}; alarms = runs = 0; OUT = {}
for it in R["A4 replicated no faults"]["items"]:
    p = it["c"].split()
    for o in it["out"]:
        if o[0] == "V": V.setdefault((int(p[1]), "outputs" if p[5] == "1" else {"1": "FNV", "2": "CRC", "3": "words"}[p[4]]), []).append(int(o[9]) / 1e3); alarms += o[10] != "-1"; runs += 1
        if o[0] == "G": G.setdefault((int(p[1]), int(o[3])), []).append((int(o[7]) / 1e3, tuple(map(int, p[10:])))); alarms += o[11] != "-1"; runs += 1; assert int(o[15], 16) == final(int(o[1]), int(o[2]))
print("replicated inferences", runs, "alarms", alarms)
for m in range(4):
    t = T[MK[m]]; o = float(np.median(V[(m, "outputs")])); s = [float(np.median([x[0] for x in G[(m, j)]])) for j in (1, 2, 3, 4)]; c = float(np.polyfit([1, 2, 3, 4], s, 1)[0])
    print(MN[m], "ms: ESP32 alone %.1f | outputs compared %.1f | digests with 1, 2, 3, 4 segments" % (t, o), [round(x, 1) for x in s], "| FNV %.1f, CRC %.1f | border %.2f ms, break-even %.1f%% | cuts of 4 segments" % (np.median(V[(m, "FNV")]), np.median(V[(m, "CRC")]), c, 200 * c / t), G[(m, 4)][0][1])
    OUT[MK[m]] = dict(alone=t, outputs=o, segments=s, border=c, cuts4=G[(m, 4)][0][1], mean4=float(np.mean([x[0] for x in G[(m, 4)]])))
json.dump(OUT, open(RES + "board_replication.json", "w"))
R, n, bad = load("A6"); tot = 0
for c, o in rows(R["A6 soak"], "K"): tot += int(o[3]); print("long run,", MN[int(o[1])], "inferences", o[3], "digests equal in", o[5], "different in", o[6], "failed", o[7], "| mean time %.1f ms, longest %.1f ms" % (int(o[8]) / int(o[3]) / 1e3, int(o[10]) / 1e3))
print("long run in all", tot)
