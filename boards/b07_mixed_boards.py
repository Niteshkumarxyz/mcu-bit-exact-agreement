"""Boards with other kernels (Section 7.10, Table 2).  s_skip: ESP-NN with its fast rounding option on the ESP32-S3.  s_refs: TFLM reference
kernels with single rounding on the ESP32-S3, paired with an ESP32 that keeps class D.  s_ref, e_ref, e_refs: reference kernels on one board alone.
Every board output is compared with a prediction of the host libraries.  Needs host/build_host.py ref_u ref_t cmsis_d cmsis_s."""
import sys
from boardlog import *
sys.path.insert(0, ROOT + "/host"); import nk
RULES = {"D": "cmsis_d", "S": "cmsis_s", "U": "ref_u", "T": "ref_t"}; NET = {r: [nk.Lib(v).open(m) for m in MK] for r, v in RULES.items()}; X = [np.load(ROOT + f"/data/bench_{m}.npy") for m in MK]
SP = json.load(open(RES + "spec.json")); out = {}; CONV = ("CONV_2D", "DEPTHWISE_CONV_2D"); start = lambda m, i: np.ascontiguousarray(X[m][i]).reshape(-1).view(np.uint8)
def classify(run, m):
    """Rule per operator: from the known input of an operator, which rule gives the digest that the board reported?"""
    n = NET["D"][m].n; votes = [dict.fromkeys(RULES, 0) for _ in range(n)]; cnt = 0; eq = []; first = []
    for c, o in rows(run, "A"):
        if int(o[1]) != m: continue
        i = int(o[2]); st = start(m, i); d = [int(x, 16) for x in o[5:]]; cnt += 1; same = np.array(d) == EXP[MK[m] + "_d"][i]; eq.append(same.mean()); first.append(int(np.argmin(same)) if not same.all() else -1)
        for k in range(n):
            q = {r: NET[r][m].run(st, k, k + 1) for r in RULES}; fit = [r for r in RULES if int(q[r][1][k]) == d[k]]
            for r in fit: votes[k][r] += 1
            if not fit: break
            st = q[fit[0]][0]
    return cnt, votes, np.array(eq), np.array(first)
def split_output(m, i, cut, first, rest):
    """Final output of input i when operators before `cut` follow the rules in `first` and the others those in `rest`."""
    st = start(m, i)
    for k in range(NET["D"][m].n): st = NET[(first if k < cut else rest)[k]][m].run(st, k, k + 1, digest=0)[0]
    return st
def shared_rows(m, i, share, rule):
    """Digests on both boards when the ESP32 computes the first rows of every convolution by rule D and the other board the rest by `rule`.
    Operators without shared rows are computed by each board on its own."""
    sa = sb = start(m, i); da, db = [], []
    for k in range(NET["D"][m].n):
        a, _, ya = NET["D"][m].run(sa, k, k + 1, dump=True, digest=0); b, _, yb = NET[rule[k]][m].run(sb, k, k + 1, dump=True, digest=0); r = SP[MK[m]][k]
        if r["name"] in CONV:
            h, w, c = r["out_shape"][1:]; cut = ((h * share + 50) // 100) * w * c; at = a.tobytes().find(ya.tobytes()); assert at >= 0
            ya[cut:] = yb[cut:]; a = a.copy(); a[at:at + len(ya)] = ya; b, yb = a, ya
        da.append(fnv(ya.tobytes())); db.append(fnv(yb.tobytes())); sa, sb = a, b
    return da, db
RUL = {}
for tag in sys.argv[1:] or ("s_skip", "s_refs", "s_ref", "e_ref", "e_refs"):
    R, nl, bad = load("B_" + tag); alone = R[f"B0 {tag} alone"]; print("=====", tag, "| log lines", nl, "with a wrong CRC", bad, "| commands repeated", sum(r["repeats"] for r in R.values()))
    fits = [classify(alone, m) for m in range(4)]; whole = [r for r in RULES if all(x[r] == cnt for cnt, v, _, _ in fits for x in v)]; print("one rule that explains every operator of the four networks:", whole)
    assert len(whole) == 1; out.setdefault("class", {})[tag] = whole[0]; rul = RUL[tag] = [whole * len(v) for _, v, _, _ in fits]
    for m in range(4):
        cnt, v, eq, first = fits[m]; best = [[r for r in RULES if x[r] == cnt] for x in v]; by = {}
        for k, b in enumerate(best): by.setdefault((SP[MK[m]][k]["name"], "=".join(b) or f"none {v[k]}"), []).append(k + 1)
        print(MN[m], cnt, "inputs; rule per operator:", {f"{a} {b}": k for (a, b), k in by.items()}); f, c = np.unique(first[first >= 0] + 1, return_counts=True)
        print("    operator digests equal to class D: %.1f%% | first operator that differs, with the number of inputs:" % (100 * eq.mean()), dict(zip(f.tolist(), c.tolist())), "| inputs without any difference", int((first < 0).sum())); out[f"{tag}|equal digests|{m}"] = [float(eq.mean()), cnt]; out.setdefault(f"{tag}|first", {})[m] = f.tolist(); out[f"{tag}|no difference"] = out.get(f"{tag}|no difference", 0) + int((first < 0).sum())
    for mode, nm in (("outputs compared", "outputs"), ("digests", "digests")):
        run = R.get(f"B1 replicated {mode} S3 {tag}")
        if not run: continue
        for c, o in rows(run, "K"): print(MN[int(o[1])], "replicated,", nm, "compared: fault-free inferences", o[3], "false alarms", o[6], "failed", o[7]); out[f"{tag}|{nm}|{o[1]}"] = [int(o[3]), int(o[6])]
        A = {(int(o[1]), int(o[2])): [int(x, 16) for x in o[5:]] for c, o in rows(alone, "A")}                          # what the ESP32-S3 computes alone
        for m in range(4):
            V = [o for c, o in rows(run, "V") if int(o[1]) == m]
            if not V: continue
            hit = 0
            for o in V:
                i = int(o[2]); e = EXP[MK[m] + "_d"][i]; s = A.get((m, i)); s = s if s else [int(x) for x in EXP[MK[m] + "_s"][i]]; df = [k for k in range(len(e)) if int(e[k]) != s[k]]
                want = (df[0] if df else -1) if nm == "digests" else (len(e) if int(e[-1]) != s[-1] else -1); hit += want == int(o[10])
            al = sum(int(o[10]) != -1 for o in V); same = sum(int(o[10]) != -1 and int(o[14]) == int(o[10]) for o in V); f, c = np.unique([int(o[10]) + 1 for o in V if int(o[10]) >= 0], return_counts=True)
            print(MN[m], "replicated,", nm, "compared: fault-free inferences", len(V), "false alarms", al, "| as predicted, input by input", hit, "| the repetition differs at the same place", same, "| first operator that differs" if nm == "digests" else "| ", dict(zip(f.tolist(), c.tolist())) if nm == "digests" else ""); out[f"{tag}|{nm}|{m}"] = [len(V), al, hit, same]
    run = R.get(f"B1r rows shared S3 {tag}")
    if run:
        for m in range(4):
            H = [o for c, o in rows(run, "H") if int(o[1]) == m]; T = dict(inferences=len(H), conv=0, equal_on_both=0, digests=0, class_d=0, class_s=0, neither=0, as_predicted=0, equal_count_as_predicted=0, outputs_neither=0)
            for o in H:
                i = int(o[2]); d = [int(x, 16) for x in o[10:]]; p, q = shared_rows(m, i, int(o[3]), rul[m]); T["equal_on_both"] += int(o[7]); T["equal_count_as_predicted"] += int(o[7]) == sum(x == y for x, y in zip(p, q)); T["digests"] += len(d); T["as_predicted"] += sum(x == y for x, y in zip(d, p))
                for k, r in enumerate(SP[MK[m]]):
                    if r["name"] in CONV: e, s = d[k] == int(EXP[MK[m] + "_d"][i][k]), d[k] == int(EXP[MK[m] + "_s"][i][k]); T["conv"] += 1; T["class_d"] += e; T["class_s"] += s; T["neither"] += not (e or s)
                T["outputs_neither"] += d[-1] not in (final(m, i), final(m, i, "s"))
            if H: print(MN[m], "rows shared:", T); out[f"{tag}|rows|{m}"] = T
    for run, a in ((f"B2 split head ESP32 tail S3 {tag}", "E"), (f"B2 split head S3 tail ESP32 {tag}", "S")):
        if run not in R: continue
        cache = {}; pure = {}; hit = tot = 0; lab = {}
        for c, o in rows(R[run], "S"):
            m, k, i = int(o[1]), int(o[2]), int(o[3]); nop = len(rul[m]); D = ["D"] * nop
            if k == nop and a == "E": continue                                                          # all operators on the ESP32
            if (m, i) not in pure: pure[m, i] = split_output(m, i, 0, D, rul[m]).tobytes(); pure[m, i, "d"] = split_output(m, i, 0, D, D).tobytes()
            if (m, k, i) not in cache: cache[m, k, i] = split_output(m, i, k, D if a == "E" else rul[m], rul[m] if a == "E" else D).tobytes()
            tot += 1; h = int(o[13], 16); hit += h == fnv(cache[m, k, i]); b = bytes.fromhex("".join(o[14:-1]))
            if 0 < k < nop:
                picked = c.split()[4] == "1"; nei = h not in (fnv(pure[m, i]), fnv(pure[m, i, "d"]))              # inputs picked for their label are kept apart
                if not picked: q = out.setdefault(f"{tag}|split {a}|{m}|{k}", [0, 0]); q[0] += 1; q[1] += nei
                if m < 3:
                    g = lambda y: int(np.frombuffer(y, np.int8).argmax()); l = (g(b), g(pure[m, i, "d"]), g(pure[m, i]))
                    if l[0] != l[1] or picked: lab[m, k, i] = l; out.setdefault(f"{tag}|labels", []).append([a, m, k, i, *l, int(picked)])
        print(run, "| runs", tot, "with the output that the host predicts", hit)
        out[f"{tag}|runs {a}"] = [tot, hit]
        for m in range(4):
            q = {int(k.split("|")[3]): v for k, v in out.items() if k.startswith(f"{tag}|split {a}|{m}|")}; print("   ", MN[m], "outputs of neither board's class, by cut:", {k: f"{v[1]}/{v[0]}" for k, v in q.items() if v[1]}, "in all", sum(v[1] for v in q.values()), "of", sum(v[0] for v in q.values()))
        if lab: print("    label differs from the ESP32 alone:", sum(l[0] != l[1] for l in lab.values()), "runs,", len({(m, i) for (m, k, i), l in lab.items() if l[0] != l[1]}), "inputs; of these a label that neither board gives alone:", len({(m, i) for (m, k, i), l in lab.items() if l[0] not in l[1:]})); [print("       ", MN[m], "input", i, "cut", k, "label on the pair %d, ESP32 alone %d, ESP32-S3 alone %d" % l) for (m, k, i), l in sorted(lab.items())]
for a, b in (("s_ref", "e_ref"), ("s_refs", "e_refs")):                                                 # the same reference kernels on both chips
    if a in RUL and b in RUL:
        A, B = ({(int(o[1]), int(o[2])): o[5:] for c, o in rows(load("B_" + x)[0][f"B0 {x} alone"], "A")} for x in (a, b)); both = sorted(set(A) & set(B)); n = sum(len(A[q]) for q in both); eq = sum(x == y for q in both for x, y in zip(A[q], B[q]))
        print("ESP32-S3 with", a, "and ESP32 with", b, "| common inputs", len(both), "| operator digests", n, "equal", eq); out[f"{a}|{b}"] = [len(both), n, eq]
json.dump(out, open(RES + "board_mixed.json", "w"), default=int)
