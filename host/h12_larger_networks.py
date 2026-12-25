"""Three further networks: the larger ResNet for CIFAR-10 (icl), the person detector of TensorFlow Lite Micro (person) and MobileNetV2 for
ImageNet (mbv2).  Agreement within a class, differences between classes D and S against Eq. 3, mixed splits, and one probe per class.
    python3 build_host.py ref_d ref_s ref_u ref_t espnn_opt cmsis_d cmsis_s --more      and      python3 ../data/get_more.py"""
import collections, time
from probe import *
import h01_operators as h01, common
BUILDS = ("ref_d", "espnn_opt", "cmsis_d", "ref_s", "cmsis_s"); NS = {"icl": 200, "person": 200, "mbv2": 20}; NP = {"icl": 6, "person": 6, "mbv2": 2}
class More(Bytes):
    def __init__(s, v): super().__init__(v + "_x")
if __name__ == "__main__":
    json.dump({m: h01.ops_of(m) for m in MORE}, open(RES + "spec_more.json", "w")); SP = spec(); out = {}; store = {}
    for m in MORE:
        t0 = time.time(); X = inputs(m); d = {v: traces(m, v) for v in BUILDS}; D, S1 = d["cmsis_d"], d["cmsis_s"]; oD, oS = D[1].astype(int), S1[1].astype(int); sc = [k for k, r in enumerate(SP[m]) if "mult" in r]
        r = out[m] = dict(ops=len(SP[m]), scaled=len(sc), values=sum(q["n"] for q in SP[m]), scaled_values=sum(SP[m][k]["n"] for k in sc), bytes=os.path.getsize(MODEL + m + ".tflite"), inputs=len(X), class_d=[v for v in BUILDS if (d[v][0] == D[0]).all() and (d[v][1] == D[1]).all()], class_s=[v for v in BUILDS if (d[v][0] == S1[0]).all() and (d[v][1] == S1[1]).all()],
                 same_output=int((oD == oS).all(1).sum()), same_top1=int((oD.argmax(1) == oS.argmax(1)).sum()), step=int(np.abs(oD - oS).max()), first_diff=[int(np.flatnonzero(a != b)[0]) if (a != b).any() else -1 for a, b in zip(D[0], S1[0])])
        if m == "icl": y = labels(m); r.update(acc_d=float((oD.argmax(1) == y).mean()), acc_s=float((oS.argmax(1) == y).mean()))
        print(m, {k: v for k, v in r.items() if k != "first_diff"}, "first differing operator, median", np.median(r["first_diff"]), "%.0f s" % (time.time() - t0), flush=True)
        common._X[m] = X[:NS[m]]; E = split_all(m, parts=8); obs = np.array([E["iso"][:, k].mean() for k in sc]); pre = np.array([lam(E, k, SP[m][k]).mean() for k in sc]); other = {f"{k} {SP[m][k]['name']}": float(E["iso"][:, k].mean()) for k in range(len(SP[m])) if k not in sc and E["iso"][:, k].any()}
        pd, ps = E["pd"].astype(int), E["ps"].astype(int); nc = len(SP[m]); nei = max(float(((E[q].astype(int)[:, 1:nc] != pd[:, None]).any(2) & (E[q].astype(int)[:, 1:nc] != ps[:, None]).any(2)).mean(0).max()) for q in ("ds", "sd"))
        r.update(law_inputs=NS[m], observed=float(obs.sum()), predicted=float(pre.sum()), ratio=[float(obs[pre > 0].sum() / pre[pre > 0].sum()), float(np.median((obs / np.where(pre > 0, pre, np.nan))[pre * NS[m] > 100])), float(np.nanmin((obs / np.where(pre > 0, pre, np.nan))[pre * NS[m] > 100])), float(np.nanmax((obs / np.where(pre > 0, pre, np.nan))[pre * NS[m] > 100]))], per_op=[[int(k), float(a), float(b)] for k, a, b in zip(sc, obs, pre)], largest_single=int(E["mxs"].max()), propagated=float(E["prop"].sum(1).mean()), unscaled_ops_that_differ=other, neither=nei)
        print("   differing values per input: observed %.1f, predicted %.1f | per operator with more than 100 expected: median ratio %.3f, range %.3f to %.3f | largest step %d | after propagation %.0f | operators without own scaling that differ: %s | mixed split equal to neither class: up to %.0f%% of inputs  (%.0f s)" % (r["observed"], r["predicted"], *r["ratio"][1:], r["largest_single"], r["propagated"], other, nei * 100, time.time() - t0), flush=True)
        for cls in "DS":
            best = None
            for i in range(NP[m]):
                q = build(m, cls, X[i]); worst = max(max(z["best"].values()) for z in q[2] if z["best"]); full = min(len(z["best"]) for z in q[2])
                if best is None or (-full, worst) < best[0]: best = ((-full, worst), i, q)
            (full, worst), i, (raw, new, rec) = best; nets = {a: More(v).open(raw) for a, v in LIBS.items()}; A = nets[cls]; dig = {a: n.run(X[i])[1] for a, n in nets.items()}; dig["fast " + cls] = More("cmsis_d" if cls == "D" else "cmsis_s").open(raw).run(X[i])[1]; st = X[i].reshape(-1).view(np.uint8); see = {}
            for k in range(A.n):
                if k in sc:
                    y = A.run(st, k, k + 1, dump=True, digest=0)[2]
                    for a, n in nets.items():
                        if a != cls: see.setdefault(a, {})[k] = int((n.run(st, k, k + 1, dump=True, digest=0)[2] != y).sum())
                st = A.run(st, k, k + 1, digest=0)[0]
            sep = {a: separable(m, cls, a) for a in see}; ns = sum(sep[a][k] > 0 for a in see for k in sc); ex = sum(see[a][k] > 0 for a in see for k in sc); miss = [(a, k) for a in see for k in sc if sep[a][k] and not see[a][k]]; wrong = [(a, k) for a in see for k in sc if not sep[a][k] and see[a][k]]
            more = []
            if miss:                                                                              # operators with two channels cannot hold every kind in one probe
                raw2 = build(m, cls, X[i], single=False)[0]; n2 = {a: More(v).open(raw2) for a, v in LIBS.items()}; st = X[i].reshape(-1).view(np.uint8)
                for k in range(A.n):
                    y = n2[cls].run(st, k, k + 1, dump=True, digest=0)[2]; more += [[a, k] for a, kk in miss if kk == k and (n2[a].run(st, k, k + 1, dump=True, digest=0)[2] != y).any()]; st = n2[cls].run(st, k, k + 1, digest=0)[0]
            r[f"probe_{cls}"] = dict(input=i, worst=worst, biases=int(sum(z["channels"] for z in rec)), pairs=3 * len(sc), separable=ns, exposed=ex, missed=miss, second_probe=more, wrong=wrong, first={a: int(np.flatnonzero(g != dig[cls])[0]) if (g != dig[cls]).any() else -1 for a, g in dig.items()})
            print("   probe class", cls, {k: v for k, v in r[f"probe_{cls}"].items()}, "(%.0f s)" % (time.time() - t0), flush=True)
        json.dump(out, open(RES + "larger_networks.json", "w"))
