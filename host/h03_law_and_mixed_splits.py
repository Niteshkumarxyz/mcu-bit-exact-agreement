"""Offset law per operator, propagation of differences, and splits between classes D and S at every cut (Sections 7.3 and 7.4)."""
from common import *
if __name__ == "__main__":
    SP = spec(); ratios = []
    for m in MODELS:
        E = split_all(m); np.savez_compressed(RES + f"splits_{m}.npz", **E); O, P = [], []
        for k, r in enumerate(SP[m]):
            if "mult" in r: O.append(E["iso"][:, k].mean()); P.append(lam(E, k, r).mean())
        O, P = np.array(O), np.array(P); ratios += (O / P).tolist(); pd, ps = E["pd"].astype(int), E["ps"].astype(int); nc = E["ds"].shape[1] - 1
        print(m, "differing values per input: observed %.2f, predicted %.2f, largest step %d; after propagation %.0f of %d" % (O.sum(), P.sum(), E["mxs"].max(), E["prop"].sum(1).mean(), sum(r["n"] for r in SP[m])))
        lab = np.zeros(len(pd), bool); new = lab.copy()
        for nm in ("ds", "sd"):
            a = E[nm].astype(int)[:, 1:nc]; nei = ((a != pd[:, None]).any(2) & (a != ps[:, None]).any(2)).mean(0); l = a.argmax(2); lab |= (l != pd.argmax(1)[:, None]).any(1); new |= ((l != pd.argmax(1)[:, None]) & (l != ps.argmax(1)[:, None])).any(1)
            dist = max(len({x.tobytes() for x in np.concatenate([a[i], pd[i:i + 1], ps[i:i + 1]])}) for i in range(len(pd)))
            print("   first part", nm[0].upper(), "rest", nm[1].upper(), "- equal to neither class: up to %.1f%% of the inputs (cut %d), most distinct outputs of one input %d" % (nei.max() * 100, 1 + nei.argmax(), dist))
        if m != "ad": print("   inputs whose label differs from class D at some cut, either order:", int(lab.sum()), "of", len(pd), "| with a label that neither class gives:", int(new.sum()))
    print("ratio observed / predicted over", len(ratios), "operators: median %.3f, range %.2f to %.2f" % (np.median(ratios), min(ratios), max(ratios)))
