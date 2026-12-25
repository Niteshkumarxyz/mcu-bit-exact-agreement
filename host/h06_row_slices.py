"""Whole networks with every convolution computed in two slices of rows, for all nine host libraries (Table 6)."""
from common import *
if __name__ == "__main__":
    X = {m: np.load(DATA + f"bench_{m}.npy") for m in ("ic", "kws", "vww")}; N = {"ic": 20, "kws": 40, "vww": 10}; R = {}
    for v in ("ref_d", "ref_s", "ref_u", "ref_t", "espnn_ansi", "espnn_opt", "espnn_skip", "cmsis_d", "cmsis_s"):
        L = nk.Lib(v)
        for m in X:
            A = L.open(m); bad = tot = 0
            for i in range(N[m]):
                L.set_part(-1); d0 = A.run(X[m][i])[1].copy()
                for s in (10, 25, 50, 75, 90): L.set_part(2, s); d1 = A.run(X[m][i])[1]; bad += int((d1 != d0).sum()); tot += A.n
            L.set_part(-1); R[f"{v}/{m}"] = (bad, tot)
        print(v, {m: R[f"{v}/{m}"] for m in X}, flush=True)
    print("differing digests", sum(a for a, _ in R.values()), "of", sum(b for _, b in R.values())); json.dump(R, open(RES + "row_slices.json", "w"))
