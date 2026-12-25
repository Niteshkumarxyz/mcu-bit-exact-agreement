"""Do builds of one class agree?  Digests of every operator for all official inputs and seven libraries (Sections 7.2 and 7.4)."""
from common import *
if __name__ == "__main__":
    for m in MODELS:
        d = {}
        for v in nk.VARIANTS: d["d_" + v], d["o_" + v] = traces(m, v)
        np.savez_compressed(RES + f"agreement_{m}.npz", **{k: x for k, x in d.items() if "espnn" not in k}); np.savez_compressed(RES + f"agreement_{m}_espnn.npz", **{k: x for k, x in d.items() if "espnn" in k}); D, S = d["d_cmsis_d"], d["d_cmsis_s"]; oD, oS = d["o_cmsis_d"].astype(int), d["o_cmsis_s"].astype(int)
        print(m, "inputs", len(D), "| class D:", [v for v in nk.VARIANTS if (d["d_" + v] == D).all()], "| class S:", [v for v in nk.VARIANTS if (d["d_" + v] == S).all()])
        print("   D against S: equal digests %d of %d, equal outputs %d, largest step %d" % ((D == S).sum(), D.size, (oD == oS).all(1).sum(), np.abs(oD - oS).max()), end="")
        if m != "ad": y = labels(m); print(", labels changed %d, accuracy D %.4f S %.4f" % ((oD.argmax(1) != oS.argmax(1)).sum(), (oD.argmax(1) == y).mean(), (oS.argmax(1) == y).mean()))
        else: print()
