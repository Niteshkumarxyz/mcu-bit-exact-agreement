"""Which rule does each LiteRT kernel set follow?  Every operator output of LiteRT is compared with the four rules (Table 2)."""
import warnings, collections
from common import *
warnings.filterwarnings("ignore")
from ai_edge_litert import interpreter as I
RULES = {"D": "cmsis_d", "S": "cmsis_s", "U": "ref_u", "T": "ref_t"}; NX = {"ic": 40, "kws": 100, "vww": 40, "ad": 400}
KINDS = {"reference": I.OpResolverType.BUILTIN_REF, "optimized": I.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES, "XNNPACK": I.OpResolverType.BUILTIN}
if __name__ == "__main__":
    SP = spec(); res = {}
    for m in MODELS:
        X = inputs(m)[:NX[m]]; nets = {r: nk.Lib(v).open(m) for r, v in RULES.items()}; A = nets["D"]
        for name, rt in KINDS.items():
            it = I.Interpreter(MODEL + m + ".tflite", num_threads=1, experimental_preserve_all_tensors=True, experimental_op_resolver_type=rt); it.allocate_tensors(); i0 = it.get_input_details()[0]
            outs = [o["outputs"][0] for o in it._get_ops_details() if o["op_name"] != "DELEGATE"][:A.n]; mis = {r: np.zeros(A.n, np.int64) for r in RULES}
            for x in X:
                it.set_tensor(i0["index"], np.asarray(x, dtype=i0["dtype"]).reshape(i0["shape"])); it.invoke(); t = lambda q: it.get_tensor(q).reshape(-1).view(np.uint8)
                for k in range(A.n):
                    st = np.concatenate([t(q) for q in A.cross[k]]); y = t(outs[k]).view(np.int8)
                    for r, n in nets.items(): mis[r][k] += (n.run(st, k, k + 1, dump=True, digest=0)[2].view(np.int8) != y).sum()
            res[f"{m}/{name}"] = {r: v.tolist() for r, v in mis.items()}; by = collections.OrderedDict()
            for k in range(A.n):
                q = [r for r in RULES if mis[r][k] == 0]; by.setdefault((SP[m][k]["name"], "=".join(q) if q else "none, differing values " + ", ".join(f"{r} {mis[r][k]}" for r in RULES)), []).append(k)
            print(m, name, len(X), "inputs"); [print("   ", o, ks, "->", q) for (o, q), ks in by.items()]
    json.dump(res, open(RES + "litert_rules.json", "w"))
