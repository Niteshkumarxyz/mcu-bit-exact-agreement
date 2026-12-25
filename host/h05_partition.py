"""Partition of single operators over 2, 3, 4 and 8 nodes: rows, output channels, input channels with 32-bit or rounded partial sums,
and the rates at which random accumulators separate the four rules (Sections 7.3 and 7.5).  Needs build/libpart.so:
    gcc -O3 -march=native -shared -fPIC -o build/libpart.so core/part.c -lm"""
import ctypes as C
from common import *
from ai_edge_litert import schema_py_generated as S
P = C.CDLL(ROOT + "/build/libpart.so"); RN = "DSUT"; ptr = lambda a: a.ctypes.data_as(C.c_void_p)
class G(C.Structure): _fields_ = [(f, C.c_int) for f in "ih iw ic kh kw oh ow oc sh sw ph pw dw zi zo lo hi".split()]
def geom(M, k, sp):
    g = M.subgraphs[0]; o = g.operators[k]; t = [g.tensors[i] for i in o.inputs]; y = g.tensors[o.outputs[0]]; nm = sp["name"]; bo = o.builtinOptions
    w = np.frombuffer(bytes(M.buffers[t[1].buffer].data), np.int8).copy(); b = np.frombuffer(bytes(M.buffers[t[2].buffer].data), np.int32).copy() if len(o.inputs) > 2 and o.inputs[2] >= 0 else None
    zo = int(y.quantization.zeroPoint[0]); zi = int(t[0].quantization.zeroPoint[0]); act = bo.fusedActivationFunction; so = float(y.quantization.scale[0]); lo, hi = -128, 127
    if act == 1: lo = max(lo, zo)
    if act == 3: lo, hi = max(lo, zo), min(hi, zo + int(round(6 / so)))
    if nm == "FULLY_CONNECTED": q = G(1, 1, int(t[1].shape[1]), 1, 1, 1, 1, int(t[1].shape[0]), 1, 1, 0, 0, 0, zi, zo, lo, hi)
    else:
        ih, iw, ic = [int(v) for v in t[0].shape[1:]]; oh, ow, oc = [int(v) for v in y.shape[1:]]; kh, kw = int(t[1].shape[1]), int(t[1].shape[2]); sh, sw = bo.strideH, bo.strideW; same = bo.padding == 0
        q = G(ih, iw, ic, kh, kw, oh, ow, oc, sh, sw, max(0, (oh - 1) * sh + kh - ih) // 2 if same else 0, max(0, (ow - 1) * sw + kw - iw) // 2 if same else 0, int(nm == "DEPTHWISE_CONV_2D"), zi, zo, lo, hi)
    mu = np.array(sp["mult"], np.int32); s = -np.array(sp["shift"], np.int32)
    if len(mu) == 1: mu, s = np.repeat(mu, q.oc), np.repeat(s, q.oc)
    return q, w, (b if b is not None else np.zeros(q.oc, np.int32)), mu.astype(np.int32), s.astype(np.int32)
if __name__ == "__main__":
    SPEC = spec(); rng = np.random.default_rng(20261225); acc = {}; tally = {}
    print("rate at which two rules differ, in units of 2^-(n+1), positive / negative accumulators")
    for n in range(1, 13):
        cnt = np.zeros((4, 4, 2), np.int64); tot = np.zeros(2, np.int64); mx = C.c_int32(0)
        for _ in range(16):
            x = rng.integers(-(2 ** (n + 8)), 2 ** (n + 8), 2 ** 21, dtype=np.int32); m0 = int(rng.integers(2 ** 30, 2 ** 31)); P.rule_pairs(ptr(x), len(x), m0, n, ptr(cnt), ptr(tot), C.byref(mx))
        acc[n] = cnt / tot * 2 ** (n + 1); assert mx.value <= 1
        print("  shift", n, "  ".join(f"{RN[a]}{RN[b]} {acc[n][a, b, 0]:.3f}/{acc[n][a, b, 1]:.3f}" for a in range(4) for b in range(a + 1, 4)))
    def add(key, bad, n): q = tally.setdefault(key, [0, 0]); q[0] += int(bad); q[1] += int(n)
    for m in MODELS:
        Mo = S.ModelT.InitFromPackedBuf(open(MODEL + m + ".tflite", "rb").read(), 0); X = inputs(m); L = {r: nk.Lib(v).open(m) for r, v in zip(RN, ("cmsis_d", "cmsis_s", "ref_u", "ref_t"))}; A = L["D"]
        for i in range(3):
            st = np.ascontiguousarray(X[i]).reshape(-1).view(np.uint8)
            for k in range(A.n):
                if "mult" in SPEC[m][k]:
                    g, w, b, mu, s = geom(Mo, k, SPEC[m][k]); T = Mo.subgraphs[0].tensors; inp = Mo.subgraphs[0].operators[k].inputs[0]; j = A.cross[k].index(inp); off = sum(int(np.prod(T[t].shape)) for t in A.cross[k][:j]); x = st[off: off + g.ih * g.iw * g.ic].view(np.int8).copy(); y = {}
                    for a, r in enumerate(RN):
                        y[r] = np.zeros(g.oh * g.ow * g.oc, np.int8); P.op_run(C.byref(g), ptr(x), ptr(w), ptr(b), ptr(mu), ptr(s), a, ptr(y[r])); add(("own kernel against the runtime, rule " + r, 1), (y[r] != L[r].run(st, k, k + 1, dump=True, digest=0)[2].view(np.int8)).sum(), len(y[r]))
                    un = (y["D"] > -128) & (y["D"] < 127)
                    for N in (2, 3, 4, 8):
                        od = rng.permutation(N).astype(np.int32)
                        for mode, nm in ((0, "rows"), (1, "output channels"), (2, "input channels, 32-bit partial sums"), (3, "input channels, rounded partial sums")):
                            for r in range(4):
                                z = np.zeros_like(y["D"])
                                if P.op_part(C.byref(g), ptr(x), ptr(w), ptr(b), ptr(mu), ptr(s), mode, N, ptr(np.full(N, r, np.int32)), ptr(od), ptr(z)): continue
                                add((nm, N), (z != y[RN[r]]).sum(), len(z))
                                if mode == 3: add((nm + ", unclipped values", N), (z != y[RN[r]])[un].sum(), un.sum())
                st = A.run(st, k, k + 1, digest=0)[0]
    for kk, v in tally.items(): print(kk, "differing", v[0], "of", v[1], "share %.4f" % (v[0] / v[1]))
    json.dump({"pairs": {str(n): a.tolist() for n, a in acc.items()}, "tally": [[list(map(str, a)), b] for a, b in tally.items()]}, open(RES + "partition.json", "w"))
