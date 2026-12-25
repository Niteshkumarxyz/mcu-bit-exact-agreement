"""Writes results/spec.json: every operator with its output shape and the fixed-point multipliers and shifts of its channels."""
import json, math, numpy as np
from common import *
from ai_edge_litert import schema_py_generated as S
def quantize_multiplier(d):
    if d == 0: return 0, 0
    f, e = math.frexp(d); q = int(math.floor(f * (1 << 31) + 0.5))
    if q == 1 << 31: q //= 2; e += 1
    return (0, 0) if e < -31 else (q, e)
def ops_of(m):
    M = S.ModelT.InitFromPackedBuf(open(MODEL + m + ".tflite", "rb").read(), 0); g = M.subgraphs[0]; out = []; names = {v: k for k, v in vars(S.BuiltinOperator).items() if isinstance(v, int)}
    for k, o in enumerate(g.operators):
        c = M.operatorCodes[o.opcodeIndex]; code = max(c.builtinCode, c.deprecatedBuiltinCode); T = [g.tensors[i] if i >= 0 else None for i in o.inputs]; y = g.tensors[o.outputs[0]]
        r = dict(k=k, name=names[code], out_shape=list(map(int, y.shape)), n=int(np.prod(y.shape)))
        if names[code] in ("CONV_2D", "DEPTHWISE_CONV_2D", "FULLY_CONNECTED"):
            sw = np.array(T[1].quantization.scale, float); si = float(T[0].quantization.scale[0]); so = float(y.quantization.scale[0])
            q = [quantize_multiplier(float(np.float64(si) * np.float64(np.float32(w)) / np.float64(so))) for w in sw]
            r.update(shift=[-e for _, e in q], mult=[a for a, _ in q], zp_out=int(y.quantization.zeroPoint[0]), w_shape=list(map(int, T[1].shape)))
        out.append(r)
    return out
if __name__ == "__main__":
    json.dump({m: ops_of(m) for m in MODELS}, open(RES + "spec.json", "w"))
    for m in MODELS: R = spec()[m]; print(m, "operators", len(R), "with a scaling step", sum("mult" in r for r in R), "output values", sum(r["n"] for r in R))
