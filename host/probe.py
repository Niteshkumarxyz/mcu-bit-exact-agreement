"""Admission probes: a network whose biases are changed so that one inference tests the rounding step of every operator.

Only the biases of the model file change.  For a cluster of rule A the builder walks through the operators.  In each output
channel it takes one value and shifts the bias so that its accumulator lies directly below or directly above a step of A.
A build of another rule rounds this value differently, so its digest differs at the first operator that follows another rule."""
import ctypes as C
from common import *
from h05_partition import P, G, geom, ptr
from ai_edge_litert import schema_py_generated as S
RULE = {"D": 0, "S": 1, "U": 2, "T": 3}; LIBS = {"D": "ref_d", "S": "ref_s", "U": "ref_u", "T": "ref_t"}
# P and N: step above or below zero; + and -: accumulator directly above or below the step.  The first two kinds expose the three other rules.
KINDS = {"D": ("P+", "N-", "N+", "P-"), "S": ("P-", "N+", "N-", "P+")}
def rq(a, M, sh, rule):
    y = np.zeros(len(a), np.int32); a = np.ascontiguousarray(a, np.int32); P.rq_all(ptr(a), len(a), int(M), int(sh), RULE[rule], ptr(y)); return y
def first_above(j, M, n, rule):
    """Smallest accumulator that a rule maps to j+1 or more (n >= 1), and the distances of this accumulator and of the one below it
    from the step, in units of the scaled product v = a M / 2^31.  `rule` is D, S, U, T or a number: a step at the tie plus that offset."""
    j = np.asarray(j, np.int64); step = (2 * j + 1) << (n + 30); one = 1 << 31
    off = {"D": np.where(j >= 0, -one // 2, one // 2), "S": 0, "U": -one // 2, "T": np.where(j >= 0, 0, one)}[rule] if isinstance(rule, str) else int(round(rule * one))
    step = step + off; a = -((-step) // int(M)); up = (a * int(M) - step) / 2.0 ** 31; return a, up, int(M) / 2.0 ** 31 - up
f32 = np.float32
def float_scales(Mo, k, oc):
    """Scale factors of XNNPACK: input scale x filter scale / output scale, all in single precision."""
    g = Mo.subgraphs[0]; o = g.operators[k]; t = [g.tensors[i] for i in o.inputs]; y = g.tensors[o.outputs[0]]; q = (f32(t[0].quantization.scale[0]) * np.array(t[1].quantization.scale, f32) / f32(y.quantization.scale[0])).astype(f32)
    return np.repeat(q, oc) if len(q) == 1 else q
def rq_float(a, sc, lo, hi):
    """xnn_qs8_requantize_fp32 without the zero point: single-precision product, ties to even."""
    return np.clip(np.rint(np.asarray(a, np.int32).astype(f32) * sc), f32(lo), f32(hi)).astype(np.int64)
def first_above_float(J, M, n, sc, lo, hi):
    """Steps of rule S and of the single-precision rule, for the steps below accumulator 2^24."""
    a0 = first_above(J, M, n, "S")[0]; ok = np.abs(a0) < 2 ** 24 - 4; J1, a0 = J[ok], a0[ok]
    if not len(J1): return J1, a0, a0
    A = a0[:, None] + np.arange(-3, 4); up = rq_float(A, sc, lo, hi) >= J1[:, None] + 1; assert up[:, -1].all() and not up[:, 0].any(); return J1, a0, A[np.arange(len(J1)), up.argmax(1)]
def file_offsets(raw):
    """Byte offset of the bias array of every operator that has one."""
    Mo = S.Model.GetRootAsModel(raw, 0); g = Mo.Subgraphs(0); base = np.frombuffer(raw, np.uint8).__array_interface__["data"][0]; out = {}; seen = set()
    for k in range(g.OperatorsLength()):
        o = g.Operators(k)
        if o.InputsLength() > 2 and o.Inputs(2) >= 0:
            b = g.Tensors(o.Inputs(2)).Buffer(); d = Mo.Buffers(b).DataAsNumpy(); assert b not in seen; seen.add(b); out[k] = (d.__array_interface__["data"][0] - base, len(d) // 4)
    return out
def build(m, cls, x, reach=6, single=True):
    """single=False: no channel is spent on the single-precision rule, for operators with one or two channels.  Returns the changed model file, the changed biases per operator, and one record per operator."""
    raw = open(MODEL + m + ".tflite", "rb").read(); Mo = S.ModelT.InitFromPackedBuf(raw, 0); SP = spec()[m]; T = Mo.subgraphs[0].tensors; off = file_offsets(raw)
    A = lib(LIBS[cls], m).open(m); st = np.ascontiguousarray(x).reshape(-1).view(np.uint8); new = {}; rec = []; out = bytearray(raw)
    for k in range(A.n):
        if "mult" in SP[k]:
            g, w, b, mu, s = geom(Mo, k, SP[k]); inp = Mo.subgraphs[0].operators[k].inputs[0]; i = A.cross[k].index(inp); o = sum(int(np.prod(T[t].shape)) for t in A.cross[k][:i])
            xi = st[o: o + g.ih * g.iw * g.ic].view(np.int8).copy(); acc = np.zeros(g.oh * g.ow * g.oc, np.int32); P.op_acc(C.byref(g), ptr(xi), ptr(w), ptr(acc)); acc = acc.reshape(-1, g.oc).astype(np.int64)
            lo, hi = g.lo - g.zo, g.hi - g.zo; kinds = [q for q in KINDS[cls] if q[0] == "P" and hi > 0 or q[0] == "N" and lo < 0]; nb = b.astype(np.int64).copy(); got = {}; J = np.arange(lo, hi)
            taken = set()
            if cls == "S" and single:                                                                        # one channel for the single-precision rule, where it differs from S at all
                sc = float_scales(Mo, k, g.oc); cand = []
                for c in range(g.oc):
                    if 1 <= -int(s[c]) <= 20 and mu[c]:
                        J1, a0, a1 = first_above_float(J, int(mu[c]), -int(s[c]), sc[c], lo, hi)
                        for q in np.flatnonzero(a0 != a1): want = int(min(a0[q], a1[q])); dist = np.abs(acc[:, c] + b[c] - want); cand.append((int(dist.min()) * float(mu[c]) / 2.0 ** (31 - s[c]), c, want, int(dist.argmin())))
                if cand: _, c, want, pos = min(cand); nb[c] = want - acc[pos, c]; taken.add(c); got["E"] = [0.0]
            quiet = {c: not ((lambda r: (r > lo) & (r < hi))(rq((acc[:, c] + b[c]).astype(np.int32), mu[c], s[c], cls))).any() for c in range(g.oc)}
            for c in sorted(range(g.oc), key=quiet.get):                                          # channels that this input keeps silent come last
                n = -int(s[c]); M = int(mu[c]); missing = [q for q in kinds if q not in got]
                if c in taken or (quiet[c] and not missing): continue
                if not 1 <= n <= 20 or M == 0: continue                                              # beyond 20 bits no 32-bit accumulator of the network reaches a step
                nat = rq((acc[:, c] + b[c]).astype(np.int32), M, s[c], cls); live = (nat > lo) & (nat < hi)
                a, up, down = first_above(J, M, n, cls); q0, q1 = (nat[live].min(), nat[live].max()) if live.any() else (max(lo, 0), max(lo, 0) + reach)
                for kd in sorted(kinds, key=lambda q: (len(got.get(q, ())), kinds.index(q))):     # the kind that this operator has used least
                    r = 255 if g.oc <= 16 or quiet[c] else reach                                  # small operators and silent channels may use any step
                    ok = (J >= 0 if kd[0] == "P" else J < 0) & (J >= q0 - r) & (J <= q1 + r)
                    if ok.any(): break
                else: continue
                e = np.where(ok, up if kd[1] == "+" else down, np.inf); q = int(e.argmin()); want = int(a[q]) - (kd[1] == "-")
                pos = int(np.abs(acc[:, c] + b[c] - want).argmin()); nb[c] = want - acc[pos, c]; got.setdefault(kd, []).append(float(e[q]))
            assert np.abs(nb).max() < 2 ** 31; nb = nb.astype(np.int32); a0, ln = off[k]; assert ln == g.oc and (np.frombuffer(raw, np.int32, ln, a0) == b).all()
            out[a0: a0 + 4 * ln] = nb.tobytes(); A.weights[a0: a0 + 4 * ln] = np.frombuffer(nb.tobytes(), np.uint8); new[k] = nb
            rec.append(dict(k=k, name=SP[k]["name"], values=int(acc.size), channels=int(g.oc), used=sum(map(len, got.values())), best={q: min(v) for q, v in got.items() if q != "E"}, single="E" in got,
                            shift_steps=float(np.median(np.abs(nb.astype(np.int64) - b) * mu / 2.0 ** (31 - s)))))
        st = A.run(st, k, k + 1, digest=0)[0]
    return bytes(out), new, rec
def separable(m, ra, rb):
    """Per operator: number of accumulators, over all channels and unclipped steps, that the two rules map to different outputs."""
    Mo = S.ModelT.InitFromPackedBuf(open(MODEL + m + ".tflite", "rb").read(), 0); out = {}
    for k, r in enumerate(spec()[m]):
        if "mult" not in r: continue
        g, w, b, mu, s = geom(Mo, k, r); J = np.arange(g.lo - g.zo, g.hi - g.zo); out[k] = 0
        for c in range(g.oc):
            if 1 <= -s[c] <= 20 and mu[c]: out[k] += int(np.abs(first_above(J, mu[c], -int(s[c]), ra)[0] - first_above(J, mu[c], -int(s[c]), rb)[0]).sum())
    return out
class Bytes(nk.Lib):
    def open(s, data): return nk.Net(s, data)
