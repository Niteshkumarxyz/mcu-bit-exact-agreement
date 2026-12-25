"""Paths, inputs and the parallel workers of the host experiments."""
import json, os, sys, numpy as np, multiprocessing as mp
import nk
ROOT = nk.ROOT; DATA = ROOT + "/data/"; MODEL = ROOT + "/models/"; RES = ROOT + "/results/"; MODELS = ("ic", "kws", "vww", "ad"); MORE = ("icl", "person", "mbv2"); _X = {}   # MORE: the larger networks of h12, which use the builds with the ending _x
os.makedirs(RES, exist_ok=True)
def inputs(m):
    """Official evaluation inputs as int8; for ad seven windows from each of the 248 clips."""
    if m not in _X:
        if m == "ad": _X[m] = np.load(DATA + "ad.npz")["x"].reshape(248, 196, 640)[:, 0:196:28].reshape(-1, 640)
        else: _X[m] = np.load(DATA + f"{m}.npz")["x"]
    return _X[m]
def labels(m): return np.load(DATA + f"{m}.npz")["y"]
def spec(): q = json.load(open(RES + "spec.json")); f = RES + "spec_more.json"; return {**q, **json.load(open(f))} if os.path.exists(f) else q
def lib(v, m): return nk.Lib(v + "_x" if m in MORE else v)
def pool(fn, tasks, n=None):
    with mp.get_context("fork").Pool(n or os.cpu_count()) as p: return p.map(fn, tasks, chunksize=1)
def lam(e, k, r):
    """Expected number of values that differ between rules D and S at operator k, per input (Eq. 3 of the paper)."""
    sh = np.array(r["shift"]); ch = r["out_shape"][-1]; sh = np.repeat(sh, ch) if len(sh) == 1 else sh
    return (e[f"uns{k}"] * np.where(sh >= 1, 2.0 ** -(sh + 1.0), 0.0)).sum(1)

def split_worker(a):
    """Differences of single operators, their propagation, and both mixed-class splits at every cut."""
    m, idx, va, vb, ch, rg = a; X = inputs(m); A = lib(va, m).open(m); B = lib(vb, m).open(m); n = A.n; no = A.cut[n]
    iso = np.zeros((len(idx), n), np.int32); mxs = np.zeros((len(idx), n), np.int16); uns = [np.zeros((len(idx), ch[k]), np.int32) for k in range(n)]
    prop = np.zeros((len(idx), n), np.int32); pd, ps = (np.zeros((len(idx), no), np.int8) for _ in range(2)); ds, sd = (np.zeros((len(idx), n + 1, no), np.int8) for _ in range(2))
    for j, i in enumerate(idx):
        x = X[i]; oD, _, dD = A.run(x, dump=True, digest=0); oS, _, dS = B.run(x, dump=True, digest=0)
        pd[j] = oD.view(np.int8); ps[j] = oS.view(np.int8)
        for k in range(n): prop[j, k] = (dD[A.off[k]:A.off[k + 1]] != dS[A.off[k]:A.off[k + 1]]).sum()
        sa = np.ascontiguousarray(x).reshape(-1).view(np.uint8); sb = sa
        for c in range(n + 1):
            ds[j, c] = B.run(sa, c, n, digest=0)[0].view(np.int8) if c < n else pd[j]          # first part A, rest B
            sd[j, c] = A.run(sb, c, n, digest=0)[0].view(np.int8) if c < n else ps[j]          # first part B, rest A
            if c < n:
                na, _, ya = A.run(sa, c, c + 1, dump=True, digest=0); _, _, yb = B.run(sa, c, c + 1, dump=True, digest=0)
                ya = ya.view(np.int8).astype(np.int16); d = yb.view(np.int8).astype(np.int16) - ya
                iso[j, c] = (d != 0).sum(); mxs[j, c] = np.abs(d).max()
                uns[c][j] = ((ya > rg[c][0]) & (ya < rg[c][1])).reshape(-1, ch[c]).sum(0)        # not clipped by the range of the activation
                sa = na; sb = B.run(sb, c, c + 1, digest=0)[0]
    return dict(iso=iso, mxs=mxs, uns=uns, prop=prop, pd=pd, ps=ps, ds=ds, sd=sd)
def clamp(m):
    """Range of the output of every operator: -128 to 127, or less after a fused ReLU or ReLU6 whose zero point is not -128."""
    from ai_edge_litert import schema_py_generated as S
    M = S.ModelT.InitFromPackedBuf(open(MODEL + m + ".tflite", "rb").read(), 0); g = M.subgraphs[0]; out = []
    for k, r in enumerate(spec()[m]):
        lo, hi = -128, 127
        if "mult" in r:
            o = g.operators[k]; q = g.tensors[o.outputs[0]].quantization; z, sc, act = int(q.zeroPoint[0]), float(q.scale[0]), o.builtinOptions.fusedActivationFunction
            if act in (1, 3): lo = max(lo, z)
            if act == 3: hi = min(hi, z + int(round(6 / sc)))
        out.append((lo, hi))
    return out
def split_all(m, va="cmsis_d", vb="cmsis_s", parts=16):
    ch = [r["out_shape"][-1] for r in spec()[m]]; rg = clamp(m); R = pool(split_worker, [(m, q, va, vb, ch, rg) for q in np.array_split(np.arange(len(inputs(m))), parts)])
    E = {k: np.concatenate([r[k] for r in R]) for k in ("iso", "mxs", "prop", "pd", "ps", "ds", "sd")}
    for k in range(len(R[0]["uns"])): E[f"uns{k}"] = np.concatenate([r["uns"][k] for r in R])
    return E

def trace_worker(a):
    m, idx, v = a; X = inputs(m); n = lib(v, m).open(m); r = [n.run(X[i]) for i in idx]
    return np.stack([q[1] for q in r]), np.stack([q[0].view(np.int8) for q in r])
def traces(m, v, parts=8):
    """Digests of all operators and final outputs of library v on all inputs."""
    R = pool(trace_worker, [(m, q, v) for q in np.array_split(np.arange(len(inputs(m))), parts)])
    return np.concatenate([r[0] for r in R]), np.concatenate([r[1] for r in R])

FAULT_COLS = ["input", "op", "byte", "bit", "first_mismatch", "n_mismatch", "output_changed", "step_vs_clean", "label_changed", "step_vs_other_class", "class_step"]
def fault_worker(a):
    """Single flipped bits in operator outputs at a uniformly random instant of the run (operators weighted by their time)."""
    m, seed, count, w = a; X = inputs(m); rng = np.random.default_rng(seed); A = nk.Lib("cmsis_d").open(m); B = nk.Lib("cmsis_s").open(m); clean = {}
    w = np.asarray(w, float); w = w / w.sum(); rows = []
    for _ in range(count):
        i = int(rng.integers(len(X))); k = int(rng.choice(A.n, p=w)); by = int(rng.integers(A.opb[k])); bit = int(rng.integers(8))
        if i not in clean: o, d, _ = A.run(X[i], digest=3); clean[i] = (o.view(np.int8).astype(int), d.copy(), B.run(X[i], digest=0)[0].view(np.int8).astype(int))
        o0, d0, s0 = clean[i]; o1, d1, _ = A.run(X[i], digest=3, fault=(k, by, 1 << bit)); o1 = o1.view(np.int8).astype(int); df = np.flatnonzero(d1 != d0)
        rows.append((i, k, by, bit, df[0] if len(df) else -1, len(df), int((o1 != o0).any()), int(np.abs(o1 - o0).max()), int(o1.argmax() != o0.argmax()), int(np.abs(o1 - s0).max()), int(np.abs(o0 - s0).max())))
    return np.array(rows, np.int64)
def weight_worker(a):
    """Single flipped bits in the stored weights; they stay until the model is loaded again."""
    m, seed, count, regions = a; X = inputs(m); rng = np.random.default_rng(seed); A = nk.Lib("cmsis_d").open(m); clean = {}; rows = []
    reg = np.array(regions); size = reg[:, 2]; p = size / size.sum()
    for _ in range(count):
        i = int(rng.integers(len(X))); r = int(rng.choice(len(reg), p=p)); off = int(reg[r, 1] + rng.integers(reg[r, 2])); bit = int(rng.integers(8))
        if i not in clean: o, d, _ = A.run(X[i], digest=3); clean[i] = (o.view(np.int8).astype(int), d.copy())
        o0, d0 = clean[i]; A.weights[off] ^= (1 << bit); o1, d1, _ = A.run(X[i], digest=3); A.weights[off] ^= (1 << bit); o1 = o1.view(np.int8).astype(int); df = np.flatnonzero(d1 != d0)
        rows.append((i, reg[r, 0], off, bit, df[0] if len(df) else -1, len(df), int((o1 != o0).any()), int(np.abs(o1 - o0).max()), int(o1.argmax() != o0.argmax())))
    return np.array(rows, np.int64)
