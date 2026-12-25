"""Where Corollary 1 fails: channels whose accumulator hardly changes over the tensor.  For the seven networks, observed and predicted
numbers of values that differ between rules D and S, with and without the channels in which one accumulator holds more than half of the
unclipped values of an input."""
from probe import *
def worker(a):
    m, idx = a; raw = open(MODEL + m + ".tflite", "rb").read(); Mo = S.ModelT.InitFromPackedBuf(raw, 0); SP = spec()[m]; T = Mo.subgraphs[0].tensors; A = lib("cmsis_d", m).open(m); X = inputs(m); R = []
    for i in idx:
        st = np.ascontiguousarray(X[i]).reshape(-1).view(np.uint8)
        for k in range(A.n):
            if "mult" in SP[k]:
                g, w, b, mu, s = geom(Mo, k, SP[k]); inp = Mo.subgraphs[0].operators[k].inputs[0]; j = A.cross[k].index(inp); off = sum(int(np.prod(T[t].shape)) for t in A.cross[k][:j])
                xi = st[off: off + g.ih * g.iw * g.ic].view(np.int8).copy(); acc = np.zeros(g.oh * g.ow * g.oc, np.int32); P.op_acc(C.byref(g), ptr(xi), ptr(w), ptr(acc)); acc = acc.reshape(-1, g.oc) + b; lo, hi = g.lo - g.zo, g.hi - g.zo
                for c in range(g.oc):
                    n = -int(s[c])
                    if n < 1 or not mu[c]: continue
                    y = acc[:, c].astype(np.int32); yd, ys = rq(y, mu[c], s[c], "D"), rq(y, mu[c], s[c], "S"); u = (yd > lo) & (yd < hi); q = int(u.sum()); d = int((np.clip(yd, lo, hi) != np.clip(ys, lo, hi)).sum())
                    if q or d: R.append((k, c, q * 2.0 ** -(n + 1), d, np.unique(y[u], return_counts=True)[1].max() / q if q else 0.0, q))
            st = A.run(st, k, k + 1, digest=0)[0]
    return np.array(R)
if __name__ == "__main__":
    out = {}
    for m, n in dict(ic=40, kws=100, vww=40, ad=400, icl=40, person=40, mbv2=6).items():
        Q = np.concatenate(pool(worker, [(m, q) for q in np.array_split(np.arange(n), 8 if n >= 8 else n)])); one = (Q[:, 4] > .5) & (Q[:, 5] >= 8); r = lambda f: (Q[f, 3].sum() / n, Q[f, 2].sum() / n); a, b = r(slice(None)), r(~one)
        K = np.unique(Q[~one, 0]); ratio = np.array([Q[~one & (Q[:, 0] == k), 3].sum() / Q[~one & (Q[:, 0] == k), 2].sum() for k in K]); big = np.array([Q[~one & (Q[:, 0] == k), 2].sum() > 100 for k in K])
        ch = {(int(x), int(y)) for x, y in Q[one, :2]}; out[m] = dict(inputs=n, observed=a[0], predicted=a[1], observed_rest=b[0], predicted_rest=b[1], channels_left_out=len(ch), values_left_out=float(Q[one, 5].sum() / n), op_ratio=[float(np.median(ratio[big])), float(ratio[big].min()), float(ratio[big].max())] if big.any() else None)
        print(m, n, "inputs | all channels: observed %.1f, predicted %.1f, ratio %.2f | without %d channel(s) with a repeated accumulator: observed %.1f, predicted %.1f, ratio %.3f | operators with more than 100 expected: median, least, largest ratio" % (*a, a[0] / a[1], len(ch), *b, b[0] / b[1]), np.round(out[m]["op_ratio"], 3) if out[m]["op_ratio"] else "", flush=True)
    json.dump(out, open(RES + "constant_channels.json", "w"))
