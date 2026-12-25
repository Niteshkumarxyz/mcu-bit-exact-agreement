"""XNNPACK rounds with a single-precision scale.  How far is it from rule S?  Enumerates every step of every channel and
checks the model of XNNPACK against LiteRT on stored inputs and on the probes (Section 3.3)."""
import warnings
from probe import *
warnings.filterwarnings("ignore")
from ai_edge_litert import interpreter as I
if __name__ == "__main__":
    SP = spec(); res = {}; Q = np.load(DATA + "probes.npz"); T0 = [0, 0, 0, 0]
    for m in MODELS:
        raw = open(MODEL + m + ".tflite", "rb").read(); Mo = S.ModelT.InitFromPackedBuf(raw, 0); rows = []
        for k, r in enumerate(SP[m]):
            if "mult" not in r: continue
            g, w, b, mu, s = geom(Mo, k, r); sc = float_scales(Mo, k, g.oc); J = np.arange(g.lo - g.zo, g.hi - g.zo); steps = moved = far = out = 0
            for c in range(g.oc):
                n = -int(s[c])
                if not 1 <= n <= 20 or not mu[c]: continue
                J1, a0, a1 = first_above_float(J, int(mu[c]), n, sc[c], g.lo - g.zo, g.hi - g.zo); out += len(J) - len(J1); steps += len(J1)
                if len(J1): moved += int((a1 != a0).sum()); far = max(far, int(np.abs(a1 - a0).max()))
            rows.append((k, steps, moved, far, out))
        res[m] = rows; st = sum(q[1] for q in rows); mv = sum(q[2] for q in rows); T0[0] += st; T0[1] += mv; T0[2] = max(T0[2], max(q[3] for q in rows)); T0[3] += sum(q[2] > 0 for q in rows)
        print(f"{m}: {st} steps, {mv} of them lie at another accumulator in single precision ({100 * mv / st:.3f}%), in {sum(q[2] > 0 for q in rows)} of {len(rows)} operators, by at most {max(q[3] for q in rows)}; {sum(q[4] for q in rows)} steps lie at accumulators beyond 2^24 and were left out")
        # the model of XNNPACK against LiteRT itself
        for what, path, xs in [("stored inputs", MODEL + m + ".tflite", np.load(DATA + f"bench_{m}.npy")[:20])] + [(f"probe {c}", ROOT + f"/build/probes/{m}_{c}.tflite", np.load(DATA + f"bench_{m}.npy")[int(Q[f'{m}_{c}_in'])][None]) for c in "DS"]:
            Mq = S.ModelT.InitFromPackedBuf(open(path, "rb").read(), 0); Tn = Mq.subgraphs[0].tensors; it = I.Interpreter(path, num_threads=1, experimental_preserve_all_tensors=True, experimental_op_resolver_type=I.OpResolverType.BUILTIN); it.allocate_tensors(); i0 = it.get_input_details()[0]; bad = badS = tot = big = 0
            for x in xs:
                it.set_tensor(i0["index"], x.view(np.int8).reshape(i0["shape"])); it.invoke()
                for k, r in enumerate(SP[m]):
                    if "mult" not in r: continue
                    g, w, b, mu, s = geom(Mq, k, r); sc = float_scales(Mq, k, g.oc); o = Mq.subgraphs[0].operators[k]; xi = it.get_tensor(o.inputs[0]).reshape(-1).view(np.int8).copy(); acc = np.zeros(g.oh * g.ow * g.oc, np.int32); P.op_acc(C.byref(g), ptr(xi), ptr(w), ptr(acc)); acc = acc.reshape(-1, g.oc) + b; big = max(big, int(np.abs(acc).max()))
                    y = it.get_tensor(o.outputs[0]).reshape(-1, g.oc).astype(np.int64); e = rq_float(acc, sc, g.lo - g.zo, g.hi - g.zo) + g.zo; ys = np.zeros(acc.size, np.int8); P.op_run(C.byref(g), ptr(xi), ptr(w), ptr(b), ptr(mu), ptr(s), 1, ptr(ys)); bad += int((e != y).sum()); badS += int((ys.reshape(y.shape) != y).sum()); tot += y.size
            print(f"      {what}: {tot} values, {bad} not as the single-precision model says, {badS} not as rule S says; largest accumulator {big}", flush=True); res[f"{m}/{what}"] = (tot, bad, badS, big)
    print("all networks:", T0[0], "steps,", T0[1], "moved, in", T0[3], "operators, by at most", T0[2]); res["total"] = T0; json.dump(res, open(RES + "float_scale.json", "w"))
