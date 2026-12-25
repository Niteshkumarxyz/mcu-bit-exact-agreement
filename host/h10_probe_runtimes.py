"""Runs the probes of h09 on every other build: nine host libraries, three LiteRT kernel sets, six emulated Cortex-M builds.
Also sweeps the rounding offset with an own kernel, to find which unknown rules a probe would miss (Section 7.10)."""
import subprocess, tempfile, warnings
from probe import *
warnings.filterwarnings("ignore")
from ai_edge_litert import interpreter as I
HOST = [("ref_d", "D"), ("espnn_ansi", "D"), ("espnn_opt", "D"), ("espnn_skip", "D"), ("cmsis_d", "D"), ("ref_s", "S"), ("cmsis_s", "S"), ("ref_u", "U"), ("ref_t", "T")]
ARM = {"m3": "mps2-an385", "m4": "mps2-an386", "m7": "mps2-an500", "m55": "mps3-an547"}
KINDS_L = {"reference": I.OpResolverType.BUILTIN_REF, "optimized": I.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES, "XNNPACK": I.OpResolverType.BUILTIN}
if __name__ == "__main__":
    SP = spec(); Q = np.load(DATA + "probes.npz"); out = {}; first = lambda d, e: int(np.flatnonzero(d != e)[0]) if (d != e).any() else -1
    for cls in "DS":
        print(f"probes for a cluster of class {cls}: first operator that differs, for", ", ".join(MODELS), "(-1: admitted)")
        for v, own in HOST:
            f = []
            for m in MODELS: raw = open(ROOT + f"/build/probes/{m}_{cls}.tflite", "rb").read(); f.append(first(Bytes(v).open(raw).run(np.load(DATA + f"bench_{m}.npy")[int(Q[f"{m}_{cls}_in"])])[1], Q[f"{m}_{cls}_dig"]))
            out[f"{cls}/host/{v}"] = f; print(f"   {v:11s} (rule {own})", f)
        for name, rt in KINDS_L.items():
            f, iso = [], []
            for m in MODELS:
                p = ROOT + f"/build/probes/{m}_{cls}.tflite"; x = np.load(DATA + f"bench_{m}.npy")[int(Q[f"{m}_{cls}_in"])]; A = Bytes(LIBS[cls]).open(open(p, "rb").read())
                it = I.Interpreter(p, num_threads=1, experimental_preserve_all_tensors=True, experimental_op_resolver_type=rt); it.allocate_tensors(); i0 = it.get_input_details()[0]; it.set_tensor(i0["index"], x.astype(np.int8).reshape(i0["shape"]) if x.dtype == np.int8 else x.view(np.int8).reshape(i0["shape"])); it.invoke()
                outs = [o["outputs"][0] for o in it._get_ops_details() if o["op_name"] != "DELEGATE"][:A.n]; t = lambda q: it.get_tensor(q).reshape(-1).view(np.uint8)
                dump = A.run(x, dump=True, digest=0)[2]; dif = [int((t(outs[k]) != dump[A.off[k]:A.off[k + 1]]).sum()) for k in range(A.n)]; f.append(next((k for k in range(A.n) if dif[k]), -1))
                iso.append(sum(int((A.run(np.concatenate([t(q) for q in A.cross[k]]), k, k + 1, dump=True, digest=0)[2] != t(outs[k])).any()) for k in range(A.n) if "mult" in SP[m][k]))
            out[f"{cls}/litert/{name}"] = f; print(f"   LiteRT {name:10s}", f, "| operators that differ when they get their own input again", iso)
        for elf in sorted(os.listdir(ROOT + "/build")):
            if not elf.startswith("arm_"): continue
            _, cpu, fam, opt = elf.split("_")
            with tempfile.TemporaryDirectory() as d:
                os.makedirs(d + "/models"); os.makedirs(d + "/arm")
                for m in MODELS: open(d + f"/models/{m}.tflite", "wb").write(open(ROOT + f"/build/probes/{m}_{cls}.tflite", "rb").read()); open(d + f"/arm/in_{m}.bin", "wb").write(np.load(DATA + f"bench_{m}.npy")[int(Q[f"{m}_{cls}_in"])].tobytes())
                q = subprocess.run(["qemu-system-arm", "-M", ARM[cpu], "-nographic", "-monitor", "none", "-serial", "none", "-semihosting-config", "enable=on,target=native", "-kernel", f"{ROOT}/build/{elf}/a.elf"], capture_output=True, text=True, timeout=900, cwd=d)
            r = {int(l.split()[1]): np.array([int(z, 16) for z in l.split()[3:]], np.uint32) for l in q.stdout.splitlines() if l.startswith("A ")}
            f = [first(r[j], Q[f"{m}_{cls}_dig"]) for j, m in enumerate(MODELS)]; out[f"{cls}/arm/{cpu}_{opt}"] = f; print(f"   Cortex-{cpu.upper():4s} CMSIS-NN option {opt}", f, flush=True)
    # unknown rules: a step at any offset from the tie
    print("offset sweep: widest interval around the cluster's own step in which an operator does not see a constant offset, in units of the scaled product")
    for cls in "DS":
        for m in MODELS:
            raw = open(ROOT + f"/build/probes/{m}_{cls}.tflite", "rb").read(); Mo = S.ModelT.InitFromPackedBuf(raw, 0); T = Mo.subgraphs[0].tensors; A = Bytes(LIBS[cls]).open(raw); st = np.load(DATA + f"bench_{m}.npy")[int(Q[f"{m}_{cls}_in"])].reshape(-1).view(np.uint8); wide = []
            for k in range(A.n):
                if "mult" in SP[m][k]:
                    g, w, b, mu, s = geom(Mo, k, SP[m][k]); inp = Mo.subgraphs[0].operators[k].inputs[0]; i = A.cross[k].index(inp); o = sum(int(np.prod(T[t].shape)) for t in A.cross[k][:i]); xi = st[o: o + g.ih * g.iw * g.ic].view(np.int8).copy(); acc = np.zeros(g.oh * g.ow * g.oc, np.int32); P.op_acc(C.byref(g), ptr(xi), ptr(w), ptr(acc))
                    ref = A.run(st, k, k + 1, dump=True, digest=0)[2].view(np.int8); y = np.zeros(acc.size, np.int8); own = {"D": (-.5, .5), "S": (0., 0.)}[cls]
                    def seen(p, n): P.op_offset(C.byref(g), ptr(acc), ptr(b), ptr(mu), ptr(s), C.c_int64(int(round(p * 2 ** 31))), C.c_int64(int(round(n * 2 ** 31))), ptr(y)); return bool((y != ref).any())
                    assert not seen(*own), (m, k)
                    for side in range(1 if g.lo >= g.zo else 2):
                        ds = np.arange(-200, 201) / 100; miss = [d for d in ds if not seen(*(own[q] + (d if q == side else 0) for q in range(2)))]; wide.append((max(miss) - min(miss), k, side))
                st = A.run(st, k, k + 1, digest=0)[0]
            out[f"{cls}/sweep/{m}"] = wide; print("  ", m, "class", cls, "widest interval %.2f" % max(wide)[0], "| median %.2f" % np.median([q[0] for q in wide]), "| operator sides", len(wide), flush=True)
    json.dump(out, open(RES + "probe_runtimes.json", "w"))
