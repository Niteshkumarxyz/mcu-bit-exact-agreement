"""Builds one probe per network for clusters of class D and of class S and tests it against every rule at every operator (Section 5.1)."""
import collections
from probe import *
if __name__ == "__main__":
    SP = spec(); res = {}; store = {}; tot = collections.Counter()
    for m in MODELS:
        X = np.load(DATA + f"bench_{m}.npy")
        for cls in "DS":
            best = None
            for i in range(12):                                            # of the first twelve stored inputs, the one whose worst distance is smallest
                q = build(m, cls, X[i]); worst = max(max(r["best"].values()) for r in q[2]); full = min(len(r["best"]) for r in q[2])
                if best is None or (-full, worst) < best[0]: best = ((-full, worst), i, q)
            (full, worst), i, (raw, new, rec) = best; nets = {r: Bytes(v).open(raw) for r, v in LIBS.items()}; A = nets[cls]; o, dig, _ = A.run(X[i]); st = X[i].reshape(-1).view(np.uint8); see = {}
            for k in range(A.n):
                y = A.run(st, k, k + 1, dump=True, digest=0)[2].view(np.int8)
                for r, n in nets.items():
                    if r != cls: see.setdefault(r, []).append(int((n.run(st, k, k + 1, dump=True, digest=0)[2].view(np.int8) != y).sum()))
                st = A.run(st, k, k + 1, digest=0)[0]
            res[f"{m}/{cls}"] = dict(input=i, worst=worst, ops=rec, seen=see); store[f"{m}_{cls}_dig"] = dig; store[f"{m}_{cls}_in"] = np.int64(i); store[f"{m}_{cls}_ops"] = np.array(sorted(new)); store[f"{m}_{cls}_bias"] = np.concatenate([new[k] for k in sorted(new)])
            os.makedirs(ROOT + "/build/probes", exist_ok=True); open(ROOT + f"/build/probes/{m}_{cls}.tflite", "wb").write(raw)
            sc = [r["k"] for r in rec]; print(f"{m} class {cls}: input {i}, {len(sc)} operators, {sum(r['channels'] for r in rec)} biases, worst distance {worst:.4f} | operators exposed: " + ", ".join(f"{r} {sum(see[r][k] > 0 for k in sc)}" for r in see) + f" | median bias shift {np.median([r['shift_steps'] for r in rec]):.2f} steps", flush=True)
            sep = {r: separable(m, cls, r) for r in see}; res[f"{m}/{cls}"]["separable"] = sep
            miss = [(r, k) for r in see for k in sc if sep[r][k] and not see[r][k]]; wrong = [(r, k) for r in see for k in sc if not sep[r][k] and see[r][k]]; tot["pairs"] += 3 * len(sc); tot["separable"] += sum(sep[r][k] > 0 for r in see for k in sc); tot["exposed"] += sum(see[r][k] > 0 for r in see for k in sc)
            print("      separable but not exposed:", miss, "| exposed though not separable:", wrong)
    print("operator and rule pairs", dict(tot)); res["total"] = tot; json.dump(res, open(RES + "probes.json", "w")); np.savez_compressed(DATA + "probes.npz", **store)
