"""10,000 flipped bits in operator outputs and 10,000 in stored weights per network (Section 7.8).
Operators are drawn in proportion to their run time on the ESP32 (results/esp32_cycles.json, from boards/b01)."""
from common import *
from ai_edge_litert import schema_py_generated as S
if __name__ == "__main__":
    SP = spec(); T = json.load(open(RES + "esp32_cycles.json"))
    for j, m in enumerate(MODELS):
        F = np.concatenate(pool(fault_worker, [(m, 1000 * j + q, 2500, T[m]) for q in range(4)])); np.save(RES + f"faults_{m}.npy", F)
        f = {c: F[:, q] for q, c in enumerate(FAULT_COLS)}; ch = f["output_changed"] == 1; lb = f["label_changed"] == 1; tau = int(f["class_step"].max())
        print(f"{m}: {len(F)} output faults | seen {(f['first_mismatch'] >= 0).sum()}, at the operator hit {(f['first_mismatch'] == f['op']).sum()} | output changed {ch.sum()}, label changed {lb.sum()} | tolerance {tau} misses {(lb & (f['step_vs_other_class'] <= tau)).sum()} label changes and {(ch & (f['step_vs_other_class'] <= tau)).sum()} output changes", flush=True)
        raw = open(MODEL + m + ".tflite", "rb").read(); Mo = S.Model.GetRootAsModel(raw, 0); g = Mo.Subgraphs(0); reg = []; base = np.frombuffer(raw, np.uint8).__array_interface__["data"][0]
        for k, r in enumerate(SP[m]):
            if "mult" not in r: continue
            for q in (1, 2): a = Mo.Buffers(g.Tensors(g.Operators(k).Inputs(q)).Buffer()).DataAsNumpy(); reg.append((k, a.__array_interface__["data"][0] - base, len(a)))
        f = np.concatenate(pool(weight_worker, [(m, 500 + 10 * j + q, 2500, reg) for q in range(4)])); np.save(RES + f"weight_faults_{m}.npy", f); seen = f[:, 4] >= 0
        print(f"    {len(f)} weight faults | seen {seen.sum()}, first at the owner {(f[seen, 4] == f[seen, 1]).sum()} | output changed {(f[:, 6] == 1).sum()}, of these without a digest mismatch {((f[:, 6] == 1) & ~seen).sum()}, label changed {(f[:, 8] == 1).sum()}", flush=True)
