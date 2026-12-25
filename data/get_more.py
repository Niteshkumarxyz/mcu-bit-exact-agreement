"""Inputs of the three larger networks of host/h12: the CIFAR-10 images of `ic`, the visual-wake-words images in grey (person)
and the same COCO photographs at 224 x 224 with the usual ImageNet normalization (mbv2).  Needs coco/ from get_vww.py."""
import os, sys, numpy as np
from PIL import Image
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "host"))
from ai_edge_litert import schema_py_generated as S
HERE = os.path.dirname(os.path.abspath(__file__)); COCO = sys.argv[1] if len(sys.argv) > 1 else HERE + "/coco"
def quant(m):
    M = S.ModelT.InitFromPackedBuf(open(f"{HERE}/../models/{m}.tflite", "rb").read(), 0); g = M.subgraphs[0]; t = g.tensors[g.inputs[0]]; return float(t.quantization.scale[0]), int(t.quantization.zeroPoint[0]), list(map(int, t.shape))
def crop(i, n):
    im = Image.open(f"{COCO}/{i}.jpg").convert("RGB"); w, h = im.size; s = min(w, h); return im.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s)).resize((n, n), Image.BILINEAR)
for m in ("icl", "person", "mbv2"): print(m, "input scale, zero point, shape", quant(m))
x = np.load(HERE + "/ic.npz"); np.savez_compressed(HERE + "/icl.npz", x=x["x"], y=x["y"])
v = np.load(HERE + "/vww.npz"); ids = [str(i) for i in v["ids"]]
g = np.stack([np.asarray(crop(i, 96).convert("L"), np.int16) for i in ids]); np.savez_compressed(HERE + "/person.npz", x=(g - 128).astype(np.int8), y=v["y"], ids=v["ids"])
sc, zp, _ = quant("mbv2"); mean, std = np.array([0.485, 0.456, 0.406], np.float32), np.array([0.229, 0.224, 0.225], np.float32); n = 100
z = np.stack([np.clip(np.round(((np.asarray(crop(i, 224), np.float32) / 255 - mean) / std).transpose(2, 0, 1) / sc) + zp, -128, 127).astype(np.int8) for i in ids[:n]])
np.savez_compressed(HERE + "/mbv2.npz", x=z, ids=v["ids"][:n]); print(x["x"].shape, g.shape, z.shape)
