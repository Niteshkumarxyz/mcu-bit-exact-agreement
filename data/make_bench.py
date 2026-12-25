"""Packs the four int8 models and a subset of the official inputs into one flash image."""
import numpy as np, struct, zlib, hashlib, sys
from paths import ROOT as R
ad=np.load(f"{R}/data/ad_feat.npz"); s,z=0.3910152316093445,89
F=ad["f"]; W=np.stack([F[:,t:t+5].reshape(len(F),-1) for t in range(196)],1)           # files x windows x 640
Q=np.clip(np.round(W/s)+z,-128,127).astype(np.int8); np.savez_compressed(f"{R}/data/ad.npz",x=Q.reshape(-1,640),y=np.repeat(ad["y"],196),fid=np.repeat(np.arange(len(F)),196)); print("ad windows",Q.shape,Q.min(),Q.max())
ic=np.load(f"{R}/data/ic.npz")["x"]; kw=np.load(f"{R}/data/kws.npz")["x"]; v=np.load(f"{R}/data/vww.npz")
pos=np.where(v["y"]==1)[0][:20]; neg=np.where(v["y"]==0)[0][:20]; vi=np.stack([pos,neg],1).reshape(-1)
sets={"ic":(ic,np.arange(200)),"kws":(kw,np.arange(400)),"vww":(v["x"],vi),"ad":(Q[:,98],np.arange(len(F)))}
np.savez(f"{R}/data/bench_index.npz",**{k:s[1] for k,s in sets.items()})
order=["ic","kws","vww","ad"]; blob=bytearray(); table=[]; base=16+20*len(order)
def put(b):
    while (base+len(blob))%64: blob.append(0)
    o=base+len(blob); blob.extend(b); return o
for m in order:
    d=open(f"{R}/models/{m}.tflite","rb").read(); x=sets[m][0][sets[m][1]] if m!="ad" else sets[m][0]
    x=np.ascontiguousarray(x).reshape(len(x),-1); np.save(f"{R}/data/bench_{m}.npy",x)
    mo=put(d); io=put(x.tobytes()); table.append((mo,len(d),io,len(x),x.shape[1])); print(m,table[-1])
body=b"".join(struct.pack("<5I",*t) for t in table)+bytes(blob)
img=struct.pack("<4I",0x3144424E,len(order),16+len(body),zlib.crc32(body))+body
open(f"{R}/firmware/bench.bin","wb").write(img); print("image",len(img),"of",0x2E0000,hashlib.sha256(img).hexdigest()[:16])
