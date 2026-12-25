"""Digests that a node of each arithmetic class must report for the inputs stored on the boards."""
import os, sys, numpy as np; R=os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)),"..")); sys.path.insert(0,R+"/host"); import nk
out=[]; keep={}
for m in ("ic","kws","vww","ad"):
    X=np.load(f"{R}/data/bench_{m}.npy"); T={}
    for v in ("ref_d","ref_s"):
        n=nk.Lib(v).open(m); T[v]=np.stack([n.run(x)[1] for x in X]).astype(np.uint32)
    out.append(np.array([len(X),T["ref_d"].shape[1]],np.uint32).tobytes()+T["ref_d"].tobytes()+T["ref_s"].tobytes()); keep[m+"_d"]=T["ref_d"]; keep[m+"_s"]=T["ref_s"]
    print(m,T["ref_d"].shape,"equal digests",int((T["ref_d"]==T["ref_s"]).sum()))
open(f"{R}/flash/expect.bin","wb").write(b"".join(out)); np.savez(f"{R}/data/expect.npz",**keep)
