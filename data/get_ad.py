"""MLPerf Tiny anomaly-detection windows: official file list, DCASE 2020 ToyCar recordings,
log-mel features as in the reference training code (n_fft 1024, hop 512, 128 mels, power 2, 5 frames)."""
import csv, io, numpy as np, soundfile as sf, librosa, remotezip, time
from paths import *
rows=[r for r in csv.reader(open(TINY+"evaluation/datasets/ad01/y_labels.csv")) if r]
names=[r[0].strip().replace("_hist_librosa.bin",".wav") for r in rows]; lab=[int(r[2]) for r in rows]
z=remotezip.RemoteZip("https://zenodo.org/records/3678171/files/dev_data_ToyCar.zip?download=1",timeout=60)
have={n.split("/")[-1]:n for n in z.namelist() if "/test/" in n}; print(len(have),[n for n in names if n not in have][:5],flush=True)
feat=[]
for i,n in enumerate(names):
    for t in range(4):
        try: d=z.read(have[n]); break
        except Exception as e: print("retry",n,e,flush=True); time.sleep(3)
    y,sr=sf.read(io.BytesIO(d),dtype="float32"); y=y if y.ndim==1 else y[:,0]
    m=librosa.feature.melspectrogram(y=y,sr=sr,n_fft=1024,hop_length=512,n_mels=128,power=2.0)
    f=20.0/2.0*np.log10(m+np.finfo(np.float32).eps); f=f[:,50:250]
    feat.append(f.T.astype(np.float32))
    if i%40==0: print(i,f.shape,sr,flush=True)
np.savez_compressed(DATA+"ad_feat.npz",f=np.stack(feat),y=np.array(lab),names=np.array(names)); print("done",np.stack(feat).shape)
