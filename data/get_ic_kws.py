"""MLPerf Tiny inputs for image classification and keyword spotting.
ic:  the 200 test images of CIFAR-10 (binary version, cifar-10-binary.tar.gz saved as data/cifar10.bin.tgz) named in the official index file.
kws: the 1,000 int8 feature files of the benchmark's runner repository (github.com/eembc/energyrunner, datasets/kws01)."""
import csv, tarfile, numpy as np
from paths import *
b = np.frombuffer(tarfile.open(DATA + "cifar10.bin.tgz").extractfile("cifar-10-batches-bin/test_batch.bin").read(), np.uint8).reshape(-1, 3073)
idx = np.load(TINY + "training/image_classification/perf_samples_idxs.npy"); x = b[idx, 1:].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
np.savez_compressed(DATA + "ic.npz", x=(x.astype(np.int16) - 128).astype(np.int8), y=b[idx, 0].astype(np.int64), idx=idx); print("ic", x.shape)
rows = [r for r in csv.reader(open(TINY + "evaluation/datasets/kws01/y_labels.csv")) if r]
x = np.stack([np.fromfile(RUNNER + "kws01/" + r[0].strip(), np.int8) for r in rows]); np.savez_compressed(DATA + "kws.npz", x=x, y=np.array([int(r[2]) for r in rows])); print("kws", x.shape)
