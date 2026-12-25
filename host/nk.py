"""Python access to the kernel-variant libraries built by build_host.py."""
import ctypes as C, os, numpy as np
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
class Lib:
    def __init__(s, name):
        s.name = name; L = s.L = C.CDLL(f"{ROOT}/build/libnk_{name}.so", mode=C.RTLD_LOCAL)
        L.nk_open.restype = C.c_void_p; L.nk_open.argtypes = [C.c_char_p, C.c_size_t]
        for f in ("nk_close", "nk_ops", "nk_arena"): getattr(L, f).argtypes = [C.c_void_p]
        for f in ("nk_cut_bytes", "nk_op_bytes", "nk_cut_tensors"): getattr(L, f).argtypes = [C.c_void_p, C.c_int]
        L.nk_cut_tensor.argtypes = [C.c_void_p, C.c_int, C.c_int]
        L.nk_model.restype = C.POINTER(C.c_uint8); L.nk_model.argtypes = [C.c_void_p]
        L.nk_exec.argtypes = [C.c_void_p, C.c_int, C.c_int] + [C.c_void_p] * 4 + [C.c_int, C.c_uint32, C.c_uint8, C.c_int]
    def set_part(s, part=-1, share=50):
        """-1: convolutions in one piece; 2: in two slices, the first with `share` per cent of the rows."""
        s.L.nk_set_part(part, share)
    def open(s, model): return Net(s, open(f"{ROOT}/models/{model}.tflite", "rb").read())
class Net:
    def __init__(s, lib, data):
        s.L = lib.L; s.h = s.L.nk_open(data, len(data)); assert s.h; s.n = s.L.nk_ops(s.h); s.size = len(data)
        s.cut = [s.L.nk_cut_bytes(s.h, c) for c in range(s.n + 1)]; s.ncut = [s.L.nk_cut_tensors(s.h, c) for c in range(s.n + 1)]
        s.opb = [s.L.nk_op_bytes(s.h, k) for k in range(s.n)]; s.off = np.concatenate([[0], np.cumsum(s.opb)])
        s.cross = [[s.L.nk_cut_tensor(s.h, c, i) for i in range(s.ncut[c])] for c in range(s.n + 1)]
        s.weights = np.ctypeslib.as_array(s.L.nk_model(s.h), shape=(s.size,))
    def run(s, x, first=0, last=None, dump=False, digest=1, fault=(-1, 0, 0)):
        """Runs operators first..last-1 on the tensors of cut `first`.  Returns the tensors of cut `last`, one digest per
        operator and, with dump, all operator outputs.  digest: 0 none, 1 FNV-1a on bytes, 2 CRC-32, 3 the word digest of the paper."""
        last = s.n if last is None else last
        x = np.ascontiguousarray(np.asarray(x).reshape(-1).view(np.uint8)); assert x.size == s.cut[first], (x.size, s.cut[first])
        out = np.empty(max(1, s.cut[last]), np.uint8); dig = np.zeros(s.n, np.uint32)
        d = np.empty(int(s.off[last] - s.off[first]), np.uint8) if dump else None
        r = s.L.nk_exec(s.h, first, last, x.ctypes.data, out.ctypes.data, dig.ctypes.data, d.ctypes.data if dump else None, *fault, digest)
        assert r == 0
        return out, dig, d
    def close(s): s.L.nk_close(s.h); s.h = None
VARIANTS = ["ref_d", "espnn_ansi", "espnn_opt", "cmsis_d", "ref_s", "cmsis_s", "espnn_skip"]
