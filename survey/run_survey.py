"""Rounding step of int8 kernels in open runtimes (Table 2 of the paper).

For every runtime whose routine compiles on a PC, the routine is cut out of the runtime's own source file (at the commit in
runtimes.csv), compiled and compared with the formula of its class on two million accumulators, half of them next to rounding ties.
usage: python3 run_survey.py FOLDER_WITH_CLONES   (folder names as in runtimes.csv)"""
import csv, os, re, subprocess, sys, tempfile
C = os.path.abspath(sys.argv[1]); H = os.path.dirname(os.path.abspath(__file__))
def cut(path, start, extra=""):
    """Text of the function whose definition contains `start`."""
    s = open(os.path.join(C, path), errors="replace").read(); a = s.index(start); a = s.rfind("\n", 0, a) + 1; i = s.index("{", s.index(start, a)); d = 0
    for j in range(i, len(s)):
        d += (s[j] == "{") - (s[j] == "}")
        if d == 0: return s[a:j + 1] + extra
def line(path, text):
    s = open(os.path.join(C, path), errors="replace").read(); k = s.index(text); return s.count("\n", 0, k) + 1
SRC = {}
# integer multiplier M in [2^30, 2^31), right shift n: result f(a, M, n)
SRC["gemmlowp"] = ('#include "gemmlowp/fixedpoint/fixedpoint.h"\n', "", "return gemmlowp::RoundingDivideByPOT(gemmlowp::SaturatingRoundingDoublingHighMul(a, M), n);", "D")
cm = "cmsis-nn/Include/arm_nnsupportfunctions.h"; cpre = "typedef int32_t q31_t;\n#define __STATIC_FORCEINLINE static inline\n#define LEFT_SHIFT(s) ((s) > 0 ? (s) : 0)\n#define RIGHT_SHIFT(s) ((s) > 0 ? 0 : -(s))\n#define NN_Q31_MAX 0x7FFFFFFF\nstruct arm_nn_double { uint32_t low; int32_t high; };\nunion arm_nn_long_long { int64_t long_long; struct arm_nn_double word; };\n"
cf = lambda: cut(cm, "arm_nn_doubling_high_mult_no_sat(int32_t m1") + cut(cm, "int32_t arm_nn_divide_by_power_of_two(") + cut(cm, "int32_t arm_nn_requantize(")
SRC["CMSIS-NN, default"] = (cpre, cf, "return arm_nn_requantize(a, M, -n);", "D"); SRC["CMSIS-NN, single rounding option"] = (cpre + "#define CMSIS_NN_USE_SINGLE_ROUNDING\n", cf, "return arm_nn_requantize(a, M, -n);", "S")
en = "esp-nn-1.6.0/src/common/common_functions.h"; epre = "#define __NN_FORCE_INLINE__ static inline\n#define max(a, b) ((a) > (b) ? (a) : (b))\n"
SRC["ESP-NN, default"] = (epre, lambda: cut(en, "int32_t esp_nn_pick_sat_high32_of64(") + cut(en, "int32_t esp_nn_sat_round_doubling_high_mul(") + cut(en, "int32_t esp_nn_div_by_power_of_two(") + cut(en, "int32_t esp_nn_multiply_by_quantized_mult("), "return esp_nn_multiply_by_quantized_mult(a, M, -n);", "D")
SRC["ESP-NN, fast option in C"] = (epre, lambda: cut(en, "int32_t esp_nn_div_by_power_of_two_fast(") + cut(en, "int32_t esp_nn_multiply_by_quantized_mult_fast("), "return esp_nn_multiply_by_quantized_mult_fast(a, M, -n);", "D")
mu = "muriscv-nn/Include/muriscv_nn_support_functions.h"; mpre = cpre.replace("arm_nn", "muriscv_nn")
mf = lambda: cut(mu, "int32_t muriscv_nn_doubling_high_mult_no_sat(") + cut(mu, "int32_t muriscv_nn_divide_by_power_of_two(") + cut(mu, "int32_t muriscv_nn_requantize(const int32_t val")
SRC["muRISCV-NN, default"] = (mpre, mf, "return muriscv_nn_requantize(a, M, -n);", "D"); SRC["muRISCV-NN, single rounding option"] = (mpre + "#define MURISCV_NN_USE_SINGLE_ROUNDING\n", mf, "return muriscv_nn_requantize(a, M, -n);", "S")
tf = "tflm/tensorflow/lite/micro/kernels/internal/common.cc"
tfn = lambda: cut(tf, "int32_t MultiplyByQuantizedMultiplier(int32_t x")
SRC["TensorFlow Lite Micro, default"] = ("#define TFLITE_DCHECK(x) (void)(x)\n#include <limits>\n", tfn, "return MultiplyByQuantizedMultiplier(a, M, -n);", "S")
ts = "tosa/pseudocode/library/scale_helpers.tosac"
ts_f = lambda: "#define REQUIRE(x) (void)(x)\ntypedef bool bool_t;\n" + cut(ts, "int32_t apply_scale_32(").replace("1 << (shift - 1)", "1ll << (shift - 1)").replace("-1 << (shift", "-1ll << (shift")
SRC["TOSA, SINGLE_ROUND"] = ("", ts_f, "return apply_scale_32(a, M, 31 + n, false);", "S"); SRC["TOSA, DOUBLE_ROUND"] = ("", ts_f, "return apply_scale_32(a, M, 31 + n, true);", "D")
# power-of-two scales: result f(a, n)
SRC["NNoM, default"] = ("", lambda: re.search(r"#define NNOM_ROUND\(out_shift\) \(\(0x1.*", open(os.path.join(C, "nnom/inc/nnom.h")).read()).group(0) + "\n", "return (a + NNOM_ROUND(n)) >> n;", "half up")
SRC["NNoM, NNOM_TRUNCATE"] = ("#define NNOM_ROUND(out_shift) 0\n", "", "return (a + NNOM_ROUND(n)) >> n;", "floor")
ed = lambda v: (lambda: f"#include <type_traits>\n#define CONFIG_ROUND_HALF_EVEN_ENABLED {v}\ntemplate <typename T, bool NoOverflow = false>\n" + cut("esp-dl/esp-dl/dl/tool/include/dl_tool.hpp", "struct RightShiftRounder {") + ";\n")
SRC["ESP-DL on ESP32 and ESP32-S3"] = ("", ed(0), "return RightShiftRounder<int32_t>(n)(a);", "half up"); SRC["ESP-DL on ESP32-P4"] = ("", ed(1), "return RightShiftRounder<int32_t>(n)(a);", "half even")
SRC["PULP-NN"] = ("#define __builtin_pulp_clipu_r(x, m) ((x) < 0 ? 0 : (x) > (m) ? (m) : (x))\n", lambda: cut("pulp-nn/64bit/src/pulp_nn_utils.c", "pulp_nn_quant_u8(").replace("always_inline", "noinline"), "return pulp_nn_quant_u8(a, 1, n);", "floor, 0 to 255")
# single-precision scale s = M 2^-(31+n)
xq = "xnnpack/src/xnnpack/requantization.h"; xm = '#include <cassert>\n#include <cmath>\nstatic inline float math_max_f32(float a, float b) { return a > b ? a : b; }\nstatic inline float math_min_f32(float a, float b) { return a < b ? a : b; }\nstatic inline uint32_t float_as_uint32(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }\nstatic inline int64_t math_asr_s64(int64_t x, uint32_t n) { return x >> n; }\nstatic inline int32_t math_max_s32(int32_t a, int32_t b) { return a > b ? a : b; }\nstatic inline int32_t math_min_s32(int32_t a, int32_t b) { return a < b ? a : b; }\n'
SRC["XNNPACK, fp32 kernels"] = (xm, lambda: cut(xq, "int8_t xnn_qs8_requantize_fp32("), "return xnn_qs8_requantize_fp32(a, sc, 0, -128, 127);", "float even, -128 to 127")
SRC["XNNPACK, rndnu kernels"] = (xm, lambda: cut(xq, "int8_t xnn_qs8_requantize_rndnu("), "return xnn_qs8_requantize_rndnu(a, sc, 0, -128, 127);", "float scale, half up, -128 to 127")
SRC["TinyEngine, fpreq kernels"] = ("typedef int32_t q31_t;\n", lambda: "static int32_t te(int32_t sum, float scale_0) { " + re.search(r"ch_0_out_0 = \(q31_t\) \(\(float\) ch_0_out_0 \* scale_0\);", open(os.path.join(C, "tinyengine/TinyEngine/src/kernels/fp_requantize_op/mat_mul_kernels_fpreq.c")).read()).group(0).replace("ch_0_out_0", "sum") + " return sum; }\n", "return te(a, sc);", "float, toward zero")
SRC["TinyMaix"] = ("typedef int8_t mtype_t;\n", lambda: "static int32_t tm(float sumf, float out_s_inv, int out_zp) { mtype_t o[1]; int i = 0; " + re.search(r"outp\[i\] = \(mtype_t\)\(sumf\*out_s_inv \+ out_zp\);", open(os.path.join(C, "tinymaix/src/arch_cpu.h")).read()).group(0).replace("outp", "o") + " return o[0]; }\n", "float f = a * sc; if (f > 127) f = 127; if (f < -128) f = -128; return tm(f, 1.0f, 0);", "float, toward zero, -128 to 127")
REF = r'''
static int32_t ref(int kind, int32_t a, int32_t M, int n, float sc) {
  const int64_t p = (int64_t)a * M; auto clip = [](int64_t v, int64_t l, int64_t h) { return (int32_t)(v < l ? l : v > h ? h : v); };
  switch (kind) {
    case 0: { int64_t v = (p + (1ll << 30)) >> 31; return (int32_t)((v + (1ll << (n - 1)) - (v < 0)) >> n); }          // D
    case 1: return (int32_t)((p + (1ll << (30 + n))) >> (31 + n));                                                       // S
    case 2: { int64_t v = (p + (1ll << 30)) >> 31; return (int32_t)((v + (1ll << (n - 1))) >> n); }                      // U
    case 3: return (int32_t)(((int64_t)a + (1ll << (n - 1))) >> n);                                                      // half up
    case 4: { int64_t q = a >> n, r = a - (q << n), h = 1ll << (n - 1); return (int32_t)(q + (r > h || (r == h && (q & 1)))); }   // half even
    case 5: return a >> n;                                                                                               // floor
    case 6: return clip(a >> n, 0, 255);                                                                                 // floor, 0 to 255
    case 7: { const float f = (float)a * sc; return clip((int64_t)std::nearbyintf(f < -1e6f ? -1e6f : f > 1e6f ? 1e6f : f), -128, 127); }                   // float even
    case 8: { uint32_t u; memcpy(&u, &sc, 4); const int64_t m = (u & 0x7FFFFF) | 0x800000; const int s = 150 - (int)(u >> 23); return clip((a * m + (1ll << (s - 1))) >> s, -128, 127); }
    case 9: return (int32_t)std::trunc((float)a * sc);                                                                   // float, toward zero
    case 10: { const float f = (float)a * sc; return clip((int64_t)std::trunc(f < -1e6f ? -1e6f : f > 1e6f ? 1e6f : f), -128, 127); }
  } return 0; }
'''
KIND = {"D": 0, "S": 1, "U": 2, "half up": 3, "half even": 4, "floor": 5, "floor, 0 to 255": 6, "float even, -128 to 127": 7, "float scale, half up, -128 to 127": 8, "float, toward zero": 9, "float, toward zero, -128 to 127": 10}
MAIN = r'''
int main() {
  uint64_t x = 88172645463325252ull; auto r = [&] { x ^= x << 13; x ^= x >> 7; x ^= x << 17; return x; }; long bad = 0, tie = 0, n0 = 0; const long N = 2000000; long other[11] = {0};
  for (long i = 0; i < N; ++i) {
    const int32_t M = (int32_t)((1u << 30) + r() % (1u << 30)); const int n = 1 + r() % 12; const float sc = (float)std::ldexp((double)M, -31 - n); int32_t a;
    if (i & 1) { const int64_t j = (int64_t)(r() % 240) - 120; const double t = std::ldexp((double)(2 * j + 1), n - 1); a = (int32_t)std::lround(KINDP ? t : t * 2147483648.0 / M) + (int32_t)(r() % 5) - 2; ++tie; }
    else a = (int32_t)(r() % (1u << (n + 9))) - (1 << (n + 8));
    const int32_t y = f(a, M, n, sc); bad += y != ref(KINDN, a, M, n, sc); for (int k = 0; k < 11; ++k) other[k] += y != ref(k, a, M, n, sc); ++n0;
  }
  printf("%ld %ld %ld", n0, tie, bad); for (int k = 0; k < 11; ++k) printf(" %ld", other[k]); printf("\n"); }
'''
if __name__ == "__main__":
    rows = []; ok = True
    for name, (pre, body, call, cls) in SRC.items():
        b = body() if callable(body) else body; k = KIND[cls]; p = int(k in (3, 4, 5, 6))
        code = "#include <cstdint>\n#include <cstdio>\n#include <cstring>\n#include <cmath>\n#include <algorithm>\n" + pre + b + "\n#undef max\nstatic int32_t f(int32_t a, int32_t M, int n, float sc) { (void)M; (void)n; (void)sc; " + call + " }\n" + REF + f"#define KINDN {k}\n#define KINDP {p}\n" + MAIN
        with tempfile.TemporaryDirectory() as d:
            open(d + "/t.cc", "w").write(code); q = subprocess.run(["g++", "-std=gnu++17", "-O2", "-ffp-contract=off", "-w", f"-I{C}", "-I" + C + "/gemmlowp", d + "/t.cc", "-o", d + "/t"], capture_output=True, text=True)
            if q.returncode: print(f"{name:38s} does not compile: {q.stderr[:300]}"); ok = False; continue
            v = list(map(int, subprocess.run([d + "/t"], capture_output=True, text=True).stdout.split()))
        rows.append((name, cls, v[0], v[1], v[2])); ok &= v[2] == 0; print(f"{name:38s} class {cls:34s} {v[0]} accumulators, {v[1]} next to ties, {v[2]} differences")
    with open(os.path.join(H, "survey_results.csv"), "w", newline="") as h: w = csv.writer(h); w.writerow(["routine", "class", "accumulators", "next_to_ties", "differences"]); w.writerows(rows)
    print("all routines follow their class" if ok else "PROBLEM")
