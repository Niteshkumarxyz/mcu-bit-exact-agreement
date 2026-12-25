"""Writes survey/runtimes.csv: for every runtime the commit, its date, and the source line that holds the rounding step.
    python3 make_table.py FOLDER_WITH_CLONES      The folder names are those of README.md.  `checked`: compiled = the routine was cut out,
compiled and compared with its class on 2,000,000 accumulators (survey_results.csv); kernels = every operator of the networks was run; read = read only."""
import csv, os, re, subprocess, sys
R = [  # runtime, folder, file, pattern, rule, checked
 ("TensorFlow Lite Micro, since 16 Dec 2026", "tflm", "tensorflow/lite/micro/kernels/internal/common.cc", r"TFLITE_SINGLE_ROUNDING", "S (D with TFLITE_SINGLE_ROUNDING=0)", "kernels"),
 ("CMSIS-NN 8.1.0", "cmsis-nn", "Include/arm_nnsupportfunctions.h", r"FORCEINLINE int32_t arm_nn_requantize\(const", "D (S with CMSIS_NN_USE_SINGLE_ROUNDING)", "kernels"),
 ("ESP-NN 1.6.0", "esp-nn-1.6.0", "src/common/common_functions.h", r"int32_t esp_nn_multiply_by_quantized_mult\(", "D", "kernels"),
 ("gemmlowp", "gemmlowp", "fixedpoint/fixedpoint.h", r"IntegerType RoundingDivideByPOT", "D", "compiled"),
 ("muRISCV-NN", "muriscv-nn", "Include/muriscv_nn_support_functions.h", r"if defined\(MURISCV_NN_USE_SINGLE_ROUNDING\)", "D (S with an option, scalar code only)", "compiled"),
 ("TOSA 1.1 pseudocode", "tosa", "tosa.xml", r'name="SINGLE_ROUND"', "S or D, chosen per operator", "compiled"),
 ("ExecuTorch, Cortex-M", "executorch", "backends/cortex_m/utils.py", r"def requantize_cmsis", "D", "read"),
 ("Cadence HiFi 4 library", "hifi4", "xa_nnlib/algo/common/include/xa_nnlib_quant_macros.h", r"TFLITE_SINGLE_ROUNDING", "S or D, by a macro", "read"),
 ("LiteRT", "litert", "tflite/kernels/internal/BUILD", r"TFLITE_SINGLE_ROUNDING=0", "D, S or U, by operator and kernel set", "kernels"),
 ("XNNPACK, fp32 kernels", "xnnpack", "src/xnnpack/requantization.h", r"xnn_qs8_requantize_fp32\(", "single-precision scale, ties to even", "kernels"),
 ("XNNPACK, rndnu kernels", "xnnpack", "src/xnnpack/requantization.h", r"xnn_qs8_requantize_rndnu\(", "one rounding, ties up", "compiled"),
 ("ONNX Runtime", "ort", "onnxruntime/core/mlas/lib/quantize.cpp", r"IntegerVector0 = _mm_cvtps_epi32", "single-precision scale, ties to even", "read"),
 ("TVM 0.18", "tvm018", "src/relay/qnn/op/requantize.cc", r"UPWARD is the standard", "one rounding, ties up or away from zero, by an option", "read"),
 ("QNNPACK in PyTorch", "pytorch", "aten/src/ATen/native/quantized/cpu/qnnpack/src/requantization/fp32-scalar.c", r"lrintf", "single-precision scale, ties to even", "read"),
 ("ESP-DL 3.3, ESP32 and ESP32-S3", "esp-dl", "operator_support_state.md", r"ESP32-S3.*half up", "power-of-two scale, ties up", "compiled"),
 ("ESP-DL 3.3, ESP32-P4", "esp-dl", "operator_support_state.md", r"ESP32-P4.*half to even", "power-of-two scale, ties to even", "compiled"),
 ("NNoM", "nnom", "inc/nnom.h", r"define NNOM_ROUND\(out_shift\) \(", "power-of-two scale, ties up (or truncation)", "compiled"),
 ("PULP-NN", "pulp-nn", "32bit/include/pulp_nn_utils.h", r"pulp_nn_quant_u8", "truncation", "compiled"),
 ("CMix-NN", "cmix-nn", "src/ConvolutionFunctions/arm_depthwise_separable_conv_HWC_u8_u2_u4.c", r"__HI_SMULL", "truncation", "read"),
 ("TinyEngine", "tinyengine", "experimental/vww/lib/TinyEngine/src/convolve_s8_kernel3_inputch3_stride2_pad1_fpreq.c", r"\(float\)sum \* scales", "single-precision scale, toward zero", "compiled"),
 ("TinyMaix", "tinymaix", "src/tm_layers.c", r"float sumscale", "single-precision scale, toward zero", "compiled"),
 ("MicroFlow", "microflow", "src/ops/fully_connected.rs", r"roundf\(", "single precision, ties away from zero", "read"),
 ("embARC MLI", "mli", "README.md", r"ROUND_MODE=\[UP", "ties up or to even, by an option", "read"),
]
base = sys.argv[1]; rows = []
for name, d, f, pat, rule, chk in R:
    p = os.path.join(base, d, f); line = next((i for i, l in enumerate(open(p, errors="replace"), 1) if re.search(pat, l)), None); assert line, (name, p)
    g = lambda *a: subprocess.run(["git", "-C", os.path.realpath(os.path.join(base, d)), *a], capture_output=True, text=True).stdout.strip()
    rows.append((name, g("remote", "get-url", "origin"), g("rev-parse", "HEAD")[:8], g("log", "-1", "--format=%cs"), f, line, rule, chk))
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "runtimes.csv"), "w", newline="") as h: w = csv.writer(h); w.writerow("runtime repository commit date file line rounding checked".split()); w.writerows(rows)
for r in rows: print(r[0], r[2], r[3], r[4].split("/")[-1] + ":" + str(r[5]), "|", r[6], "|", r[7])
print(len(rows), "entries")
