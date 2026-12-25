// Replacement for kernels/internal/common.cc in the rule-study builds: the same
// reference kernels with another requantization rule.
//   NK_RULE 1: round, then shift with ties towards +infinity ("double, half up")
//   NK_RULE 2: truncate, then shift with ties away from zero ("truncate, half away")
#include "tensorflow/lite/micro/kernels/internal/common.h"
namespace tflite {
namespace micro {
int32_t MultiplyByQuantizedMultiplier(int32_t x, int32_t m, int shift) {
  const int l = shift > 0 ? shift : 0, n = shift > 0 ? 0 : -shift;
  const int64_t p = static_cast<int64_t>(x * (1 << l)) * m;
#if NK_RULE == 1
  int64_t v = (p + (1ll << 30)) >> 31;
  if (n) v = (v + (1ll << (n - 1))) >> n;
#else
  int64_t v = p >> 31;
  if (n) v = (v + (1ll << (n - 1)) - (v < 0)) >> n;
#endif
  return static_cast<int32_t>(v);
}
int32_t MultiplyByQuantizedMultiplier(int64_t x, int32_t m, int shift) {
  const int32_t r = (m < 0x7FFF0000) ? ((m + (1 << 15)) >> 16) : 0x7FFF;
  const int s = 15 - shift;
  return static_cast<int32_t>((x * static_cast<int64_t>(r) + (1ll << (s - 1))) >> s);
}
}  // namespace micro
}  // namespace tflite
