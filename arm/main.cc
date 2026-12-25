// Runs the four models on an emulated Arm core and prints one digest per operator.
#include <cstdio>
#include <cstdlib>
#include "nk_core.h"
#ifndef NIN
#define NIN 6
#endif
static uint8_t* Load(const char* f, size_t* n) { FILE* h = fopen(f, "rb"); if (!h) return nullptr; fseek(h, 0, SEEK_END); *n = ftell(h); fseek(h, 0, SEEK_SET); uint8_t* p = (uint8_t*)aligned_alloc(16, (*n + 31) & ~15u); size_t g = fread(p, 1, *n, h); fclose(h); return g == *n ? p : nullptr; }
int main() {
  const char* names[] = {"ic", "kws", "vww", "ad"}; const size_t A = 400 * 1024; uint8_t* arena = (uint8_t*)aligned_alloc(16, A);
  for (int m = 0; m < 4; ++m) {
    char f[64]; size_t n, k; snprintf(f, sizeof f, "models/%s.tflite", names[m]); uint8_t* mod = Load(f, &n); snprintf(f, sizeof f, "arm/in_%s.bin", names[m]); uint8_t* in = Load(f, &k);
    static nk::Engine e; if (!mod || !in || !e.Open(mod, arena, A)) { printf("E %d open\n", m); continue; }
    const size_t len = e.CutBytes(0);
    for (size_t i = 0; i < k / len && i < NIN; ++i) { static nk::Exec x; x = nk::Exec(); x.first = 0; x.last = e.ops(); e.ImportCut(0, in + i * len); if (e.Run(&x) != kTfLiteOk) { printf("E %d run\n", m); break; } printf("A %d %u", m, (unsigned)i); for (int q = 0; q < e.ops(); ++q) printf(" %08lx", (unsigned long)x.dig[q]); printf("\n"); }
    e.Close(); free(mod); free(in);
  }
  printf("DONE\n"); return 0;
}
