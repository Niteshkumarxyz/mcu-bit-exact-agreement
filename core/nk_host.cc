// C interface used by the Python experiments (one shared library per kernel variant).
#include <cstdlib>
#include <cstring>
#include "nk_core.h"
#ifndef NK_ARENA
#define NK_ARENA (1 << 20)
#endif
extern "C" {
struct H { nk::Engine e; uint8_t* arena; uint8_t* model; };
#define API __attribute__((visibility("default")))
API void* nk_open(const uint8_t* model, size_t len) {
  H* h = new H; h->arena = (uint8_t*)aligned_alloc(16, NK_ARENA);
  h->model = (uint8_t*)aligned_alloc(16, (len + 31) & ~size_t(15)); memcpy(h->model, model, len);
  if (!h->e.Open(h->model, h->arena, NK_ARENA)) { free(h->arena); free(h->model); delete h; return nullptr; }
  return h;
}
API void nk_close(void* p) { H* h = (H*)p; h->e.Close(); free(h->arena); free(h->model); delete h; }
API int nk_ops(void* p) { return ((H*)p)->e.ops(); }
API int nk_cut_bytes(void* p, int c) { return ((H*)p)->e.CutBytes(c); }
API int nk_cut_tensors(void* p, int c) { return ((H*)p)->e.CutTensors(c); }
API int nk_cut_tensor(void* p, int c, int i) { return ((H*)p)->e.CutTensor(c, i); }
API int nk_op_bytes(void* p, int k) { return ((H*)p)->e.OpBytes(k); }
API int nk_arena(void* p) { return (int)((H*)p)->e.arena_used(); }
API uint8_t* nk_model(void* p) { return ((H*)p)->model; }
static int g_part = -1, g_share = 50;
API void nk_set_part(int part, int share) { g_part = part; g_share = share; }
API int nk_exec(void* p, int first, int last, const uint8_t* in, uint8_t* out, uint32_t* dig,
                uint8_t* dump, int fop, uint32_t fbyte, uint8_t fmask, int digest) {
  H* h = (H*)p; nk::Exec e; e.first = first; e.last = last; e.dump = dump;
  e.part = g_part; e.share = g_share;
  e.fault_op = fop; e.fault_byte = fbyte; e.fault_mask = fmask; e.digest = (nk::DigestKind)digest;
  h->e.ImportCut(first, in);
  if (h->e.Run(&e) != kTfLiteOk) return -1;
  if (out) h->e.ExportCut(last, out);
  if (dig) memcpy(dig, e.dig, sizeof(uint32_t) * h->e.ops());
  return 0;
}
}
