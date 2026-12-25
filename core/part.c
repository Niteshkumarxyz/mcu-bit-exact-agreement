// Partitioning inside an operator: rows, output channels, input channels.
// Own int8 convolution (regular, depthwise, fully connected as 1x1) with four rounding rules.
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
enum { RULE_D, RULE_S, RULE_U, RULE_T };
static inline int32_t rq(int32_t x, int32_t m, int sh, int rule) {
  const int l = sh > 0 ? sh : 0, n = sh > 0 ? 0 : -sh; const int64_t p = (int64_t)(x * (1 << l)) * m;
  if (rule == RULE_S) return (int32_t)((p + (1ll << (30 + n))) >> (31 + n));
  int64_t v = rule == RULE_T ? p >> 31 : (p + (1ll << 30)) >> 31;
  if (n) v = rule == RULE_U ? (v + (1ll << (n - 1))) >> n : (v + (1ll << (n - 1)) - (v < 0)) >> n;
  return (int32_t)v;
}
typedef struct { int ih, iw, ic, kh, kw, oh, ow, oc, sh, sw, ph, pw, dw, zi, zo, lo, hi; } G;
static inline int8_t clampo(int32_t v, const G* g) { v += g->zo; if (v < g->lo) v = g->lo; if (v > g->hi) v = g->hi; return (int8_t)v; }
// accumulator of one output value over input channels c0..c1-1 (no bias)
static int32_t acc(const G* g, const int8_t* x, const int8_t* w, int oy, int ox, int oc, int c0, int c1) {
  int32_t a = 0;
  for (int fy = 0; fy < g->kh; ++fy) { const int y = oy * g->sh - g->ph + fy; if (y < 0 || y >= g->ih) continue;
    for (int fx = 0; fx < g->kw; ++fx) { const int xx = ox * g->sw - g->pw + fx; if (xx < 0 || xx >= g->iw) continue;
      const int8_t* q = x + (y * g->iw + xx) * g->ic;
      if (g->dw) { if (c0 <= oc && oc < c1) a += (q[oc] - g->zi) * w[(fy * g->kw + fx) * g->oc + oc]; }
      else { const int8_t* f = w + ((oc * g->kh + fy) * g->kw + fx) * g->ic; for (int c = c0; c < c1; ++c) a += (q[c] - g->zi) * f[c]; } } }
  return a;
}
// accumulators of all output values without the bias
__attribute__((visibility("default"))) void op_acc(const G* g, const int8_t* x, const int8_t* w, int32_t* a) {
  for (int i = 0; i < g->oh; ++i) for (int j = 0; j < g->ow; ++j) for (int c = 0; c < g->oc; ++c) a[(i * g->ow + j) * g->oc + c] = acc(g, x, w, i, j, c, 0, g->ic);
}
// one requantized value per accumulator, without zero point and clamp
__attribute__((visibility("default"))) void rq_all(const int32_t* x, int k, int32_t m, int sh, int rule, int32_t* y) { for (int i = 0; i < k; ++i) y[i] = rq(x[i], m, sh, rule); }
// whole operator
__attribute__((visibility("default"))) void op_run(const G* g, const int8_t* x, const int8_t* w, const int32_t* b, const int32_t* m, const int32_t* s, int rule, int8_t* y) {
  for (int i = 0; i < g->oh; ++i) for (int j = 0; j < g->ow; ++j) for (int c = 0; c < g->oc; ++c)
    y[(i * g->ow + j) * g->oc + c] = clampo(rq(acc(g, x, w, i, j, c, 0, g->ic) + b[c], m[c], s[c], rule), g);
}
// the same operator with a step at any offset from the tie, for positive and for negative ties, in units of 2^-31 of the scaled product
__attribute__((visibility("default"))) void op_offset(const G* g, const int32_t* a, const int32_t* b, const int32_t* m, const int32_t* s, int64_t pos, int64_t neg, int8_t* y) {
  const int n = g->oh * g->ow;
  for (int i = 0; i < n; ++i) for (int c = 0; c < g->oc; ++c) {
    const int e = i * g->oc + c, sh = s[c], l = sh > 0 ? sh : 0, r = sh > 0 ? 0 : -sh; const int64_t p = (int64_t)((a[e] + b[c]) * (1 << l)) * m[c], h = 1ll << (30 + r);
    const int64_t dp = r ? pos : 0, dn = r ? neg : 0;           // no right shift: one rounding, no offset
    int64_t q = (p + h - dp) >> (31 + r); if (q <= 0) { q = (p + h - dn) >> (31 + r); if (q > 0) q = 0; }
    y[e] = clampo((int32_t)q, g); }
}
// mode 0: P nodes own blocks of rows; 1: blocks of output channels; every node holds only its own part of the input or the weights.
// mode 2: P nodes own blocks of input channels and send 32-bit partial sums, added in the given order, one requantization at the root.
// mode 3: as mode 2, but every node requantizes its partial sum and the root adds the rounded values.
// rules[p] is the rounding rule of node p (modes 0, 1); mode 2 uses rules[0].
__attribute__((visibility("default"))) int op_part(const G* g, const int8_t* x, const int8_t* w, const int32_t* b, const int32_t* m, const int32_t* s, int mode, int P, const int* rules, const int* order, int8_t* y) {
  const int n = g->oh * g->ow * g->oc;
  if (mode == 0) {
    for (int p = 0; p < P; ++p) {
      const int r0 = g->oh * p / P, r1 = g->oh * (p + 1) / P; if (r0 == r1) continue;
      int y0 = r0 * g->sh - g->ph, y1 = (r1 - 1) * g->sh - g->ph + g->kh; if (y0 < 0) y0 = 0; if (y1 > g->ih) y1 = g->ih;
      int8_t* part = (int8_t*)malloc((size_t)(y1 - y0) * g->iw * g->ic); memcpy(part, x + (size_t)y0 * g->iw * g->ic, (size_t)(y1 - y0) * g->iw * g->ic);   // rows plus halo, as received
      G h = *g; h.ih = y1 - y0; h.oh = r1 - r0; h.ph = g->ph - (r0 * g->sh - y0);
      op_run(&h, part, w, b, m, s, rules[p], y + (size_t)r0 * g->ow * g->oc); free(part);
    }
  } else if (mode == 1) {
    for (int p = 0; p < P; ++p) for (int c = g->oc * p / P; c < g->oc * (p + 1) / P; ++c)
      for (int i = 0; i < g->oh; ++i) for (int j = 0; j < g->ow; ++j) y[(i * g->ow + j) * g->oc + c] = clampo(rq(acc(g, x, w, i, j, c, 0, g->ic) + b[c], m[c], s[c], rules[p]), g);
  } else {
    if (g->dw) return -1;
    uint32_t* t = (uint32_t*)calloc(n, 4);
    for (int q = 0; q < P; ++q) { const int p = order[q];
      for (int i = 0; i < g->oh; ++i) for (int j = 0; j < g->ow; ++j) for (int c = 0; c < g->oc; ++c) { const int e = (i * g->ow + j) * g->oc + c;
        int32_t a = acc(g, x, w, i, j, c, g->ic * p / P, g->ic * (p + 1) / P); if (p == 0) a += b[c];
        t[e] += mode == 2 ? (uint32_t)a : (uint32_t)rq(a, m[c], s[c], rules[0]); } }
    for (int e = 0; e < n; ++e) y[e] = clampo(mode == 2 ? rq((int32_t)t[e], m[e % g->oc], s[e % g->oc], rules[0]) : (int32_t)t[e], g);
    free(t);
  }
  return 0;
}
// share of random accumulators for which two rules disagree, for one multiplier and right shift n, split by sign
__attribute__((visibility("default"))) void rule_pairs(const int32_t* x, int k, int32_t m, int n, int64_t cnt[4][4][2], int64_t tot[2], int32_t* maxd) {
  for (int i = 0; i < k; ++i) { const int neg = x[i] < 0; int32_t r[4]; for (int a = 0; a < 4; ++a) r[a] = rq(x[i], m, -n, a); tot[neg]++;
    for (int a = 0; a < 4; ++a) for (int b = 0; b < 4; ++b) { const int32_t d = abs(r[a] - r[b]); cnt[a][b][neg] += d != 0; if (d > *maxd) *maxd = d; } }
}
