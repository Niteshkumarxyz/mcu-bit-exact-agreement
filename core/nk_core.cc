#include "nk_core.h"

#include <cstring>
#include <new>

#include "tensorflow/lite/micro/kernels/add.h"
#include "tensorflow/lite/micro/kernels/conv.h"
#include "tensorflow/lite/micro/kernels/depthwise_conv.h"
#include "tensorflow/lite/micro/kernels/fully_connected.h"
#include "tensorflow/lite/micro/kernels/micro_ops.h"
#include "tensorflow/lite/micro/kernels/pooling.h"
#include "tensorflow/lite/micro/kernels/softmax.h"

namespace nk {
namespace {
uint32_t NoClock() { return 0; }
uint32_t SoftCrc(uint32_t c, const uint8_t* p, uint32_t n) {
  c = ~c;
  while (n--) {
    c ^= *p++;
    for (int k = 0; k < 8; ++k) c = (c >> 1) ^ (0xEDB88320u & (0u - (c & 1u)));
  }
  return ~c;
}
Engine* g_eng = nullptr;

enum Kind { kConv, kDw, kFc, kPool, kSoftmax, kAdd, kReshape, kPad, kMean, kTranspose, kKinds };   // the last three only in builds with NK_MORE_OPS
using InvokeFn = TfLiteStatus (*)(TfLiteContext*, TfLiteNode*);
InvokeFn g_orig[kKinds];

// Computes output rows r0..r1-1 of a convolution with the unmodified kernel: the tensors are
// shown to it as a slice (input rows, output rows and top padding of that slice only).
struct Dims4 { int size; int data[4]; };                     // layout of a TfLiteIntArray with four entries
template <int K>
TfLiteStatus RunRows(TfLiteContext* ctx, TfLiteNode* node, int r0, int r1) {
  TfLiteEvalTensor* in = ctx->GetEvalTensor(ctx, node->inputs->data[0]);
  TfLiteEvalTensor* flt = ctx->GetEvalTensor(ctx, node->inputs->data[1]);
  TfLiteEvalTensor* out = ctx->GetEvalTensor(ctx, node->outputs->data[0]);
  auto* op = static_cast<tflite::OpDataConv*>(node->user_data);   // first member in every kernel library
  const int stride = K == kConv ? static_cast<const TfLiteConvParams*>(node->builtin_data)->stride_height
                                : static_cast<const TfLiteDepthwiseConvParams*>(node->builtin_data)->stride_height;
  const int pad = op->padding.height, h = in->dims->data[1];
  const int a = r0 * stride - pad, b = (r1 - 1) * stride - pad + flt->dims->data[1];
  const int i0 = a > 0 ? a : 0, i1 = b < h ? b : h;
  Dims4 di, dq;
  memcpy(&di, in->dims, sizeof di); memcpy(&dq, out->dims, sizeof dq);
  TfLiteIntArray *in_dims = in->dims, *out_dims = out->dims;
  void *in_data = in->data.data, *out_data = out->data.data;
  di.data[1] = i1 - i0; dq.data[1] = r1 - r0;
  in->dims = reinterpret_cast<TfLiteIntArray*>(&di); out->dims = reinterpret_cast<TfLiteIntArray*>(&dq);
  in->data.data = static_cast<uint8_t*>(in_data) + i0 * di.data[2] * di.data[3];
  out->data.data = static_cast<uint8_t*>(out_data) + r0 * dq.data[2] * dq.data[3];
  op->padding.height = i0 - a;
  const TfLiteStatus s = g_orig[K](ctx, node);
  op->padding.height = pad;
  in->dims = in_dims; out->dims = out_dims; in->data.data = in_data; out->data.data = out_data;
  return s;
}
template <int K>
TfLiteStatus RunKernel(TfLiteContext* ctx, TfLiteNode* node, Exec* e) {
  if (e->part < 0 || (K != kConv && K != kDw)) return g_orig[K](ctx, node);
  const TfLiteIntArray* d = ctx->GetEvalTensor(ctx, node->outputs->data[0])->dims;
  const int rows = d->data[1], split = (rows * e->share + 50) / 100;
  TfLiteStatus s = kTfLiteOk;
  if (e->part != 1 && split > 0) s = RunRows<K>(ctx, node, 0, split);
  if (s == kTfLiteOk && e->part != 0 && split < rows) s = RunRows<K>(ctx, node, split, rows);
  return s;
}

void Corrupt(uint8_t* p, uint32_t n, Exec* e) {
  const uint32_t a = e->fault_byte % n;
  if (e->fault_kind == 0) { p[a] ^= e->fault_mask; e->changed = e->fault_mask != 0; return; }
  uint32_t x = e->fault_seed | 1u; e->changed = 0;
  for (uint32_t i = 0; i < e->fault_len && a + i < n; ++i) {
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    const uint8_t v = e->fault_kind == 1 ? p[a + i] ^ (uint8_t)(x >> 11) : 0;
    e->changed += v != p[a + i]; p[a + i] = v;
  }
}

// Runs the original kernel if the operator lies in the assigned range, then
// applies the injected fault, records the digest and keeps the output.
template <int K>
TfLiteStatus Wrapped(TfLiteContext* ctx, TfLiteNode* node) {
  Exec* e = g_eng->cur;
  const int k = e->op++;
  if (k == e->ckpt_cut && e->ckpt) g_eng->ExportCut(k, e->ckpt);
  if (k < e->first || k >= e->last) return kTfLiteOk;
  TfLiteEvalTensor* bt = nullptr; void* own = nullptr;
  if (e->bias && e->bias[k] && (K == kConv || K == kDw || K == kFc)) {
    bt = ctx->GetEvalTensor(ctx, node->inputs->data[2]); own = bt->data.data; bt->data.data = const_cast<int32_t*>(e->bias[k]);
  }
  const uint32_t t0 = g_clock();
  TfLiteStatus s = RunKernel<K>(ctx, node, e);
  const uint32_t t1 = g_clock();
  if (bt) bt->data.data = own;
  e->t_op[k] = t1 - t0;
  if (s != kTfLiteOk) return s;
  uint8_t* p = g_eng->it()->Data(node->outputs->data[0]);
  if (e->join && (K == kConv || K == kDw)) {
    const TfLiteIntArray* d = ctx->GetEvalTensor(ctx, node->outputs->data[0])->dims;
    if (!e->join(p, d->data[2] * d->data[3], (d->data[1] * e->share + 50) / 100, d->data[1])) return kTfLiteError;
  }
  const uint32_t n = g_eng->OpBytes(k);
  if (k == e->fault_op) Corrupt(p, n, e);
  if (e->digest != kDigestNone) {
    const uint32_t t2 = g_clock();
    e->dig[k] = e->digest == kDigestFnv ? Fnv1a(p, n) : e->digest == kDigestWord ? WordDigest(p, n) : g_crc32(0, p, n);
    e->t_dig += g_clock() - t2;
  }
  if (e->dump) {
    memcpy(e->dump + e->dump_pos, p, n);
    e->dump_pos += n;
  }
  return kTfLiteOk;
}

template <int K>
TFLMRegistration Wrap(TFLMRegistration r) {
  g_orig[K] = r.invoke;
  r.invoke = Wrapped<K>;
  return r;
}

using Resolver = tflite::MicroMutableOpResolver<kKinds>;
Resolver& GetResolver() {
  static Resolver r;
  static bool ready = false;
  if (!ready) {
    r.AddConv2D(Wrap<kConv>(tflite::Register_CONV_2D()));
    r.AddDepthwiseConv2D(Wrap<kDw>(tflite::Register_DEPTHWISE_CONV_2D()));
    r.AddFullyConnected(Wrap<kFc>(tflite::Register_FULLY_CONNECTED()));
    r.AddAveragePool2D(Wrap<kPool>(tflite::Register_AVERAGE_POOL_2D()));
    r.AddSoftmax(Wrap<kSoftmax>(tflite::Register_SOFTMAX()));
    r.AddAdd(Wrap<kAdd>(tflite::Register_ADD()));
    r.AddReshape(Wrap<kReshape>(tflite::Register_RESHAPE()));
#ifdef NK_MORE_OPS
    r.AddPad(Wrap<kPad>(tflite::Register_PAD())); r.AddMean(Wrap<kMean>(tflite::Register_MEAN())); r.AddTranspose(Wrap<kTranspose>(tflite::Register_TRANSPOSE()));
#endif
    ready = true;
  }
  return r;
}
}  // namespace

ClockFn g_clock = NoClock;
Crc32Fn g_crc32 = SoftCrc;

uint32_t Fnv1a(const uint8_t* p, size_t n, uint32_t h) {
  while (n--) h = (h ^ *p++) * 16777619u;
  return h;
}

// h = rotl(h ^ w, 13) * K per 32-bit word.  For a fixed word the step is a bijection of h and for a
// fixed h a bijection of w, so a change confined to one word always changes the digest.  The rotation
// brings high bits down: without it (FNV-1a on words) changes confined to the top bytes cancel often.
uint32_t WordDigest(const uint8_t* p, size_t n, uint32_t h) {
  constexpr uint32_t kMul = 0x9E3779B1u;
  auto step = [](uint32_t a, uint32_t w) { a ^= w; return ((a << 13) | (a >> 19)) * kMul; };
  size_t w = n >> 2;
  if ((reinterpret_cast<uintptr_t>(p) & 3) == 0) {
    const uint32_t* q = reinterpret_cast<const uint32_t*>(p);
    for (; w; --w) h = step(h, *q++);
    p = reinterpret_cast<const uint8_t*>(q);
  } else {
    for (; w; --w, p += 4) h = step(h, p[0] | (uint32_t)p[1] << 8 | (uint32_t)p[2] << 16 | (uint32_t)p[3] << 24);
  }
  if (n & 3) {
    uint32_t v = 0;
    for (size_t i = 0; i < (n & 3); ++i) v |= (uint32_t)p[i] << (8 * i);
    h = step(h, v);
  }
  return h;
}

uint32_t Engine::TensorBytes(int t) const {
  const auto* shape = model_->subgraphs()->Get(0)->tensors()->Get(t)->shape();
  uint32_t n = 1;
  for (unsigned i = 0; i < shape->size(); ++i) n *= shape->Get(i);
  return n;
}

bool Engine::Open(const uint8_t* model, uint8_t* arena, size_t arena_size) {
  Close();
  model_ = tflite::GetModel(model);
  it_ = new (it_mem_) Interp(model_, GetResolver(), arena, arena_size);
  if (it_->AllocateTensors() != kTfLiteOk) { Close(); return false; }
  used_ = it_->arena_used_bytes();
  const auto* g = model_->subgraphs()->Get(0);
  n_ops_ = static_cast<int>(g->operators()->size());
  if (n_ops_ > kMaxOps) { Close(); return false; }
  for (int k = 0; k < n_ops_; ++k)
    op_bytes_[k] = TensorBytes(g->operators()->Get(k)->outputs()->Get(0));
  // A tensor crosses cut c if it exists before operator c and is read by an
  // operator at or after c (or is the model output).
  for (int c = 0; c <= n_ops_; ++c) {
    n_cross_[c] = 0;
    cut_bytes_[c] = 0;
    auto add = [&](int t) {
      for (int i = 0; i < n_cross_[c]; ++i)
        if (cross_[c][i] == t) return;
      if (n_cross_[c] < kMaxCross) {
        producer_[c][n_cross_[c]] = -1;
        for (int k = 0; k < n_ops_; ++k) if (g->operators()->Get(k)->outputs()->Get(0) == t) producer_[c][n_cross_[c]] = k;
        cross_[c][n_cross_[c]++] = static_cast<int16_t>(t);
        cut_bytes_[c] += TensorBytes(t);
      }
    };
    auto exists_before = [&](int t) {
      if (t == g->inputs()->Get(0)) return true;
      for (int k = 0; k < c; ++k)
        if (g->operators()->Get(k)->outputs()->Get(0) == t) return true;
      return false;
    };
    for (int k = c; k < n_ops_; ++k) {
      const auto* in = g->operators()->Get(k)->inputs();
      for (unsigned i = 0; i < in->size(); ++i)
        if (in->Get(i) >= 0 && exists_before(in->Get(i))) add(in->Get(i));
    }
    if (exists_before(g->outputs()->Get(0))) add(g->outputs()->Get(0));
  }
  return true;
}

void Engine::Close() {
  if (it_) { it_->~Interp(); it_ = nullptr; }
}

void Engine::ImportCut(int c, const uint8_t* src) {
  for (int i = 0; i < n_cross_[c]; ++i) {
    const uint32_t n = TensorBytes(cross_[c][i]);
    memcpy(it_->Data(cross_[c][i]), src, n);
    src += n;
  }
}

void Engine::ExportCut(int c, uint8_t* dst) {
  for (int i = 0; i < n_cross_[c]; ++i) {
    const uint32_t n = TensorBytes(cross_[c][i]);
    memcpy(dst, it_->Data(cross_[c][i]), n);
    dst += n;
  }
}

void Engine::CopyOp(int k, uint8_t* dst) {
  memcpy(dst, it_->Data(model_->subgraphs()->Get(0)->operators()->Get(k)->outputs()->Get(0)), op_bytes_[k]);
}

TfLiteStatus Engine::Run(Exec* e) {
  cur = e;
  g_eng = this;
  e->op = 0;
  e->dump_pos = 0;
  e->t_dig = 0;
  return it_->Invoke();
}

}  // namespace nk
