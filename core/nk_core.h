// Partial execution, operator digests and fault injection on top of an
// unmodified TensorFlow Lite Micro interpreter. Portable C++17: the same file
// is compiled for x86, Arm (QEMU), ESP32 and ESP32-S3.
#pragma once
#include <cstddef>
#include <cstdint>

#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/micro/schema/schema_generated.h"

namespace nk {

#ifndef NK_MAX_OPS
#define NK_MAX_OPS 32           // the host builds for larger networks use more
#endif
constexpr int kMaxOps = NK_MAX_OPS;
constexpr int kMaxCross = 4;

enum DigestKind : uint8_t { kDigestNone = 0, kDigestFnv = 1, kDigestCrc = 2, kDigestWord = 3 };

struct Exec {
  int first = 0, last = 0;       // operators first..last-1 are executed
  DigestKind digest = kDigestFnv;
  int fault_op = -1;             // operator whose output is corrupted
  uint32_t fault_byte = 0;       // byte in that output
  uint8_t fault_mask = 0;        // XOR mask
  uint8_t fault_kind = 0;        // 0: XOR one byte, 1: XOR fault_len bytes with pseudo-random values, 2: write zeros to fault_len bytes
  uint32_t fault_len = 1, fault_seed = 1;
  uint32_t changed = 0;          // bytes that the fault really changed
  const int32_t* const* bias = nullptr;  // per operator: other bias values than those of the model file, or null
  uint8_t* dump = nullptr;       // every executed operator's output, in order
  size_t dump_pos = 0;
  int ckpt_cut = -1;             // copy the cut before this operator ...
  uint8_t* ckpt = nullptr;       // ... to this buffer
  int part = -1;                 // convolutions: -1 all rows, 0 rows before the split, 1 rows after it, 2 both, one after the other
  int share = 50;                // per cent of the output rows in part 0
  bool (*join)(uint8_t* out, uint32_t row_bytes, int split, int rows) = nullptr;  // fetches the rows of the other part
  // results
  uint32_t dig[kMaxOps] = {0};
  uint32_t t_op[kMaxOps] = {0};  // clock ticks per operator (kernel only)
  uint32_t t_dig = 0;            // clock ticks spent on digests
  int op = 0;                    // running operator counter
};

using ClockFn = uint32_t (*)();
extern ClockFn g_clock;          // cycle counter or a no-op
using Crc32Fn = uint32_t (*)(uint32_t, const uint8_t*, uint32_t);
extern Crc32Fn g_crc32;          // platform CRC-32

uint32_t Fnv1a(const uint8_t* p, size_t n, uint32_t h = 2166136261u);
// Works on little-endian 32-bit words; the last 1-3 bytes are zero-extended.
// Every step is a bijection of the state, so a change inside one word is always seen.
uint32_t WordDigest(const uint8_t* p, size_t n, uint32_t h = 2166136261u);

// Gives access to the evaluation tensors through the public C context.
class Interp : public tflite::MicroInterpreter {
 public:
  using tflite::MicroInterpreter::MicroInterpreter;
  uint8_t* Data(int tensor) {
    TfLiteContext* c = const_cast<TfLiteContext*>(&context());
    return static_cast<uint8_t*>(c->GetEvalTensor(c, tensor)->data.data);
  }
};

class Engine {
 public:
  // Builds the interpreter. Returns false if the model does not fit.
  bool Open(const uint8_t* model, uint8_t* arena, size_t arena_size);
  void Close();
  int ops() const { return n_ops_; }
  // Cut c lies before operator c; c == ops() is the model output.
  int CutTensors(int c) const { return n_cross_[c]; }
  int CutTensor(int c, int i) const { return cross_[c][i]; }
  uint32_t CutBytes(int c) const { return cut_bytes_[c]; }
  uint32_t OpBytes(int k) const { return op_bytes_[k]; }
  int CutProducer(int c, int i) const { return producer_[c][i]; }  // operator that wrote the tensor, -1 for the model input
  uint32_t CutTensorBytes(int c, int i) const { return TensorBytes(cross_[c][i]); }
  void ImportCut(int c, const uint8_t* src);
  void ExportCut(int c, uint8_t* dst);
  void CopyOp(int k, uint8_t* dst);
  TfLiteStatus Run(Exec* e);
  size_t arena_used() const { return used_; }
  Exec* cur = nullptr;
  Interp* it() { return it_; }

 private:
  const tflite::Model* model_ = nullptr;
  Interp* it_ = nullptr;
  alignas(16) uint8_t it_mem_[sizeof(Interp)];
  int n_ops_ = 0;
  size_t used_ = 0;
  int8_t n_cross_[kMaxOps + 1];
  int16_t cross_[kMaxOps + 1][kMaxCross];
  int8_t producer_[kMaxOps + 1][kMaxCross];
  uint32_t cut_bytes_[kMaxOps + 1];
  uint32_t op_bytes_[kMaxOps];
  uint32_t TensorBytes(int t) const;
};

}  // namespace nk
