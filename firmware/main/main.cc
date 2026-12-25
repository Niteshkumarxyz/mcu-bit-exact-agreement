// Cluster node: runs whole, split and replicated int8 inference on command.
// One text command per line on UART0; every answer line ends with ~CRC32.  This is the second version of the program; the
// first one, used for the logs A* and B*, is in firmware/version1.
#include <algorithm>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "driver/gpio.h"
#include "driver/i2c_master.h"
#include "driver/uart.h"
#include "esp_app_desc.h"
#include "esp_chip_info.h"
#include "esp_cpu.h"
#include "esp_heap_caps.h"
#include "esp_nn_multicore.h"
#include "esp_partition.h"
#include "esp_rom_crc.h"
#include "esp_rom_sys.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "link.h"
#include "nk_core.h"
#include "sdkconfig.h"

#ifndef NK_VARIANT
#define NK_VARIANT "unnamed"
#endif

namespace {
constexpr int kBaud = 921600;
constexpr uint32_t kBufBytes = 37 * 1024;
constexpr int kWireBaud = 921600;                 // second UART between the boards: GPIO 16 to 16 and 17 to 17
#if CONFIG_IDF_TARGET_ESP32
constexpr int kWireTx = 16, kWireRx = 17, kConsoleTx = 1;
#else
constexpr int kWireTx = 17, kWireRx = 16, kConsoleTx = 43;
#endif
constexpr int kSda = 4, kScl = 5;                 // INA219 current sensor
constexpr uint32_t kProbeAt = 0x2B5000;           // probes, behind the models and inputs in the same partition
volatile bool g_remote = false;                   // answers also go to the other board
bool g_hosted = false, g_adopted = false;         // a computer sent a command; the other board took control over the wire
uint8_t* g_arena; size_t g_arena_size;
uint8_t* g_buf;                       // large tensor buffer (transmit or receive)
const uint8_t* g_data;                // memory-mapped benchmark partition
nk::Engine g_eng; int g_open = -1;
char g_line[1300];

// Benchmark partition: magic, models, then per model {offset, bytes, inputs offset, count, input bytes}.
struct Entry { uint32_t model_off, model_len, in_off, in_n, in_len; };
const Entry* Table() { return reinterpret_cast<const Entry*>(g_data + 16); }
uint32_t Models() { return reinterpret_cast<const uint32_t*>(g_data)[1]; }
const uint8_t* Input(int m, int i) { const Entry& e = Table()[m]; return g_data + e.in_off + (i % e.in_n) * e.in_len; }

uint32_t Cycles() { return esp_cpu_get_cycle_count(); }
int64_t Us() { return esp_timer_get_time(); }

void Out(const char* fmt, ...) {
  va_list a; va_start(a, fmt);
  int n = vsnprintf(g_line, sizeof g_line - 12, fmt, a);
  va_end(a);
  n = std::min<int>(n, sizeof g_line - 13);
  const uint32_t c = esp_rom_crc32_le(0, reinterpret_cast<uint8_t*>(g_line), n);
  n += snprintf(g_line + n, 12, "~%08lx\n", (unsigned long)c);
  uart_write_bytes(UART_NUM_0, g_line, n);
  if (g_remote) LinkSend(kText, g_line, n);
}
struct Hex {                          // hex text in groups of 8 digits
  char s[1100]; int n = 0;
  void U32(uint32_t v) { n += snprintf(s + n, sizeof s - n, "%s%08lx", n ? " " : "", (unsigned long)v); }
  void Bytes(const uint8_t* p, int k) { for (int i = 0; i < k && n < (int)sizeof s - 4; ++i) n += snprintf(s + n, sizeof s - n, "%s%02x", (i && i % 4 == 0) ? " " : "", p[i]); }
};

bool Open(int m) {
  if (m == g_open) return true;
  g_open = -1;
  if (m < 0 || m >= (int)Models()) return false;
  if (!g_eng.Open(g_data + Table()[m].model_off, g_arena, g_arena_size)) return false;
  g_open = m;
  return true;
}
int OutBytes() { return g_eng.CutBytes(g_eng.ops()); }

// ---- messages between boards -------------------------------------------------
enum Op : uint8_t { kOpen = 1, kSplit, kPipe, kRepl, kLinkTest, kRate, kStop, kPing, kSeg, kRows, kLoss, kUse, kBaudRate };
struct __attribute__((packed)) Ctrl {
  uint8_t op, m, k, dk; uint16_t i, n; int8_t fop; uint8_t fmask, ck, mode; uint32_t fbyte, digest; uint8_t nc, cuts[4];
  uint8_t kind; int8_t fop2; uint16_t len; uint32_t seed, fbyte2;      // wider faults, see Segmented
};
struct __attribute__((packed)) SplitRes { uint16_t i; uint8_t digest_ok, rsv; uint32_t t_import, t_suffix, t_wait; };

bool WaitKind(uint8_t kind, Msg* m, int ms) {
  const int64_t end = Us() + (int64_t)ms * 1000;
  while (Us() < end) {
    if (!LinkRecv(m, std::max<int>(1, (end - Us()) / 1000))) continue;
    if (m->kind == kind) return true;
    LinkRelease(*m);
  }
  return false;
}
bool SendCtrl(const Ctrl& c) { return LinkSend(kCtrl, &c, sizeof c); }
bool PeerOpen(int m) {
  Ctrl c{}; c.op = kOpen; c.m = m;
  if (!SendCtrl(c)) return false;
  Msg r; if (!WaitKind(kReady, &r, 4000)) return false;
  const bool ok = r.data[0] == 1; LinkRelease(r); return ok;
}

// One whole run; returns microseconds. Output bytes go to out.
uint32_t RunRange(int first, int last, nk::Exec* e, const uint8_t* in, uint8_t* out) {
  const int64_t t0 = Us();
  e->first = first; e->last = last;
  if (in) g_eng.ImportCut(first, in);
  if (last > first) g_eng.Run(e);
  if (out) g_eng.ExportCut(last, out);
  return Us() - t0;
}

// ---- replicated run, both sides ----------------------------------------------
struct ReplOut { int32_t t_run, t_verdict; int d; uint32_t mine[nk::kMaxOps]; bool ok; };
// mode: bit 0 = baseline that compares only the final outputs, bit 1 = the fault is persistent
// Runs operators from cut `from`, exchanges digests and finds the first divergent operator.
bool ReplStep(int m, int i, int from, const uint8_t* ck_in, nk::DigestKind dk, int mode, int fop, uint32_t fbyte, uint8_t fmask,
              int ck, uint8_t* ck_out, ReplOut* o) {
  static nk::Exec e; e = nk::Exec();
  const bool baseline = mode & 1;
  e.digest = baseline ? nk::kDigestNone : dk;
  e.fault_op = fop; e.fault_byte = fbyte; e.fault_mask = fmask;
  if (ck > 0 && ck_out) { e.ckpt_cut = ck; e.ckpt = ck_out; }
  const int n = g_eng.ops();
  const int64_t t0 = Us();
  g_eng.ImportCut(from, from == 0 ? Input(m, i) : ck_in);
  e.first = from; e.last = n;
  g_eng.Run(&e);
  o->t_run = Us() - t0;
  uint8_t out[640]; uint32_t len;
  const void* p;
  if (baseline) { len = OutBytes(); g_eng.ExportCut(n, out); p = out; }
  else { len = 4 * (n - from); p = e.dig + from; }
  memcpy(o->mine, e.dig, sizeof o->mine);
  if (!LinkSend(kDigest, p, len)) return false;
  Msg r; if (!WaitKind(kDigest, &r, 20000)) return false;
  o->d = -1;
  if (r.len != len) o->d = -2;
  else if (baseline) o->d = memcmp(r.data, p, len) ? n : -1;
  else for (int k = 0; k < n - from; ++k) if (memcmp(r.data + 4 * k, (const uint8_t*)p + 4 * k, 4)) { o->d = from + k; break; }
  LinkRelease(r);
  o->t_verdict = Us() - t0;
  return true;
}
// Both boards run the same schedule: full run, compare, and on a mismatch run again
// from the last checkpoint that precedes the first divergent operator.
bool Replicate(const Ctrl& c, bool faulty, ReplOut* a, ReplOut* b, int* from) {
  uint8_t* ckbuf = g_buf;
  if (!ReplStep(c.m, c.i, 0, nullptr, (nk::DigestKind)c.dk, c.mode, faulty ? c.fop : -1, c.fbyte, c.fmask, c.ck, ckbuf, a)) return false;
  *from = -1;
  if (a->d == -1) return true;
  *from = (!(c.mode & 1) && c.ck > 0 && a->d >= c.ck) ? c.ck : 0;
  return ReplStep(c.m, c.i, *from, ckbuf, (nk::DigestKind)c.dk, c.mode, faulty && (c.mode & 2) ? c.fop : -1, c.fbyte, c.fmask, 0, nullptr, b);
}

// Segmented replication: the boards compare digests at every commit cut and keep one
// checkpoint, so a mismatch repeats only the current segment.
// who (Ctrl.k): bit 0 = the initiator is hit, bit 1 = the responder is hit.  kind:
//   0 one flipped bit in an operator output          1 up to `len` neighbouring bytes with random values   2 up to `len` bytes set to zero
//   3 one flipped bit on each board, same segment    4 the board that was hit is hit again in the replay   5 its checkpoint is damaged as well
//   6 the stored digest is hit, not the tensor
struct SegOut { int64_t total, run, wait, ck, fix; int d, blame, reruns, repaired; uint32_t changed; bool ok; };
// True if the checkpoint still holds the tensors on which the boards agreed.
bool CheckpointGood(int cut, const uint32_t* agreed, const uint8_t* in) {
  const uint8_t* p = g_buf;
  for (int i = 0; i < g_eng.CutTensors(cut); ++i) {
    const uint32_t n = g_eng.CutTensorBytes(cut, i); const int k = g_eng.CutProducer(cut, i);
    if (nk::WordDigest(p, n) != (k < 0 ? nk::WordDigest(in, n) : agreed[k])) return false;
    p += n;
  }
  return true;
}
// Before a replay both boards test their checkpoint; a damaged copy is replaced by the partner's.
bool MendCheckpoint(int cut, const uint32_t* agreed, const uint8_t* in, SegOut* o) {
  const int64_t t0 = Us(); const uint32_t n = g_eng.CutBytes(cut);
  uint8_t good = CheckpointGood(cut, agreed, in), peer; Msg r;
  if (!LinkSend(kReady, &good, 1) || !WaitKind(kReady, &r, 3000)) return false;
  peer = r.data[0]; LinkRelease(r);
  if (good && !peer) { if (!LinkSend(kCut, g_buf, n)) return false; }
  else if (!good && peer) {
    if (!WaitKind(kCut, &r, 5000)) return false;
    const bool ok = r.len == n; if (ok && r.data != g_buf) memcpy(g_buf, r.data, n);
    LinkRelease(r);
    if (!ok || !CheckpointGood(cut, agreed, in)) return false;
    o->repaired = 1;
  } else if (!good) return false;                 // both copies are damaged: the caller starts again from the input
  o->fix += Us() - t0;
  return true;
}
bool Segmented(const Ctrl& c, int me, SegOut* o) {
  static nk::Exec e; static uint32_t mine[3][nk::kMaxOps], theirs[3][nk::kMaxOps], agreed[nk::kMaxOps];
  const int n = g_eng.ops(); int from = 0; const bool hit = (c.k >> me) & 1; const uint8_t* in = Input(c.m, c.i);
  *o = SegOut(); o->d = -1; o->ok = true;
  const int64_t t0 = Us();
  g_eng.ImportCut(0, in);
  for (int s = 0; s <= c.nc; ++s) {
    const int to = s < c.nc ? c.cuts[s] : n; int d = -1, a = 0;
    const uint32_t len = 4 * (to - from), extra = c.kind ? 4 : 0;   // with an injected fault: number of bytes it changed, for the log
    for (; a < 3; ++a) {
      const int64_t t1 = Us();
      if (a) {
        if (from && c.dk == nk::kDigestWord && !MendCheckpoint(from, agreed, in, o)) return false;
        g_eng.ImportCut(from, from ? g_buf : in);
      }
      e = nk::Exec(); e.digest = (nk::DigestKind)c.dk; e.first = from; e.last = to;
      auto fault = [&](int op, uint32_t byte) { if (hit && op >= from && op < to) { e.fault_op = op; e.fault_byte = byte; e.fault_mask = c.fmask; } };
      if (c.fop >= 0) {
        if (c.kind == 3) { if (a == 0) { if (me) fault(c.fop2, c.fbyte2); else fault(c.fop, c.fbyte); } }
        else if (c.kind != 6 && (a == 0 || (c.mode & 2))) { fault(c.fop, c.fbyte); if (c.kind == 1 || c.kind == 2) { e.fault_kind = c.kind; e.fault_len = c.len; e.fault_seed = c.seed; } }
        else if (c.kind == 4 && a == 1 && o->d >= from) fault(c.fop2, c.fbyte2);
      }
      g_eng.Run(&e); o->changed += e.changed;
      if (c.kind == 6 && a == 0 && hit && c.fop >= from && c.fop < to) { e.dig[c.fop] ^= 1u << (c.fbyte & 31); o->changed += 1; }
      const int64_t t2 = Us(); o->run += t2 - t1;
      static uint32_t msg[nk::kMaxOps + 1]; memcpy(msg, e.dig + from, len); msg[to - from] = e.changed + (c.kind == 6 ? o->changed : 0);
      if (!LinkSend(kDigest, msg, len + extra)) return false;
      Msg r; if (!WaitKind(kDigest, &r, 20000)) return false;
      if (r.len != len + extra) { LinkRelease(r); return false; }
      memcpy(mine[a], e.dig, sizeof agreed); memcpy(theirs[a] + from, r.data, len);
      if (extra) { uint32_t q; memcpy(&q, r.data + len, 4); o->changed += q; }
      LinkRelease(r);
      d = -1; for (int k = from; k < to; ++k) if (theirs[a][k] != e.dig[k]) { d = k; break; }
      o->wait += Us() - t2;
      if (d < 0) break;
      if (o->d < 0) o->d = d;
      ++o->reruns;
      if (c.kind == 5 && a == 0 && hit && from) g_buf[c.fbyte2 % g_eng.CutBytes(from)] ^= c.fmask;
    }
    if (d >= 0) { o->ok = false; break; }
    // A board whose digests of an earlier attempt differ from the agreed ones was hit.
    for (int x = 0; x < a; ++x) for (int k = from; k < to; ++k) {
      if (mine[x][k] != e.dig[k]) o->blame |= 1 << me;
      if (theirs[x][k] != e.dig[k]) o->blame |= 2 >> me;
    }
    memcpy(agreed + from, e.dig + from, len);
    if (s < c.nc) { const int64_t t3 = Us(); g_eng.ExportCut(to, g_buf); o->ck += Us() - t3; }
    from = to;
  }
  o->total = Us() - t0;
  return true;
}

// ---- the rows of every convolution shared between the two boards ----------------
// Each board computes its rows, sends them and receives the rest, so both hold the whole tensor
// before the next operator.  The initiator owns the first rows and sends first.
int g_side = 0; int64_t g_xch = 0; uint32_t g_xbytes = 0;
bool JoinRows(uint8_t* out, uint32_t row_bytes, int split, int rows) {
  const int64_t t0 = Us();
  const uint32_t n0 = split * row_bytes, n1 = (rows - split) * row_bytes;
  auto get = [](uint8_t* dst, uint32_t n) {
    Msg r; if (!WaitKind(kCut, &r, 5000)) return false;
    const bool ok = r.len == n; if (ok) memcpy(dst, r.data, n);
    LinkRelease(r); return ok;
  };
  bool ok = n0 && n1;
  if (g_side == 0) ok = ok && LinkSend(kCut, out, n0) && get(out + n0, n1);
  else ok = ok && get(out, n0) && LinkSend(kCut, out + n0, n1);
  g_xch += Us() - t0; g_xbytes += n0 + n1;
  return ok;
}
// c.k = per cent of the rows computed by the initiator
bool SharedRun(const Ctrl& c, int side, nk::Exec* e, int64_t* total, int* same) {
  g_side = side; g_xch = 0; g_xbytes = 0;
  *e = nk::Exec(); e->digest = (nk::DigestKind)c.dk; e->last = g_eng.ops(); e->part = side; e->share = c.k; e->join = JoinRows;
  const int64_t t0 = Us();
  g_eng.ImportCut(0, Input(c.m, c.i));
  const bool ok = g_eng.Run(e) == kTfLiteOk;
  *total = Us() - t0; *same = -1;
  if (!ok || !c.dk) return ok;
  Msg r; const uint32_t len = 4 * g_eng.ops();
  if (side) return LinkSend(kDigest, e->dig, len);
  if (!WaitKind(kDigest, &r, 5000)) return false;
  *same = 0; for (int k = 0; k < g_eng.ops() && r.len == len; ++k) *same += !memcmp(r.data + 4 * k, e->dig + k, 4);
  LinkRelease(r); return true;
}

// ---- responder ----------------------------------------------------------------
void ServeSplit(const Ctrl& c, bool pipeline) {
  static uint8_t res[sizeof(SplitRes) + 640];
  static nk::Exec e;
  const int count = pipeline ? c.n : 1;
  for (int j = 0; j < count; ++j) {
    Msg cut; const int64_t w0 = Us();
    if (!WaitKind(kCut, &cut, 3000)) { Out("#W split timeout"); return; }
    SplitRes r{}; r.t_wait = Us() - w0;
    uint32_t dig; memcpy(&dig, cut.data, 4);
    r.i = cut.data[4] | (cut.data[5] << 8);
    int64_t t0 = Us();
    r.digest_ok = nk::WordDigest(cut.data + 8, cut.len - 8) == dig;
    g_eng.ImportCut(c.k, cut.data + 8);
    LinkRelease(cut);
    r.t_import = Us() - t0;
    if (pipeline) LinkSend(kCredit, nullptr, 0);
    e = nk::Exec(); e.digest = nk::kDigestNone;
    r.t_suffix = RunRange(c.k, g_eng.ops(), &e, nullptr, res + sizeof r);
    memcpy(res, &r, sizeof r);
    LinkSend(kResult, res, sizeof r + OutBytes());
  }
}
void Dispatch(char* cmd);
void Serve() {
  Out("#R serving");
  for (;;) {
    Msg m; char ch;
    if (!g_adopted && uart_read_bytes(UART_NUM_0, &ch, 1, 0) == 1 && ch == 'X') break;    // host asks to leave the loop
    if (!LinkRecv(&m, 50)) continue;
    if (m.kind == kExec) {                                   // a command line from the other board; the answers go back over the link
      static char t[160]; const uint32_t n = std::min<uint32_t>(m.len, sizeof t - 1); memcpy(t, m.data, n); t[n] = 0; LinkRelease(m);
      g_remote = true; Dispatch(t); Out("#E remote"); g_remote = false; continue;
    }
    if (m.kind != kCtrl) { LinkRelease(m); continue; }
    Ctrl c; memcpy(&c, m.data, sizeof c); LinkRelease(m);
    if (c.op == kStop) break;
    if (c.op == kOpen) { uint8_t ok = Open(c.m); LinkSend(kReady, &ok, 1); }
    else if (c.op == kSplit) ServeSplit(c, false);
    else if (c.op == kPipe) ServeSplit(c, true);
    else if (c.op == kRate) { LinkSetRate(c.k); LinkSetFrame(c.fbyte); }
    else if (c.op == kPing) { uint8_t ok = 1; LinkSend(kReady, &ok, 1); }
    else if (c.op == kLoss) LinkSetLoss(c.n);
    else if (c.op == kUse) LinkUse(c.k);
    else if (c.op == kBaudRate) { uint8_t ok = 1; LinkSend(kReady, &ok, 1); LinkUart(c.fbyte, kWireTx, kWireRx); }
    else if (c.op == kLinkTest) {
      for (int j = 0; j < c.n; ++j) { Msg x; if (!WaitKind(kCut, &x, 5000)) break; LinkRelease(x); LinkSend(kCredit, nullptr, 0); }
    } else if (c.op == kRows) { static nk::Exec e; int64_t t; int s; if (!SharedRun(c, 1, &e, &t, &s)) Out("#W rows failed");
    } else if (c.op == kSeg) { SegOut o; if (!Segmented(c, 1, &o)) Out("#W seg timeout");
    } else if (c.op == kRepl) { static ReplOut a, b; int f; if (!Replicate(c, c.k == 1, &a, &b, &f)) Out("#W repl timeout"); }
  }
  Out("#R stopped");
}

// ---- commands of the initiator --------------------------------------------------
void CmdSplit(int m, int k, int i0, int n) {
  static uint8_t out[640]; static nk::Exec e;
  if (!Open(m) || !PeerOpen(m)) { Out("#ERR open"); return; }
  const uint32_t cb = g_eng.CutBytes(k); const int nops = g_eng.ops();
  for (int j = 0; j < n; ++j) {
    const int i = i0 + j;
    e = nk::Exec(); e.digest = nk::kDigestNone;
    if (k < nops) { Ctrl c{}; c.op = kSplit; c.m = m; c.k = k; c.i = i; if (!SendCtrl(c)) { Out("#ERR ctrl"); return; } vTaskDelay(2); }
    const uint32_t f0 = g_link.tx_fail;
    const int64_t t0 = Us();
    const uint32_t t_pre = RunRange(0, k, &e, Input(m, i), nullptr);
    if (k == nops) { g_eng.ExportCut(k, out); Hex h; h.Bytes(out, std::min(OutBytes(), 16)); Out("S %d %d %d %lu 0 0 0 0 0 0 %lu 1 %08lx %s", m, k, i, (unsigned long)t_pre, (unsigned long)(Us() - t0), (unsigned long)nk::Fnv1a(out, OutBytes()), h.s); continue; }
    const int64_t t1 = Us();
    g_eng.ExportCut(k, g_buf + 8);
    const uint32_t dig = nk::WordDigest(g_buf + 8, cb);
    memcpy(g_buf, &dig, 4); g_buf[4] = i; g_buf[5] = i >> 8; g_buf[6] = g_buf[7] = 0;
    const int64_t t2 = Us();
    if (!LinkSend(kCut, g_buf, cb + 8)) { Out("#ERR send"); return; }
    const int64_t t3 = Us();
    Msg r; if (!WaitKind(kResult, &r, 20000)) { Out("#ERR result"); return; }
    const int64_t t4 = Us();
    SplitRes s; memcpy(&s, r.data, sizeof s); memcpy(out, r.data + sizeof s, OutBytes()); LinkRelease(r);
    Hex h; h.Bytes(out, std::min(OutBytes(), 16));
    // S model cut input prefix export send peer_import peer_suffix rest peer_wait total digest_ok output_digest output failed_frames
    Out("S %d %d %d %lu %lu %lu %lu %lu %lu %lu %lu %d %08lx %s f%lu", m, k, i, (unsigned long)t_pre, (unsigned long)(t2 - t1), (unsigned long)(t3 - t2),
        (unsigned long)s.t_import, (unsigned long)s.t_suffix, (unsigned long)((t4 - t3) - s.t_import - s.t_suffix), (unsigned long)s.t_wait,
        (unsigned long)(t4 - t0), s.digest_ok, (unsigned long)nk::Fnv1a(out, OutBytes()), h.s, (unsigned long)(g_link.tx_fail - f0));
  }
}

SemaphoreHandle_t g_go, g_txfree; volatile uint32_t g_tx_len; volatile bool g_tx_ok = true;
void TxTask(void*) {
  for (;;) {
    xSemaphoreTake(g_go, portMAX_DELAY);
    if (!LinkSend(kCut, g_buf, g_tx_len)) g_tx_ok = false;
    if (!LinkTakeCredit(20000)) g_tx_ok = false;       // the peer has copied the tensor out of its buffer
    xSemaphoreGive(g_txfree);
  }
}
void CmdPipe(int m, int k, int i0, int n) {
  static nk::Exec e;
  if (!Open(m) || !PeerOpen(m) || k >= g_eng.ops()) { Out("#ERR open"); return; }
  Ctrl c{}; c.op = kPipe; c.m = m; c.k = k; c.n = n; if (!SendCtrl(c)) { Out("#ERR ctrl"); return; }
  vTaskDelay(3);
  LinkFlush(); g_tx_ok = true;
  const uint32_t cb = g_eng.CutBytes(k); uint32_t h = 2166136261u; int got = 0, bad = 0, order = 1; int64_t first = 0, busy = 0, stall = 0;
  const uint32_t f0 = g_link.tx_fail;
  const int64_t t0 = Us();
  auto drain = [&](int ms) { Msg r; if (!LinkRecv(&r, ms)) return false; if (r.kind == kResult) { SplitRes s; memcpy(&s, r.data, sizeof s); bad += !s.digest_ok; order &= s.i == (uint16_t)(i0 + got); h = nk::Fnv1a(r.data + sizeof s, r.len - sizeof s, h); if (!got) first = Us(); ++got; } LinkRelease(r); return true; };
  for (int j = 0; j < n; ++j) {
    const int i = i0 + j;
    e = nk::Exec(); e.digest = nk::kDigestNone;
    busy += RunRange(0, k, &e, Input(m, i), nullptr);
    const int64_t w = Us(); xSemaphoreTake(g_txfree, portMAX_DELAY); stall += Us() - w;
    g_eng.ExportCut(k, g_buf + 8);
    const uint32_t dig = nk::WordDigest(g_buf + 8, cb); memcpy(g_buf, &dig, 4); g_buf[4] = i; g_buf[5] = i >> 8; g_buf[6] = g_buf[7] = 0;
    g_tx_len = cb + 8; xSemaphoreGive(g_go);
    while (drain(0)) {}
  }
  while (got < n && g_tx_ok) if (!drain(20000)) break;
  const int64_t t1 = Us();
  // P model cut first n total_us first_result_us prefix_busy_us stall_us received digest_errors in_order outputs_digest failed_frames
  Out("P %d %d %d %d %lld %lld %lld %lld %d %d %d %08lx %lu", m, k, i0, n, t1 - t0, first - t0, busy, stall, got, bad, order, (unsigned long)h, (unsigned long)(g_link.tx_fail - f0));
  xSemaphoreTake(g_txfree, pdMS_TO_TICKS(1000)); xSemaphoreGive(g_txfree);
}

void CmdRepl(int m, int i0, int n, int dk, int mode, int ck, int who, int fop, uint32_t fbyte, int fmask, bool quiet) {
  static ReplOut a, b; int okc = 0, bad = 0, fail = 0; int64_t sum = 0, sumrun = 0; int32_t mx = 0;
  if (!Open(m) || !PeerOpen(m)) { Out("#ERR open"); return; }
  for (int j = 0; j < n; ++j) {
    Ctrl c{}; c.op = kRepl; c.m = m; c.i = i0 + j; c.dk = dk; c.mode = mode; c.ck = ck; c.fop = fop; c.fbyte = fbyte; c.fmask = fmask; c.k = who == 1;
    const int64_t t0 = Us();
    if (!SendCtrl(c)) { ++fail; continue; }
    const int32_t t_go = Us() - t0; int from = -1; b.d = -9; b.t_run = b.t_verdict = 0;
    if (!Replicate(c, who == 0, &a, &b, &from)) { ++fail; vTaskDelay(200); LinkFlush(); continue; }
    const int32_t tot = Us() - t0;
    if (!quiet) {
      // blame: 0 = this board's own digest changed in the rerun, 1 = it did not (the peer was hit), -1 = no mismatch or baseline
      const int blame = (from < 0 || (mode & 1) || a.d < 0) ? -1 : (a.mine[a.d] != b.mine[a.d] ? 0 : 1);
      // V model input mode ckpt who fault_op go run1 verdict1 diverged_at rerun_from run2 verdict2 diverged_after total blame
      Out("V %d %d %d %d %d %d %ld %ld %ld %d %d %ld %ld %d %ld %d", m, i0 + j, mode, ck, who, fop, (long)t_go, (long)a.t_run, (long)a.t_verdict, a.d, from, (long)b.t_run, (long)b.t_verdict, from < 0 ? -9 : b.d, (long)tot, blame);
    }
    if (a.d == -1) ++okc; else ++bad;
    sum += tot; sumrun += a.t_run; mx = std::max(mx, tot);
  }
  if (quiet) Out("K %d %d %d %d %d %d %d %lld %lld %ld %lu %lu %lu %lu", m, i0, n, mode, okc, bad, fail, sum, sumrun, (long)mx, (unsigned long)g_link.frames_tx, (unsigned long)g_link.tx_fail, (unsigned long)g_link.resent, (unsigned long)g_link.drop);
}

void CmdSeg(const long* a) {
  // SEG model first count digest mode who fault_op fault_byte fault_mask cut1 cut2 cut3   (who: -1 nobody, 0 this board, 1 the other one)
  const int m = a[0], i0 = a[1], n = a[2];
  if (!Open(m) || !PeerOpen(m)) { Out("#ERR open"); return; }
  for (int j = 0; j < n; ++j) {
    Ctrl c{}; c.op = kSeg; c.m = m; c.i = i0 + j; c.dk = a[3]; c.mode = a[4]; c.k = a[5] < 0 ? 0 : 1 << a[5]; c.fop = a[6]; c.fbyte = a[7]; c.fmask = a[8];
    for (int q = 9; q < 12; ++q) if (a[q] > 0) c.cuts[c.nc++] = a[q];
    const LinkStats s0 = g_link; const int64_t t0 = Us();
    if (!SendCtrl(c)) { Out("#ERR ctrl"); continue; }
    SegOut o; static uint8_t out[640];
    if (!Segmented(c, 0, &o)) { Out("#ERR seg"); vTaskDelay(200); LinkFlush(); continue; }
    const int64_t t1 = Us();
    g_eng.ExportCut(g_eng.ops(), out);
    // G model input segments mode who fault_op total run wait checkpoint diverged_at blame reruns ok output_digest total_with_command frames failed emulated
    Out("G %d %d %d %ld %ld %ld %lld %lld %lld %lld %d %d %d %d %08lx %lld %lu %lu %lu", m, i0 + j, c.nc + 1, a[4], a[5], a[6], o.total, o.run, o.wait, o.ck, o.d, o.blame, o.reruns, o.ok, (unsigned long)nk::Fnv1a(out, OutBytes()),
        t1 - t0, (unsigned long)(g_link.frames_tx - s0.frames_tx), (unsigned long)(g_link.tx_fail - s0.tx_fail), (unsigned long)(g_link.emulated - s0.emulated));
  }
}
// SEGQ model first count cut1 cut2 cut3: the same without faults and with one line at the end, for the power measurement
void CmdSegQuiet(const long* a) {
  const int m = a[0]; if (!Open(m) || !PeerOpen(m)) { Out("#ERR open"); return; }
  static uint8_t out[640]; uint32_t h = 2166136261u; int bad = 0, re = 0; int64_t wait = 0; const int64_t t0 = Us();
  for (int j = 0; j < a[2]; ++j) {
    Ctrl c{}; c.op = kSeg; c.m = m; c.i = a[1] + j; c.dk = nk::kDigestWord; c.fop = -1; for (int q = 3; q < 6; ++q) if (a[q] > 0) c.cuts[c.nc++] = a[q];
    SegOut o; if (!SendCtrl(c) || !Segmented(c, 0, &o)) { Out("#ERR seg"); vTaskDelay(200); LinkFlush(); return; }
    bad += !o.ok; re += o.reruns; wait += o.wait; g_eng.ExportCut(g_eng.ops(), out); h = nk::Fnv1a(out, OutBytes(), h);
  }
  // g model first count total wait not_agreed reruns outputs_digest
  Out("g %d %ld %ld %lld %lld %d %d %08lx", m, a[1], a[2], Us() - t0, wait, bad, re, (unsigned long)h);
}
// FSEG model trials kind seed max_len cut1 cut2 cut3: random faults of one kind; operators are drawn in proportion to their time on this board
void CmdFaults(const long* a) {
  const int m = a[0], kind = a[2]; uint32_t x = (uint32_t)a[3] * 2654435761u | 1u;
  if (!Open(m) || !PeerOpen(m)) { Out("#ERR open"); return; }
  auto rnd = [&](uint32_t lim) { x ^= x << 13; x ^= x >> 17; x ^= x << 5; return (uint32_t)(((uint64_t)x * lim) >> 32); };
  static nk::Exec e; static uint32_t w[nk::kMaxOps]; const int n = g_eng.ops(); uint32_t tot = 0; static uint8_t out[640];
  e = nk::Exec(); e.digest = nk::kDigestNone; RunRange(0, n, &e, Input(m, 0), nullptr);
  for (int k = 0; k < n; ++k) tot += w[k] = e.t_op[k] >> 4;
  for (int j = 0; j < a[1]; ++j) {
    Ctrl c{}; c.op = kSeg; c.m = m; c.i = rnd(Table()[m].in_n); c.dk = nk::kDigestWord; c.kind = kind;
    for (int q = 5; q < 8; ++q) if (a[q] > 0) c.cuts[c.nc++] = a[q];
    do { uint32_t u = rnd(tot); int k = 0; while (k < n - 1 && u >= w[k]) u -= w[k++]; c.fop = k; } while (kind == 5 && c.nc && c.fop < c.cuts[0]);
    int from = 0, to = n; for (int q = 0; q < c.nc; ++q) if (c.cuts[q] <= c.fop) from = c.cuts[q]; else { to = c.cuts[q]; break; }
    c.fop2 = from + rnd(to - from); c.fbyte = rnd(g_eng.OpBytes(c.fop)); c.fbyte2 = rnd(kind == 5 ? g_eng.CutBytes(from) : g_eng.OpBytes(c.fop2));
    c.fmask = 1 << rnd(8); c.len = 1 + rnd(a[4]); c.seed = x; const int who = rnd(2); c.k = kind == 3 ? 3 : 1 << who;
    SegOut o; if (!SendCtrl(c) || !Segmented(c, 0, &o)) { Out("#ERR fseg"); vTaskDelay(300); LinkFlush(); continue; }
    g_eng.ExportCut(n, out);
    // F model input kind who op byte mask len seed op2 byte2 from to changed diverged_at blame reruns ok repaired total run wait checkpoint mend output_digest
    Out("F %d %d %d %d %d %lu %d %d %lu %d %lu %d %d %lu %d %d %d %d %d %lld %lld %lld %lld %lld %08lx", m, c.i, kind, c.k, c.fop, (unsigned long)c.fbyte, c.fmask, c.len, (unsigned long)c.seed, c.fop2, (unsigned long)c.fbyte2, from, to,
        (unsigned long)o.changed, o.d, o.blame, o.reruns, o.ok, o.repaired, o.total, o.run, o.wait, o.ck, o.fix, (unsigned long)nk::Fnv1a(out, OutBytes()));
  }
}
// One board alone.  RUNS: n inferences in a row.  TWICE: every inference is run a second time and the digests are compared.
void CmdRuns(int m, int i0, int n, int dk, bool twice) {
  if (!Open(m)) { Out("#ERR open"); return; }
  static nk::Exec e; static uint32_t d0[nk::kMaxOps]; static uint8_t out[640]; uint32_t h = 2166136261u; int bad = 0; const int64_t t0 = Us();
  for (int j = 0; j < n; ++j) for (int r = 0; r <= (int)twice; ++r) {
    e = nk::Exec(); e.digest = (nk::DigestKind)dk; RunRange(0, g_eng.ops(), &e, Input(m, i0 + j), r == 0 ? out : nullptr);
    if (r) bad += memcmp(d0, e.dig, 4 * g_eng.ops()) != 0; else { memcpy(d0, e.dig, sizeof d0); h = nk::Fnv1a(out, OutBytes(), h); }
  }
  // U/Y model first count digest total not_equal outputs_digest
  Out("%c %d %d %d %d %lld %d %08lx", twice ? 'Y' : 'U', m, i0, n, dk, Us() - t0, bad, (unsigned long)h);
}
// ---- admission probes: one inference with other bias values, see host/probe.py -----------------------------------------
struct ProbeEntry { uint32_t cls, model, input, ops, digests, biased, list; };
void CmdProbe(int m, int cls, int n) {
  const uint8_t* p = g_data + kProbeAt; const uint32_t* h = reinterpret_cast<const uint32_t*>(p);
  if (h[0] != 0x42504B4E || !Open(m)) { Out("#ERR probe"); return; }
  const ProbeEntry* t = reinterpret_cast<const ProbeEntry*>(h + 4); const ProbeEntry* q = nullptr;
  for (uint32_t i = 0; i < h[1]; ++i) if ((int)t[i].cls == cls && (int)t[i].model == m) q = t + i;
  if (!q || (int)q->ops != g_eng.ops()) { Out("#ERR probe"); return; }
  static const int32_t* bias[nk::kMaxOps]; memset(bias, 0, sizeof bias); const uint32_t* l = reinterpret_cast<const uint32_t*>(p + q->list); uint32_t bytes = 0;
  for (uint32_t i = 0; i < q->biased; ++i, l += 3) { bias[l[0]] = reinterpret_cast<const int32_t*>(p + l[2]); bytes += 4 * l[1]; }
  const uint32_t* want = reinterpret_cast<const uint32_t*>(p + q->digests);
  for (int j = 0; j < n; ++j) {
    static nk::Exec e; e = nk::Exec(); e.digest = nk::kDigestFnv; e.bias = bias;
    const int64_t t0 = Us(); const uint32_t us = RunRange(0, g_eng.ops(), &e, Input(m, q->input), nullptr); int first = -1, eq = 0;
    for (int k = 0; k < g_eng.ops(); ++k) { eq += e.dig[k] == want[k]; if (first < 0 && e.dig[k] != want[k]) first = k; }
    Hex x; for (int k = 0; k < g_eng.ops(); ++k) x.U32(e.dig[k]);
    // Q model class input bias_bytes run_us total_us equal_digests first_difference digests
    Out("Q %d %d %lu %lu %lu %lld %d %d %s", m, cls, (unsigned long)q->input, (unsigned long)bytes, (unsigned long)us, Us() - t0, eq, first, x.s);
  }
}
// ---- current sensor (INA219, 0.1 ohm): the other board is supplied through it ------------------------------------------
i2c_master_dev_handle_t g_ina = nullptr;
struct Meter { volatile bool on; uint32_t n, err; double t, q, e, q2; float lo, hi; int vlo, vhi; int16_t trace[700], volt[700]; uint32_t at[700]; } g_m;
bool InaRead(uint8_t reg, uint16_t* v) { uint8_t b[2]; if (i2c_master_transmit_receive(g_ina, &reg, 1, b, 2, 20) != ESP_OK) return false; *v = b[0] << 8 | b[1]; return true; }
bool InaWrite(uint8_t reg, uint16_t v) { const uint8_t b[3] = {reg, (uint8_t)(v >> 8), (uint8_t)v}; return i2c_master_transmit(g_ina, b, 3, 20) == ESP_OK; }
void MeterTask(void*) {
  int64_t last = 0;
  for (;;) {
    if (!g_m.on) { last = 0; vTaskDelay(1); continue; }
    uint16_t bus, sh, pw;
    if (!InaRead(2, &bus)) { g_m.err = g_m.err + 1; vTaskDelay(1); continue; }
    if (!(bus & 2)) { vTaskDelay(1); continue; }                                  // no new conversion yet
    uint16_t again, bus2;                                                         // every value is read twice: long jumper wires flip a bit now and then
    if (!InaRead(1, &sh) || !InaRead(1, &again) || !InaRead(2, &bus2) || !InaRead(3, &pw)) { g_m.err = g_m.err + 1; vTaskDelay(1); continue; }   // reading register 3 clears the ready flag
    const int64_t t = Us(); const int16_t raw = (int16_t)sh;                      // 10 uV per step, 0.1 mA with 0.1 ohm
    if (sh != again || (bus >> 3) != (bus2 >> 3) || std::abs((int)raw) > 8000) { g_m.err = g_m.err + 1; continue; }
    if (last && g_m.on) {
      const double dt = (t - last) * 1e-6, i = std::abs((int)raw) * 0.1, v = (bus >> 3) * 0.004 + (raw < 0 ? raw * 1e-5 : 0.0);   // mA; volts at the board that is measured
      const int mv = (bus >> 3) * 4; g_m.vlo = std::min(g_m.vlo, mv); g_m.vhi = std::max(g_m.vhi, mv);
      if (g_m.n < 700) { g_m.trace[g_m.n] = raw; g_m.volt[g_m.n] = mv; g_m.at[g_m.n] = (uint32_t)t; }
      g_m.n = g_m.n + 1; g_m.t += dt; g_m.q += i * dt; g_m.q2 += i * i * dt; g_m.e += i * v * dt; g_m.lo = std::min(g_m.lo, (float)i); g_m.hi = std::max(g_m.hi, (float)i);
    }
    last = t;
  }
}
void MeterStart() { g_m.on = false; vTaskDelay(8); g_m.n = g_m.err = 0; g_m.t = g_m.q = g_m.q2 = g_m.e = 0; g_m.lo = 1e9; g_m.hi = 0; g_m.vlo = 99999; g_m.vhi = 0; g_m.on = true; vTaskDelay(8); }
void MeterStop() { g_m.on = false; vTaskDelay(8); }
void MeterPrint(int64_t us) {
  const double t = g_m.t > 0 ? g_m.t : 1, i = g_m.q / t;
  // J command_us samples measured_s mean_mA sd_mA min_mA max_mA mean_mW errors min_mV max_mV
  Out("J %lld %lu %.4f %.3f %.3f %.1f %.1f %.3f %lu %d %d", us, (unsigned long)g_m.n, g_m.t, i, __builtin_sqrt(std::max(0.0, g_m.q2 / t - i * i)), g_m.lo, g_m.hi, g_m.e / t, (unsigned long)g_m.err, g_m.vlo, g_m.vhi);
}
void CmdIna() {
  if (!g_ina) {
    i2c_master_bus_config_t b = {}; b.i2c_port = I2C_NUM_0; b.sda_io_num = (gpio_num_t)kSda; b.scl_io_num = (gpio_num_t)kScl; b.clk_source = I2C_CLK_SRC_DEFAULT; b.glitch_ignore_cnt = 7; b.flags.enable_internal_pullup = true;
    i2c_master_bus_handle_t h; if (i2c_new_master_bus(&b, &h) != ESP_OK) { Out("#ERR bus"); return; }
    i2c_device_config_t d = {}; d.dev_addr_length = I2C_ADDR_BIT_LEN_7; d.device_address = 0x40; d.scl_speed_hz = 100000;
    if (i2c_master_probe(h, 0x40, 50) != ESP_OK) { Out("#ERR no sensor at 0x40"); i2c_del_master_bus(h); return; }
    if (i2c_master_bus_add_device(h, &d, &g_ina) != ESP_OK) { Out("#ERR device"); return; }
    xTaskCreatePinnedToCore(MeterTask, "meter", 3072, nullptr, 10, nullptr, 0);
  }
  // 16 V range, +-80 mV, bus 12 bit (0.53 ms), shunt mean of 4 conversions (2.13 ms), continuous
  uint16_t c = 0, s = 0, v = 0; const bool ok = InaWrite(0, 0x09D7); vTaskDelay(20); InaRead(0, &c); InaRead(1, &s); InaRead(2, &v);
  Out("I2 %d config=%04x shunt_raw=%d bus_mV=%d", ok, c, (int16_t)s, (v >> 3) * 4);
}
// Wiring check.  A line that stays high against the pull-down inside the chip has a pull-up outside (sensor supplied and
// connected); a line that follows both pulls is open.
void CmdPins() {
  const int p[4] = {kSda, kScl, 16, 17}; int v[4][2];
  for (int i = 0; i < 4; ++i) for (int up = 0; up < 2; ++up) {
    gpio_config_t c = {}; c.pin_bit_mask = 1ull << p[i]; c.mode = GPIO_MODE_INPUT; c.pull_up_en = up ? GPIO_PULLUP_ENABLE : GPIO_PULLUP_DISABLE; c.pull_down_en = up ? GPIO_PULLDOWN_DISABLE : GPIO_PULLDOWN_ENABLE;
    gpio_config(&c); vTaskDelay(5); int n = 0; for (int k = 0; k < 100; ++k) { n += gpio_get_level((gpio_num_t)p[i]); esp_rom_delay_us(20); } v[i][up] = n;
  }
  // I3 for pins 4, 5, 16, 17: share of high readings with pull-down / with pull-up
  Out("I3 4=%d/%d 5=%d/%d 16=%d/%d 17=%d/%d", v[0][0], v[0][1], v[1][0], v[1][1], v[2][0], v[2][1], v[3][0], v[3][1]);
}
void CmdDrive(int pin, int level) {                         // level 0 or 1 drives the pin, -1 releases it
  gpio_config_t c = {}; c.pin_bit_mask = 1ull << pin; c.mode = level < 0 ? GPIO_MODE_INPUT : GPIO_MODE_OUTPUT; gpio_config(&c);
  if (level >= 0) gpio_set_level((gpio_num_t)pin, level);
  Out("I4 %d %d", pin, level);
}
void CmdScan(int sda, int scl) {
  if (g_ina) { Out("#ERR sensor in use"); return; }
  i2c_master_bus_config_t b = {}; b.i2c_port = I2C_NUM_0; b.sda_io_num = (gpio_num_t)sda; b.scl_io_num = (gpio_num_t)scl; b.clk_source = I2C_CLK_SRC_DEFAULT; b.glitch_ignore_cnt = 7; b.flags.enable_internal_pullup = true;
  i2c_master_bus_handle_t h; if (i2c_new_master_bus(&b, &h) != ESP_OK) { Out("#ERR bus"); return; }
  char l[400]; int n = 0, k = 0; for (int a = 8; a < 120; ++a) if (i2c_master_probe(h, a, 20) == ESP_OK) { if (n < 40) k += snprintf(l + k, sizeof l - k, " %02x", a); ++n; }
  i2c_del_master_bus(h); Out("I5 sda=%d scl=%d found=%d%s", sda, scl, n, n ? l : "");
}
// EN command: runs the command and measures the other board meanwhile.  TRACE does the same and lists the samples.
void CmdEnergy(char* cmd, bool trace) {
  if (!g_ina) { Out("#ERR no meter"); return; }
  MeterStart(); const int64_t t0 = Us(); Dispatch(cmd); const int64_t t1 = Us(); MeterStop(); MeterPrint(t1 - t0);
  if (trace) for (uint32_t i = 0, n = std::min<uint32_t>(g_m.n, 700); i < n; i += 40) {
    static char l[900]; int k = 0; for (uint32_t j = i; j < std::min(n, i + 40); ++j) k += snprintf(l + k, sizeof l - k, " %ld:%d:%d", (long)((int64_t)g_m.at[j] - (int64_t)(uint32_t)t0), g_m.trace[j], g_m.volt[j]);
    Out("j%s", l);                                                               // microseconds since the start of the command : shunt steps of 0.1 mA : supply in mV
  }
}
// VIA command: the other board runs the command; its answer lines come back with a ">" in front.  VTO sets the time limit.
int g_via_ms = 60000;
void CmdVia(const char* cmd) {
  while (*cmd == ' ') ++cmd;
  if (!LinkSend(kExec, cmd, strlen(cmd) + 1)) { Out("#ERR via"); return; }
  for (;;) {
    Msg r; if (!WaitKind(kText, &r, g_via_ms)) { Out("#ERR via timeout"); return; }
    static char l[1300]; const uint32_t n = std::min<uint32_t>(r.len, sizeof l - 1); memcpy(l, r.data, n); l[n] = 0; LinkRelease(r);
    char* q = strrchr(l, '~'); if (q) *q = 0;
    if (!strncmp(l, "#E", 2)) return;
    Out(">%s", l);
  }
}

void CmdRows(int m, int i0, int n, int share, int dk) {
  static nk::Exec e; static uint8_t out[640];
  if (!Open(m) || !PeerOpen(m)) { Out("#ERR open"); return; }
  for (int j = 0; j < n; ++j) {
    Ctrl c{}; c.op = kRows; c.m = m; c.i = i0 + j; c.k = share; c.dk = dk;
    if (!SendCtrl(c)) { Out("#ERR ctrl"); return; }
    int64_t t; int same; const uint32_t f0 = g_link.tx_fail;
    if (!SharedRun(c, 0, &e, &t, &same)) { Out("#ERR rows"); vTaskDelay(200); LinkFlush(); return; }
    g_eng.ExportCut(g_eng.ops(), out);
    Hex h; if (dk) for (int k = 0; k < g_eng.ops(); ++k) h.U32(e.dig[k]);
    // H model input share total exchange bytes equal_digests failed_frames output_digest digests
    Out("H %d %d %d %lld %lld %lu %d %lu %08lx %s", m, i0 + j, share, t, g_xch, (unsigned long)g_xbytes, same, (unsigned long)(g_link.tx_fail - f0), (unsigned long)nk::Fnv1a(out, OutBytes()), dk ? h.s : "-");
  }
}

void CmdOps(int m, int i0, int n, int dk) {
  if (!Open(m)) { Out("#ERR open"); return; }
  static uint64_t sum[nk::kMaxOps]; static uint32_t mn[nk::kMaxOps], mx[nk::kMaxOps]; static nk::Exec e;
  memset(sum, 0, sizeof sum); memset(mx, 0, sizeof mx); memset(mn, 0xFF, sizeof mn);
  uint64_t tot = 0, tdig = 0; uint32_t tmin = ~0u, tmax = 0; double sq = 0;
  for (int j = 0; j < n; ++j) {
    e = nk::Exec(); e.digest = (nk::DigestKind)dk; e.first = 0; e.last = g_eng.ops();
    g_eng.ImportCut(0, Input(m, i0 + j));
    const int64_t t0 = Us(); g_eng.Run(&e); const uint32_t t = Us() - t0;
    tot += t; sq += (double)t * t; tmin = std::min(tmin, t); tmax = std::max(tmax, t); tdig += e.t_dig;
    for (int k = 0; k < g_eng.ops(); ++k) { sum[k] += e.t_op[k]; mn[k] = std::min(mn[k], e.t_op[k]); mx[k] = std::max(mx[k], e.t_op[k]); }
    if (j % 8 == 7) vTaskDelay(1);
  }
  Out("T %d %d %d %d %.3f %lu %lu %.3f %.1f", m, i0, n, dk, (double)tot / n, (unsigned long)tmin, (unsigned long)tmax, n > 1 ? __builtin_sqrt(std::max(0.0, (sq - (double)tot * tot / n) / (n - 1))) : 0.0, (double)tdig / n);
  for (int k = 0; k < g_eng.ops(); ++k) Out("O %d %d %d %.1f %lu %lu", m, dk, k, (double)sum[k] / n, (unsigned long)mn[k], (unsigned long)mx[k]);
}
void CmdAgree(int m, int i0, int n) {
  if (!Open(m)) { Out("#ERR open"); return; }
  static nk::Exec e; static uint8_t out[640];
  for (int j = 0; j < n; ++j) {
    e = nk::Exec(); const uint32_t t = RunRange(0, g_eng.ops(), &e, Input(m, i0 + j), out);
    Hex h; for (int k = 0; k < g_eng.ops(); ++k) h.U32(e.dig[k]);
    Out("A %d %d %lu %08lx %s", m, i0 + j, (unsigned long)t, (unsigned long)nk::Fnv1a(out, OutBytes()), h.s);
    if (j % 8 == 7) vTaskDelay(1);
  }
}
// Prints the output of operator k as text, 64 bytes per line.
void CmdDump(int m, int i, int k) {
  if (!Open(m) || k < 0 || k >= g_eng.ops()) { Out("#ERR open"); return; }
  static nk::Exec e; e = nk::Exec(); e.digest = nk::kDigestNone; e.first = 0; e.last = k + 1;
  const uint32_t n = g_eng.OpBytes(k);
  if (n > kBufBytes) { Out("#ERR size"); return; }
  e.ckpt = nullptr; g_eng.ImportCut(0, Input(m, i)); g_eng.Run(&e);
  g_eng.CopyOp(k, g_buf);
  for (uint32_t a = 0; a < n; a += 64) { Hex h; h.Bytes(g_buf + a, std::min<uint32_t>(64, n - a)); Out("X %lu %s", (unsigned long)a, h.s); }
}
// Sends the cut tensors of n inputs to the peer and counts the frames that needed another attempt.
void CmdTensorLink(int m, int k, int i0, int n) {
  if (!Open(m)) { Out("#ERR open"); return; }
  Ctrl c{}; c.op = kLinkTest; c.n = n; if (!SendCtrl(c)) { Out("#ERR ctrl"); return; }
  vTaskDelay(3); while (LinkTakeCredit(0)) {}
  static nk::Exec e; const LinkStats s0 = g_link; int lost = 0, nocredit = 0;
  for (int j = 0; j < n; ++j) {
    e = nk::Exec(); e.digest = nk::kDigestNone; RunRange(0, k, &e, Input(m, i0 + j), g_buf);
    if (!LinkSend(kCut, g_buf, g_eng.CutBytes(k))) { ++lost; const uint32_t z = 0; LinkSend(kCut, &z, 4); }
    if (!LinkTakeCredit(5000)) { ++nocredit; break; }
  }
  // W model cut first n messages_lost no_credit frames failed resent
  Out("W %d %d %d %d %d %d %lu %lu %lu", m, k, i0, n, lost, nocredit, (unsigned long)(g_link.frames_tx - s0.frames_tx), (unsigned long)(g_link.tx_fail - s0.tx_fail), (unsigned long)(g_link.resent - s0.resent));
}
void CmdLink(int bytes, int n, int pattern) {
  Ctrl c{}; c.op = kLinkTest; c.n = n; if (!SendCtrl(c)) { Out("#ERR ctrl"); return; }
  vTaskDelay(3); while (LinkTakeCredit(0)) {}
  for (int i = 0; i < bytes; ++i) g_buf[i] = pattern == 1 ? 0x80 : i * 31;
  const LinkStats s0 = g_link; static uint32_t t[256]; int k = 0; uint64_t tx = 0;
  for (int j = 0; j < n && k < 256; ++j) {
    const int64_t t0 = Us(); if (!LinkSend(kCut, g_buf, bytes)) break; tx += Us() - t0; if (!LinkTakeCredit(5000)) break; t[k++] = Us() - t0;
  }
  if (!k) { Out("#ERR link"); return; }
  std::sort(t, t + k); uint64_t s = 0; for (int i = 0; i < k; ++i) s += t[i];
  // L bytes ok/n mean median p95 min max mean_send frames failed resent dropped rssi
  Out("L %d %d %d %.1f %lu %lu %lu %lu %.1f %lu %lu %lu %lu %ld", bytes, k, n, (double)s / k, (unsigned long)t[k / 2], (unsigned long)t[(k * 95) / 100], (unsigned long)t[0], (unsigned long)t[k - 1], (double)tx / k,
      (unsigned long)(g_link.frames_tx - s0.frames_tx), (unsigned long)(g_link.tx_fail - s0.tx_fail), (unsigned long)(g_link.resent - s0.resent), (unsigned long)(g_link.drop - s0.drop), g_link.rssi_n ? (long)(g_link.rssi_sum / (int32_t)g_link.rssi_n) : 0L);
}
void CmdInfo() {
  esp_chip_info_t ci; esp_chip_info(&ci); uint8_t mac[6]; LinkMac(mac); char sha[65] = {0}; esp_app_get_elf_sha256(sha, sizeof sha);
  Out("I variant=%s chip=%s rev=%d cores=%d mhz=%d mac=%02x:%02x:%02x:%02x:%02x:%02x idf=%s elf=%s", NK_VARIANT, CONFIG_IDF_TARGET, ci.revision, ci.cores, CONFIG_ESP_DEFAULT_CPU_FREQ_MHZ, mac[0], mac[1], mac[2], mac[3], mac[4], mac[5], esp_get_idf_version(), sha);
  Out("I arena=%u buf=%lu heap=%u largest=%u models=%lu data_crc=%08lx dual=%d", (unsigned)g_arena_size, (unsigned long)kBufBytes, (unsigned)heap_caps_get_free_size(MALLOC_CAP_8BIT | MALLOC_CAP_INTERNAL), (unsigned)heap_caps_get_largest_free_block(MALLOC_CAP_8BIT | MALLOC_CAP_INTERNAL), (unsigned long)Models(), (unsigned long)reinterpret_cast<const uint32_t*>(g_data)[3], esp_nn_dual_core_active());
  for (int m = 0; m < (int)Models(); ++m) {
    if (!Open(m)) { Out("I model=%d open=failed", m); continue; }
    Out("I model=%d ops=%d arena=%u inputs=%lu bytes=%lu crc=%08lx", m, g_eng.ops(), (unsigned)g_eng.arena_used(), (unsigned long)Table()[m].in_n, (unsigned long)Table()[m].model_len, (unsigned long)esp_rom_crc32_le(0, g_data + Table()[m].model_off, Table()[m].model_len));
  }
}

// The other board took control over the wire and this board has no computer: stop driving the console pin, whose
// USB chip has no supply, and serve until told to stop.
void Adopt() {
  g_adopted = true; gpio_reset_pin((gpio_num_t)kConsoleTx); gpio_set_direction((gpio_num_t)kConsoleTx, GPIO_MODE_INPUT); gpio_pullup_dis((gpio_num_t)kConsoleTx);
  LinkUart(kWireBaud, kWireTx, kWireRx); Serve();
}
int ReadLine(char* s, int cap) {
  int n = 0; uint8_t ch;
  for (;;) {
    if (uart_read_bytes(UART_NUM_0, &ch, 1, pdMS_TO_TICKS(20)) != 1) { if (!g_hosted && LinkWired()) Adopt(); continue; }
    if (ch == '\n' || ch == '\r') { if (n) { s[n] = 0; return n; } } else if (n < cap - 1 && ch >= 32 && ch < 127) s[n++] = ch;
  }
}
// Runs one command line without its tag.
void Dispatch(char* cmd) {
  long a[12] = {0}; char name[16] = {0}; int na = 0; while (*cmd == ' ') ++cmd; char* q = cmd; int w = 0;
  while (*q && *q != ' ' && w < 15) name[w++] = *q++;
  if (!strcmp(name, "EN") || !strcmp(name, "TRACE")) { CmdEnergy(q, name[0] == 'T'); return; }
  if (!strcmp(name, "VIA")) { CmdVia(q); return; }
  char peer[24] = {0};
  if (!strcmp(name, "ESPNOW")) { while (*q == ' ') ++q; int z = 0; while (*q && *q != ' ' && z < 23) peer[z++] = *q++; }
  while (na < 12) { char* e2; long v = strtol(q, &e2, 0); if (e2 == q) break; a[na++] = v; q = e2; }
  auto both = [&](Ctrl& c) { const bool ok = SendCtrl(c); vTaskDelay(20); return ok; };
  if (!strcmp(name, "INFO")) CmdInfo();
  else if (!strcmp(name, "AGREE")) CmdAgree(a[0], a[1], a[2]);
  else if (!strcmp(name, "OPS")) CmdOps(a[0], a[1], a[2], a[3]);
  else if (!strcmp(name, "RUNS")) CmdRuns(a[0], a[1], a[2], a[3], false);
  else if (!strcmp(name, "TWICE")) CmdRuns(a[0], a[1], a[2], a[3], true);
  else if (!strcmp(name, "PROBE")) CmdProbe(a[0], a[1], std::max(1L, a[2]));
  else if (!strcmp(name, "IDLE")) { vTaskDelay(pdMS_TO_TICKS(a[0])); Out("Z %ld", a[0]); }
  else if (!strcmp(name, "DUAL")) { if (a[0]) esp_nn_dual_core_enable(); else esp_nn_dual_core_disable(); Out("D %d", esp_nn_dual_core_active()); }
  else if (!strcmp(name, "ESPNOW")) { unsigned x[6]; uint8_t mac[6]; if (sscanf(peer, "%x:%x:%x:%x:%x:%x", x, x + 1, x + 2, x + 3, x + 4, x + 5) == 6) { for (int i = 0; i < 6; ++i) mac[i] = x[i]; const bool ok = LinkEspNow(a[0], a[1], a[2], mac); Out("N %d version=%lu heap=%u", ok, (unsigned long)LinkEspNowVersion(), (unsigned)heap_caps_get_free_size(MALLOC_CAP_8BIT | MALLOC_CAP_INTERNAL)); } }
  else if (!strcmp(name, "RADIOOFF")) { LinkRadioOff(); Out("N 1 radio off"); }
  else if (!strcmp(name, "WIRE")) Out("N %d wire", LinkUart(a[0] ? a[0] : kWireBaud, kWireTx, kWireRx));
  else if (!strcmp(name, "BAUD")) { Ctrl c{}; c.op = kBaudRate; c.fbyte = a[0]; Msg r; bool ok = SendCtrl(c) && WaitKind(kReady, &r, 1000); if (ok) { LinkRelease(r); ok = LinkUart(a[0], kWireTx, kWireRx); vTaskDelay(20); } Out("N %d baud=%ld", ok, a[0]); }
  else if (!strcmp(name, "USE")) { Ctrl c{}; c.op = kUse; c.k = a[0]; const bool ok = both(c); LinkUse(a[0]); Out("N %d use=%ld", ok, a[0]); }
  else if (!strcmp(name, "LOSS")) { Ctrl c{}; c.op = kLoss; c.n = a[0]; LinkSetLoss(0); const bool ok = both(c); LinkSetLoss(a[0]); Out("N %d loss=%ld", ok, a[0]); }
  else if (!strcmp(name, "RATE")) { Ctrl c{}; c.op = kRate; c.k = a[0]; c.fbyte = a[1]; bool ok = both(c); LinkSetFrame(a[1]); ok &= LinkSetRate(a[0]); Out("N %d rate=%ld frame=%ld", ok, a[0], a[1]); }
  else if (!strcmp(name, "PING")) { Ctrl c{}; c.op = kPing; Msg r; const int64_t t0 = Us(); const bool ok = SendCtrl(c) && WaitKind(kReady, &r, 1000); if (ok) LinkRelease(r); Out("N %d ping %lld", ok, Us() - t0); }
  else if (!strcmp(name, "SERVE")) Serve();
  else if (!strcmp(name, "STOP")) { Ctrl c{}; c.op = kStop; Out("N %d stop", SendCtrl(c)); }
  else if (!strcmp(name, "LINK")) CmdLink(a[0], a[1], a[2]);
  else if (!strcmp(name, "TENS")) CmdTensorLink(a[0], a[1], a[2], a[3]);
  else if (!strcmp(name, "ROWS")) CmdRows(a[0], a[1], std::max(1L, a[2]), a[3], a[4]);
  else if (!strcmp(name, "WHITE")) { LinkSetWhitening(a[0]); Out("N 1 white=%ld", a[0]); }
  else if (!strcmp(name, "DUMP")) CmdDump(a[0], a[1], a[2]);
  else if (!strcmp(name, "SPLIT")) CmdSplit(a[0], a[1], a[2], a[3]);
  else if (!strcmp(name, "PIPE")) CmdPipe(a[0], a[1], a[2], a[3]);
  else if (!strcmp(name, "REPL")) CmdRepl(a[0], a[1], a[2], a[3], a[4], a[5], -1, -1, 0, 0, a[6]);
  else if (!strcmp(name, "SEG")) CmdSeg(a);
  else if (!strcmp(name, "SEGQ")) CmdSegQuiet(a);
  else if (!strcmp(name, "FSEG")) CmdFaults(a);
  else if (!strcmp(name, "FAULT")) CmdRepl(a[0], a[1], 1, a[2], a[3], a[4], a[5], a[6], a[7], a[8], false);
  else if (!strcmp(name, "INA")) CmdIna();
  else if (!strcmp(name, "VTO")) { g_via_ms = std::max(100L, a[0]); Out("N 1 limit=%d", g_via_ms); }
  else if (!strcmp(name, "PINS")) CmdPins();
  else if (!strcmp(name, "DRIVE")) CmdDrive(a[0], a[1]);
  else if (!strcmp(name, "SCAN")) CmdScan(a[0] ? a[0] : kSda, a[1] ? a[1] : kScl);
  else if (!strcmp(name, "METER")) { if (g_ina) { MeterStart(); const int64_t t0 = Us(); vTaskDelay(pdMS_TO_TICKS(a[0])); const int64_t t1 = Us(); MeterStop(); MeterPrint(t1 - t0); } else Out("#ERR no meter"); }
  else { Out("#ERR unknown"); return; }
  if (!g_remote) g_hosted = true;
}
void MainTask(void*) {
  static char s[200];
  nk::g_clock = Cycles;
  nk::g_crc32 = [](uint32_t c, const uint8_t* p, uint32_t n) { return esp_rom_crc32_le(c, p, n); };
  LinkListen(kWireBaud, kWireRx);
  Out("#BOOT %s arena=%u", NK_VARIANT, (unsigned)g_arena_size);
  for (;;) {
    ReadLine(s, sizeof s);
    // "<tag> COMMAND args": the tag is echoed so that the host can match answers.
    char* sp = strchr(s, ' '); if (!sp) continue; *sp = 0;
    char name[16] = {0}; sscanf(sp + 1, "%15s", name);
    Out("#B %s %s", s, name);
    if (!strcmp(name, "SERVE")) g_hosted = true;
    const int64_t t0 = Us();
    Dispatch(sp + 1);
    Out("#E %s %lld", s, Us() - t0);
  }
}
}  // namespace

extern "C" void app_main() {
  uart_config_t c = {};
  c.baud_rate = kBaud; c.data_bits = UART_DATA_8_BITS; c.parity = UART_PARITY_DISABLE; c.stop_bits = UART_STOP_BITS_1; c.source_clk = UART_SCLK_DEFAULT;
  uart_driver_install(UART_NUM_0, 2048, 8192, 0, nullptr, 0);
  uart_param_config(UART_NUM_0, &c);
#if CONFIG_IDF_TARGET_ESP32
  size_t want = 112 * 1024;
#else
  size_t want = 120 * 1024;
#endif
  for (; want >= 64 * 1024; want -= 2048) if ((g_arena = static_cast<uint8_t*>(heap_caps_aligned_alloc(16, want, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT)))) break;
  g_arena_size = g_arena ? want : 0;
  g_buf = static_cast<uint8_t*>(heap_caps_aligned_alloc(16, kBufBytes, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT));
  const esp_partition_t* p = esp_partition_find_first(ESP_PARTITION_TYPE_DATA, (esp_partition_subtype_t)0x40, "bench");
  esp_partition_mmap_handle_t h; const void* map = nullptr;
  if (p) esp_partition_mmap(p, 0, p->size, ESP_PARTITION_MMAP_DATA, &map, &h);
  g_data = static_cast<const uint8_t*>(map);
  LinkInit(g_buf, kBufBytes);
  g_go = xSemaphoreCreateBinary(); g_txfree = xSemaphoreCreateBinary(); xSemaphoreGive(g_txfree);
  xTaskCreatePinnedToCore(TxTask, "tx", 4096, nullptr, 6, nullptr, 0);
  if (!g_arena || !g_buf || !g_data || reinterpret_cast<const uint32_t*>(g_data)[0] != 0x3144424E) { Out("#FATAL arena=%d buf=%d data=%d", g_arena != nullptr, g_buf != nullptr, g_data != nullptr); return; }
  xTaskCreatePinnedToCore(MainTask, "main_nk", 12288, nullptr, 5, nullptr, 1);
}
