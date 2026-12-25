#include "link.h"

#include <algorithm>
#include <cstring>

#include "driver/gpio.h"
#include "driver/uart.h"
#include "esp_event.h"
#include "esp_mac.h"
#include "esp_netif.h"
#include "esp_now.h"
#include "esp_rom_crc.h"
#include "esp_timer.h"
#include "esp_wifi.h"
#include "freertos/task.h"
#include "nvs_flash.h"

LinkStats g_link;

namespace {
constexpr uint16_t kMagic = 0x4B4E;
struct __attribute__((packed)) Hdr {
  uint16_t magic; uint8_t kind; uint8_t rsv; uint16_t id; uint16_t seq; uint16_t nfrag; uint16_t len; uint32_t offset; uint32_t total;
};
static_assert(sizeof(Hdr) == 20);
constexpr int kMaxFrame = 1470;
constexpr int kSlots = 6;
constexpr int kSlotBytes = (kMaxFrame - (int)sizeof(Hdr)) & ~3;
constexpr int kMaxFrag = 256;

enum Driver { kNone, kNow, kUart } g_drv = kNone, g_cur = kNone;   // for the protocol, and for the message being sent
bool g_now_up = false, g_wire_up = false, g_wire_tx = false;
volatile bool g_wired = false;
volatile int g_loss = 0;
bool Lost(uint16_t id, uint16_t seq, uint8_t attempt) {
  if (!g_loss) return false;
  uint32_t x = ((uint32_t)id << 16 | seq) * 2654435761u ^ (attempt * 0x9E3779B9u); x ^= x >> 15; x *= 2246822519u; x ^= x >> 13; x *= 3266489917u; x ^= x >> 16;
  return (int)(x % 1000) < g_loss;
}
uint8_t g_peer[6];
int g_payload = kSlotBytes;
bool g_white = true;
// XORs n bytes (rounded up to whole words) in place; p is word aligned.
void Whiten(uint8_t* p, int n, uint16_t id, uint16_t seq, uint8_t attempt) {
  uint32_t x = (0x9E3779B9u ^ ((uint32_t)id << 16) ^ ((uint32_t)seq << 5) ^ attempt) * 2654435761u | 1u;
  uint32_t* q = reinterpret_cast<uint32_t*>(p);
  int w = n >> 2;
  for (; w; --w) { x ^= x << 13; x ^= x >> 17; x ^= x << 5; *q++ ^= x; }
  if (n & 3) { x ^= x << 13; x ^= x >> 17; x ^= x << 5; uint8_t* b = reinterpret_cast<uint8_t*>(q); for (int i = 0; i < (n & 3); ++i) b[i] ^= x >> (8 * i); }
}
uint16_t g_next_id = 1;

alignas(4) uint8_t g_slots[kSlots][kSlotBytes];
volatile uint32_t g_slot_busy = 0;
portMUX_TYPE g_mux = portMUX_INITIALIZER_UNLOCKED;
uint8_t* g_large; uint32_t g_large_cap;
volatile bool g_large_busy = false;     // complete message waiting for its reader
uint16_t g_large_id = 0; uint32_t g_large_got = 0;
uint32_t g_seen[kMaxFrag / 32];
uint16_t g_last_small = 0, g_last_credit = 0;

QueueHandle_t g_rx;
SemaphoreHandle_t g_credit, g_window, g_tx_lock;
volatile uint32_t g_sent_ok, g_sent_fail;
constexpr int kWindow = 4;
uint16_t g_order[kWindow * 4]; bool g_order_lost[kWindow * 4]; volatile uint32_t g_head, g_tail;
uint8_t g_failed[kMaxFrag];
alignas(4) uint8_t g_txbuf[kMaxFrame + 12];

// Runs in the Wi-Fi task (ESP-NOW) or the UART receive task.
void OnFrame(const uint8_t* p, int n) {
  Hdr h;
  if (n < (int)sizeof(Hdr)) return;
  memcpy(&h, p, sizeof h);
  if (h.magic != kMagic || (int)(h.len + sizeof(Hdr)) != n) { g_link.drop++; return; }
  if (Lost(h.id, h.seq, h.rsv)) { g_link.emulated++; return; }
  g_link.frames_rx++;
  const int64_t now = esp_timer_get_time();
  // A frame is sent again when its acknowledgement was lost, so copies must not count twice.
  if (h.kind == kCredit) { if (h.id == g_last_credit) g_link.dup++; else { g_last_credit = h.id; xSemaphoreGive(g_credit); } return; }
  if (h.nfrag == 1) {
    if (h.id == g_last_small) { g_link.dup++; return; }
    int s = -1;
    portENTER_CRITICAL(&g_mux);
    for (int i = 0; i < kSlots; ++i) if (!(g_slot_busy & (1u << i))) { s = i; g_slot_busy = g_slot_busy | (1u << i); break; }
    portEXIT_CRITICAL(&g_mux);
    if (s < 0) { g_link.drop++; return; }
    g_last_small = h.id;
    memcpy(g_slots[s], p + sizeof h, h.len);
    if (h.rsv & 0x80) Whiten(g_slots[s], h.len, h.id, h.seq, h.rsv);
    Msg m{h.kind, (uint8_t)s, h.id, h.len, g_slots[s], now};
    xQueueSend(g_rx, &m, 0);
    return;
  }
  if (g_large_busy) { if (h.id == g_large_id) g_link.dup++; else g_link.drop++; return; }
  if (h.id != g_large_id) { g_large_id = h.id; g_large_got = 0; memset(g_seen, 0, sizeof g_seen); }
  if (h.seq >= kMaxFrag || h.offset + h.len > g_large_cap) { g_link.drop++; return; }
  const uint32_t bit = 1u << (h.seq & 31);
  if (g_seen[h.seq >> 5] & bit) { g_link.dup++; return; }
  g_seen[h.seq >> 5] |= bit;
  memcpy(g_large + h.offset, p + sizeof h, h.len);
  if (h.rsv & 0x80) Whiten(g_large + h.offset, h.len, h.id, h.seq, h.rsv);
  if (++g_large_got == h.nfrag) {
    g_large_busy = true;
    Msg m{h.kind, 0xFF, h.id, h.total, g_large, now};
    xQueueSend(g_rx, &m, 0);
  }
}

void OnSent(bool ok) {
  const uint16_t seq = g_order[g_tail % (kWindow * 4)];
  if (g_order_lost[g_tail % (kWindow * 4)]) ok = false;
  g_tail = g_tail + 1;
  if (ok) g_sent_ok = g_sent_ok + 1; else { g_failed[seq] = 1; g_sent_fail = g_sent_fail + 1; g_link.tx_fail++; }
  xSemaphoreGive(g_window);
}

void NowRecv(const esp_now_recv_info_t* info, const uint8_t* d, int n) {
  if (memcmp(info->src_addr, g_peer, 6) != 0) return;
  g_link.rssi_sum += info->rx_ctrl->rssi; g_link.rssi_n++;
  OnFrame(d, n);
}
void NowSent(const esp_now_send_info_t*, esp_now_send_status_t st) { OnSent(st == ESP_NOW_SEND_SUCCESS); }

void UartRx(void*) {
  static uint8_t f[kMaxFrame + 8];
  int have = 0;
  for (;;) {
    const int want = have < 4 ? 4 - have : 0;
    if (want) { int r = uart_read_bytes(UART_NUM_1, f + have, want, portMAX_DELAY); if (r > 0) have += r; if (have < 4) continue; }
    const int len = f[2] | (f[3] << 8);
    if (f[0] != 0xA5 || f[1] != 0x5A || len > kMaxFrame) { memmove(f, f + 1, 3); have = 3; continue; }
    int got = 0;
    while (got < len + 4) { int r = uart_read_bytes(UART_NUM_1, f + 4 + got, len + 4 - got, pdMS_TO_TICKS(500)); if (r <= 0) break; got += r; }
    have = 0;
    if (got < len + 4) { g_link.drop++; continue; }
    uint32_t c; memcpy(&c, f + 4 + len, 4);
    if (c != esp_rom_crc32_le(0, f + 4, len)) { g_link.drop++; continue; }
    g_wired = true;
    OnFrame(f + 4, len);
  }
}

bool SendFrame(uint16_t seq, const Hdr& h, const uint8_t* data) {
  xSemaphoreTake(g_window, portMAX_DELAY);
  g_order[g_head % (kWindow * 4)] = seq; g_order_lost[g_head % (kWindow * 4)] = Lost(h.id, seq, h.rsv);
  g_head = g_head + 1;
  const int n = sizeof(Hdr) + h.len;
  g_link.frames_tx++; g_link.bytes_tx += n;
  if (g_cur == kUart) {
    uint8_t pre[4] = {0xA5, 0x5A, (uint8_t)n, (uint8_t)(n >> 8)};
    memcpy(g_txbuf, &h, sizeof h); memcpy(g_txbuf + sizeof h, data, h.len);
    if (h.rsv & 0x80) Whiten(g_txbuf + sizeof h, h.len, h.id, h.seq, h.rsv);
    const uint32_t c = esp_rom_crc32_le(0, g_txbuf, n); memcpy(g_txbuf + n, &c, 4);
    uart_write_bytes(UART_NUM_1, pre, 4); uart_write_bytes(UART_NUM_1, g_txbuf, n + 4);
    OnSent(true);
    return true;
  }
  memcpy(g_txbuf, &h, sizeof h); memcpy(g_txbuf + sizeof h, data, h.len);
  if (h.rsv & 0x80) Whiten(g_txbuf + sizeof h, h.len, h.id, h.seq, h.rsv);
  for (int t = 0; t < 200; ++t) {
    const esp_err_t e = esp_now_send(g_peer, g_txbuf, n);
    if (e == ESP_OK) return true;
    if (e != ESP_ERR_ESPNOW_NO_MEM) break;
    vTaskDelay(1);
  }
  OnSent(false);   // never queued: treat as a failed frame
  return false;
}
}  // namespace

bool LinkInit(uint8_t* large_rx, uint32_t cap) {
  g_large = large_rx; g_large_cap = cap;
  g_rx = xQueueCreate(kSlots + 2, sizeof(Msg));
  g_credit = xSemaphoreCreateCounting(8, 0);
  g_window = xSemaphoreCreateCounting(kWindow, kWindow);
  g_tx_lock = xSemaphoreCreateMutex();
  return g_rx && g_credit && g_window && g_tx_lock;
}

void LinkMac(uint8_t mac[6]) { esp_read_mac(mac, ESP_MAC_WIFI_STA); }
uint32_t LinkEspNowVersion() { uint32_t v = 0; if (g_now_up) esp_now_get_version(&v); return v; }
void LinkSetLoss(int permille) { g_loss = permille; }
bool LinkWired() { return g_wired; }
void LinkUse(bool radio) { if (radio ? g_now_up : g_wire_up && g_wire_tx) g_drv = radio ? kNow : kUart; }
void LinkRadioOff() { if (g_now_up) { LinkUse(false); esp_wifi_stop(); g_now_up = false; } }
void LinkSetFrame(int payload) { g_payload = std::max(32, std::min(payload, kSlotBytes)) & ~3; }
void LinkSetWhitening(bool on) { g_white = on; }

bool LinkSetRate(int rate) {
  if (!g_now_up) return true;
  esp_now_rate_config_t rc = {};
  if (rate == 0) { rc.phymode = WIFI_PHY_MODE_11B; rc.rate = WIFI_PHY_RATE_1M_L; }
  else if (rate == 1) { rc.phymode = WIFI_PHY_MODE_11G; rc.rate = WIFI_PHY_RATE_24M; }
  else if (rate == 2) { rc.phymode = WIFI_PHY_MODE_11G; rc.rate = WIFI_PHY_RATE_54M; }
  else { rc.phymode = WIFI_PHY_MODE_HT20; rc.rate = WIFI_PHY_RATE_MCS7_LGI; }
  return esp_now_set_peer_rate_config(g_peer, &rc) == ESP_OK;
}

bool LinkEspNow(int channel, int rate, int frame_payload, const uint8_t peer[6]) {
  static bool once = false;
  if (g_now_up) { g_drv = kNow; LinkSetFrame(frame_payload); return LinkSetRate(rate); }
  if (once) {                                       // the radio was stopped: start it again
    if (esp_wifi_start() != ESP_OK) return false;
    esp_wifi_set_ps(WIFI_PS_NONE); esp_wifi_set_channel(channel, WIFI_SECOND_CHAN_NONE);
    g_now_up = true; g_drv = kNow; LinkSetFrame(frame_payload); return LinkSetRate(rate);
  }
  memcpy(g_peer, peer, 6);
  esp_err_t e = nvs_flash_init();
  if (e == ESP_ERR_NVS_NO_FREE_PAGES || e == ESP_ERR_NVS_NEW_VERSION_FOUND) { nvs_flash_erase(); e = nvs_flash_init(); }
  if (e != ESP_OK) return false;
  if (esp_netif_init() != ESP_OK || esp_event_loop_create_default() != ESP_OK) return false;
  wifi_init_config_t cfg = WIFI_INIT_CONFIG_DEFAULT();
  if (esp_wifi_init(&cfg) != ESP_OK) return false;
  esp_wifi_set_storage(WIFI_STORAGE_RAM);
  if (esp_wifi_set_mode(WIFI_MODE_STA) != ESP_OK || esp_wifi_start() != ESP_OK) return false;
  esp_wifi_set_ps(WIFI_PS_NONE);
  if (esp_wifi_set_channel(channel, WIFI_SECOND_CHAN_NONE) != ESP_OK) return false;
  if (esp_now_init() != ESP_OK) return false;
  esp_now_register_recv_cb(NowRecv);
  esp_now_register_send_cb(NowSent);
  esp_now_peer_info_t p = {};
  memcpy(p.peer_addr, peer, 6); p.channel = channel; p.ifidx = WIFI_IF_STA; p.encrypt = false;
  if (esp_now_add_peer(&p) != ESP_OK) return false;
  once = g_now_up = true; g_drv = kNow;
  LinkSetFrame(frame_payload);
  return LinkSetRate(rate);
}

bool LinkListen(int baud, int rx) {
  if (g_wire_up) return true;
  uart_config_t c = {};
  c.baud_rate = baud; c.data_bits = UART_DATA_8_BITS; c.parity = UART_PARITY_DISABLE; c.stop_bits = UART_STOP_BITS_1;
  c.flow_ctrl = UART_HW_FLOWCTRL_DISABLE; c.source_clk = UART_SCLK_DEFAULT;
  if (uart_driver_install(UART_NUM_1, 8192, 4096, 0, nullptr, 0) != ESP_OK) return false;
  if (uart_param_config(UART_NUM_1, &c) != ESP_OK) return false;
  if (uart_set_pin(UART_NUM_1, UART_PIN_NO_CHANGE, rx, UART_PIN_NO_CHANGE, UART_PIN_NO_CHANGE) != ESP_OK) return false;
  gpio_pullup_en((gpio_num_t)rx);
  return g_wire_up = xTaskCreatePinnedToCore(UartRx, "link_rx", 4096, nullptr, 18, nullptr, 0) == pdPASS;
}
bool LinkUart(int baud, int tx, int rx) {
  if (!LinkListen(baud, rx)) return false;
  uart_wait_tx_done(UART_NUM_1, pdMS_TO_TICKS(100));
  if (uart_set_baudrate(UART_NUM_1, baud) != ESP_OK || uart_set_pin(UART_NUM_1, tx, rx, UART_PIN_NO_CHANGE, UART_PIN_NO_CHANGE) != ESP_OK) return false;
  g_wire_tx = true;
  if (g_drv == kNone) g_drv = kUart;
  return true;
}

bool LinkSend(uint8_t kind, const void* data, uint32_t len) {
  xSemaphoreTake(g_tx_lock, portMAX_DELAY);
  g_cur = (kind == kExec || kind == kText) && g_wire_tx ? kUart : g_drv;
  if (g_cur == kNone) { xSemaphoreGive(g_tx_lock); return false; }
  const uint8_t* p = static_cast<const uint8_t*>(data);
  Hdr h{kMagic, kind, 0, g_next_id, 0, 0, 0, 0, len};
  if (++g_next_id == 0) g_next_id = 1;
  const uint32_t nfrag = len == 0 ? 1 : (len + g_payload - 1) / g_payload;
  bool ok = nfrag <= kMaxFrag;
  if (ok) {
    h.nfrag = nfrag;
    memset(g_failed, 0, nfrag);
    auto send = [&](uint32_t s) {
      h.seq = s; h.offset = s * g_payload; h.len = std::min<uint32_t>(g_payload, len - h.offset);
      SendFrame(s, h, p + h.offset);
    };
    h.rsv = g_white ? 0x80 : 0;
    for (uint32_t s = 0; s < nfrag; ++s) send(s);
    for (int round = 0; round < 12; ++round) {
      for (int i = 0; i < kWindow; ++i) xSemaphoreTake(g_window, portMAX_DELAY);   // wait for all callbacks
      for (int i = 0; i < kWindow; ++i) xSemaphoreGive(g_window);
      ok = true; if (g_white) h.rsv = 0x80 | (round + 1);
      for (uint32_t s = 0; s < nfrag; ++s) if (g_failed[s]) { ok = false; g_failed[s] = 0; g_link.resent++; send(s); }
      if (ok) break;
    }
  }
  xSemaphoreGive(g_tx_lock);
  return ok;
}

bool LinkRecv(Msg* m, int timeout_ms) { return xQueueReceive(g_rx, m, pdMS_TO_TICKS(timeout_ms)) == pdTRUE; }
void LinkRelease(const Msg& m) {
  if (m.slot == 0xFF) { g_large_busy = false; return; }
  portENTER_CRITICAL(&g_mux); g_slot_busy = g_slot_busy & ~(1u << m.slot); portEXIT_CRITICAL(&g_mux);
}
bool LinkTakeCredit(int timeout_ms) { return xSemaphoreTake(g_credit, pdMS_TO_TICKS(timeout_ms)) == pdTRUE; }
void LinkFlush() {
  Msg m;
  while (xQueueReceive(g_rx, &m, 0) == pdTRUE) LinkRelease(m);
  while (xSemaphoreTake(g_credit, 0) == pdTRUE) {}
}
