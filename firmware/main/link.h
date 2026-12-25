// Message transport between two boards: ESP-NOW on real hardware, UART as a
// wired alternative (also used under emulation).
#pragma once
#include <cstdint>
#include "freertos/FreeRTOS.h"
#include "freertos/queue.h"
#include "freertos/semphr.h"

enum MsgKind : uint8_t { kCtrl = 1, kCut = 2, kResult = 3, kDigest = 4, kCredit = 5, kReady = 6, kExec = 7, kText = 8 };

struct Msg {              // a received message; data stays valid until LinkRelease
  uint8_t kind;
  uint8_t slot;           // 0xFF: the large buffer
  uint16_t id;
  uint32_t len;
  uint8_t* data;
  int64_t t_us;           // local time when the last byte arrived
};

struct LinkStats {
  uint32_t frames_tx, frames_rx, tx_fail, resent, dup, drop, bytes_tx, emulated;
  int32_t rssi_sum; uint32_t rssi_n;
};
extern LinkStats g_link;

bool LinkInit(uint8_t* large_rx, uint32_t large_cap);
bool LinkEspNow(int channel, int rate, int frame_payload, const uint8_t peer[6]);
bool LinkUart(int baud, int tx, int rx);
// The wire can be up next to the radio.  LinkListen only listens (nothing is driven); LinkWired says that a frame came in.
bool LinkListen(int baud, int rx);
bool LinkWired();
void LinkUse(bool radio);              // which of the two carries the protocol; texts and remote commands use the wire if it is up
void LinkRadioOff();
// Emulated frame loss, in 1/1000.  Both boards derive from the frame header which attempts count as lost: the frame is
// sent, the receiver ignores it and the sender treats it as not acknowledged.
void LinkSetLoss(int permille);
void LinkSetFrame(int payload);
// Payload whitening: every frame is XORed with a pseudo-random stream whose key changes with each attempt.
void LinkSetWhitening(bool on);
bool LinkSetRate(int rate);
void LinkMac(uint8_t mac[6]);
uint32_t LinkEspNowVersion();
// Blocks until every frame has been acknowledged by the peer's radio (or written to the UART).
bool LinkSend(uint8_t kind, const void* data, uint32_t len);
bool LinkRecv(Msg* m, int timeout_ms);
void LinkRelease(const Msg& m);
bool LinkTakeCredit(int timeout_ms);
void LinkFlush();
