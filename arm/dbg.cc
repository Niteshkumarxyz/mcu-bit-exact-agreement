#include <cstdarg>
#include <cstdio>
#include "tensorflow/lite/micro/debug_log.h"
extern "C" void DebugLog(const char* f, va_list a) { vprintf(f, a); }
extern "C" int DebugVsnprintf(char* b, size_t n, const char* f, va_list a) { return vsnprintf(b, n, f, a); }
