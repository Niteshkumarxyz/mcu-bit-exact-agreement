#include <stdint.h>
extern uint32_t __stack; extern void _start(void); extern uint32_t __bss_start__, __bss_end__, __etext, __data_start__, __data_end__;
void Reset_Handler(void) {
  *(volatile uint32_t*)0xE000ED88 |= 0xFu << 20;            /* FPU and vector unit on */
  __asm volatile("dsb\n isb");
  for (uint32_t *s = &__etext, *d = &__data_start__; d < &__data_end__;) *d++ = *s++;
#ifdef OWN_START
  for (uint32_t* d = &__bss_start__; d < &__bss_end__;) *d++ = 0;
  extern void initialise_monitor_handles(void); extern void __libc_init_array(void); extern int main(void); extern void exit(int);
  initialise_monitor_handles(); __libc_init_array(); exit(main());
#else
  _start();
#endif
}
void Fault_Handler(void) { __asm volatile("mov r0, #0x18\n ldr r1, =0x20024\n bkpt 0xAB"); for (;;) {} }
__attribute__((section(".vectors"), used)) void* const vec[16] = {&__stack, Reset_Handler, Fault_Handler, Fault_Handler, Fault_Handler, Fault_Handler, Fault_Handler};
