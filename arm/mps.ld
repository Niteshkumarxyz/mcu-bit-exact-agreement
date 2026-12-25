/* code and data split; ORIGIN values are given on the command line */
MEMORY { CODE (rx) : ORIGIN = CODE_ORG, LENGTH = CODE_LEN  RAM (rwx) : ORIGIN = RAM_ORG, LENGTH = RAM_LEN }
ENTRY(Reset_Handler)
SECTIONS {
  .text : { KEEP(*(.vectors)) *(.text*) *(.rodata*) KEEP(*(.init)) KEEP(*(.fini)) KEEP(*(.eh_frame*)) } > CODE
  .ARM.extab : { *(.ARM.extab*) } > CODE
  __exidx_start = .; .ARM.exidx : { *(.ARM.exidx*) } > CODE  __exidx_end = .;
  .init_array : { . = ALIGN(8); __preinit_array_start = .; KEEP(*(.preinit_array*)) __preinit_array_end = .; __init_array_start = .; KEEP(*(SORT(.init_array.*))) KEEP(*(.init_array)) __init_array_end = .; __fini_array_start = .; KEEP(*(.fini_array*)) __fini_array_end = .; } > CODE
  . = ALIGN(8); __etext = LOADADDR(.data);
  .data : { . = ALIGN(8); __data_start__ = .; *(.data*) . = ALIGN(8); __data_end__ = .; } > RAM AT > CODE
  .bss (NOLOAD) : { . = ALIGN(8); __bss_start__ = .; *(.bss*) *(COMMON) . = ALIGN(8); __bss_end__ = .; } > RAM
  end = .; __end__ = .; PROVIDE(end = .);
  __stack = ORIGIN(RAM) + LENGTH(RAM); __HeapLimit = __stack - 0x8000;
}
