ENTRY(_banz_arc_entry)
SECTIONS {
    . = 0x40006000;
    .text : {
        *(.text.entry)
        *(.text .text.*)
        *(.rodata .rodata.*)
    }
    /DISCARD/ : {
        *(.comment)
        *(.note*)
        *(.eh_frame*)
        *(.ARC.attributes)
    }
}
