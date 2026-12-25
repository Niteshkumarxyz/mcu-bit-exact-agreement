#!/bin/bash
# collect.sh <name>: copies the images of one build to flash/
R=$(cd "$(dirname "$0")/.." && pwd); o=$R/build/fw2_$1/out; cp $o/mcu_cluster_node.bin $R/flash/$1.bin; cp $o/bootloader/bootloader.bin $R/flash/boot_${1:0:1}.bin; cp $o/partition_table/partition-table.bin $R/flash/table.bin; cp $R/firmware/bench.bin $R/flash/bench.bin; sha256sum $R/flash/*.bin
