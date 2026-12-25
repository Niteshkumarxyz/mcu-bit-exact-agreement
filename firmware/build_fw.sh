#!/bin/bash
# build_fw.sh <name> <target> <esp-nn dir> [extra sdkconfig lines...]
set -e
R=$(cd "$(dirname "$0")/.." && pwd)
export IDF_TOOLS_PATH=${IDF_TOOLS_PATH:-$R/idf_tools} IDF_COMPONENT_MANAGER=0
. $R/src/esp-idf/export.sh >/dev/null 2>&1
name=$1; target=$2; nn=$3; shift 3
cp $R/core/nk_core.h $R/core/nk_core.cc $R/firmware/main/
S=$R/build/fw2_$name; mkdir -p $S/components
ln -sfn $R/src/esp-tflm $S/components/esp-tflite-micro; ln -sfn $nn $S/components/esp-nn
export NK_COMPONENTS=$S/components
printf '%s\n' "$@" > $S/sdkconfig.extra
cd $R/firmware
idf.py -B $S/out -DIDF_TARGET=$target -DSDKCONFIG=$S/sdkconfig -DSDKCONFIG_DEFAULTS="sdkconfig.common;sdkconfig.$target;$S/sdkconfig.extra" -DNK_VARIANT_NAME=$name $NK_CMAKE build > $S/build.log 2>&1 || { grep -nE "error|Error" $S/build.log | head -30; tail -5 $S/build.log; exit 1; }
ls -la $S/out/*.bin $S/out/bootloader/bootloader.bin $S/out/partition_table/partition-table.bin | awk '{print $5,$9}'
