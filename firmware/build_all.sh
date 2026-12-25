#!/bin/bash
# Builds all node images.  e_ = ESP32, s_ = ESP32-S3; opt = ESP-NN, skip = ESP-NN with the fast rounding option,
# ref = TFLM reference kernels with double rounding, refs = the same with single rounding.
cd "$(dirname "$0")"; R=$(cd .. && pwd); N=$R/src/esp-nn-1.6.0; mkdir -p $R/flash
./build_fw.sh e_opt esp32 $N && ./collect.sh e_opt
./build_fw.sh s_opt esp32s3 $N && ./collect.sh s_opt
./build_fw.sh s_skip esp32s3 $N CONFIG_NN_SKIP_NUDGE=y && ./collect.sh s_skip
./build_fw.sh e_ref esp32 $N CONFIG_ESP_TFLITE_MICRO_USE_ESP_NN=n && ./collect.sh e_ref
./build_fw.sh s_ref esp32s3 $N CONFIG_ESP_TFLITE_MICRO_USE_ESP_NN=n && ./collect.sh s_ref
NK_CMAKE=-DNK_SINGLE_ROUNDING=1 ./build_fw.sh e_refs esp32 $N CONFIG_ESP_TFLITE_MICRO_USE_ESP_NN=n && ./collect.sh e_refs
NK_CMAKE=-DNK_SINGLE_ROUNDING=1 ./build_fw.sh s_refs esp32s3 $N CONFIG_ESP_TFLITE_MICRO_USE_ESP_NN=n && ./collect.sh s_refs
