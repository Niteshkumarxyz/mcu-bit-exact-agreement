# Versions

## Sources

| Source | Version | Commit |
|---|---|---|
| ESP-IDF | v6.0.3 | 76f5dedd9950a3012fee8fb7d5586df21fc67802 |
| esp-tflite-micro (TFLM for Espressif chips) | 1.4.4 | 131773e66a9860ae88a32bde952676af4615f338 |
| ESP-NN | 1.6.0 | 9f16d67ff3fd238976f39904f8afcd8f6a1f43f6 |
| CMSIS-NN | 8.1.0 | 1b0d67766d33a6de80306fce5641c7889eae1c25 |
| tflite-micro | main, 17 December 2026 | 0afb6241d6e1e08e2f09efc4db2ba9eda538794c |
| MLPerf Tiny (mlcommons/tiny) | main, 13 July 2026 | 4addd0fa08d216e20637637874e084895f289da4 |
| EEMBC energyrunner | main | cf7c2f2634608a7c0ea7458ab7cb3379f2863424 |

## Tools

Xtensa GCC esp-15.2.0_20251204, GCC 13.3.0 (x86-64), Arm GNU toolchain 13.2.1, QEMU 8.2.2, Python 3.13 with numpy 2.5.3, matplotlib 3.11.2 and ai-edge-litert 2.5.0.

## Networks (SHA-256)

| File in `models/` | SHA-256 |
|---|---|
| ad.tflite | 87cf24194ef93d1d9b11a591d805526b98008e351655d29883c825c9c106ba24 |
| ic.tflite | 3c002613d1b2475eb51dd78dfb85a546c8ae658dee71cf6ade43b022fe205415 |
| kws.tflite | aeea436800704fce17b17292e4412630ad856e9d777c044c64ef748a880bd0ae |
| vww.tflite | 597a384c8c2c8a1276f04702f25013b7838f2f814f1ca7c174d295b73e3d6b7b |
| icl.tflite | dc27dcd823f5665533352f7da516b0c9bc6f089914b8283782e55961b3423fcf |
| person.tflite | 808cfdfc0cf3a6fa6f6fa26bfa379ea97c16d5db7334637766e39c3408502e9d |
| mbv2.tflite | 2778683128d56fe4a3da6b8cdbbb00ec12663553f30a9b4fe927747ba637bb2f |

`icl`: `pretrainedResnet_large_int8.tflite` of MLPerf Tiny.  `person`: `tensorflow/lite/micro/models/person_detect.tflite` of tflite-micro.  `mbv2`: `third_party/xtensa/examples/pytorch_to_tflite/mobilenet_v2_quantized_1x3x224x224.tflite` of tflite-micro.

## Images flashed to the boards (SHA-256)

| File | What it is | SHA-256 |
|---|---|---|
| e_opt.bin | ESP32, ESP-NN (campaign A) | 455ef2de9747f4443a9d4535ceeaba40118f5dbaf0770cd62f24ead86f5749cb |
| s_opt.bin | ESP32-S3, ESP-NN (campaign A) | 633640f3c6d7c6d2708947248ce470ade81fa7cb31e495d2070da1d00c865847 |
| s_skip.bin | ESP32-S3, ESP-NN with the fast rounding option | 325a2d9624fab3a6348c38c6072cecb8eab805f6149a4f4e1df27919dfc1ff17 |
| e_ref.bin | ESP32, TFLM reference kernels, double rounding | 3e5535cb9e7a08084ac6fa2305f094f787275a2ef4e9657d1e81b187cb582ed8 |
| s_ref.bin | ESP32-S3, TFLM reference kernels, double rounding | af040552138de55c7220bbc1ee0b90ff731bad007776c1991b5d995158dbc055 |
| e_refs.bin | ESP32, TFLM reference kernels, single rounding | e73503cf5ed0a043a21c486c789374fafb2c5911b2454d80c656a7f2e63872fa |
| s_refs.bin | ESP32-S3, TFLM reference kernels, single rounding | ce6c17ecea0c19dcdd1c17b92e7cc445a5fd544f6451b36b588bd3cb1598b321 |
| boot_e.bin | boot loader, ESP32 | 96f64d3e1e9f51ea6a79b51d1c22176b6cf8b1a4ce00623e013146b59564dd47 |
| boot_s.bin | boot loader, ESP32-S3 | cce29f720a1331f82273eeeee207ebd85a623ef0c48138ccd35b5f1eb7a3bf11 |
| table.bin | partition table | c5c667cb1b27ed3c7725fab4a5c25a3d2a8e6db374745f1ff22dccf374be2f35 |
| bench.bin | models and stored inputs | 4cc74b6c1f0193360b87c054ad27a3b8378613026aed7e128caac9bb5ae38485 |
| expect.bin | expected digests, used by the web page that sent the commands | e6e4e789d83c1c3c66ae0cca4cd5c3a25c4853bf7744517c35ea1049d896e431 |

Second version of the program (campaigns D, E and P; logs `D`, `E0`, `E1` and `P`):

| File | What it is | SHA-256 |
|---|---|---|
| e_opt.bin | ESP32, ESP-NN (E0, E1 with the radio off) | ad4ccb6da2533b84f4739e56465861c725788308a60cbeb9051eb7bd07e5bce6 |
| e_nb.bin | the same without brown-out resets, because the radio of a board that is supplied through a wire draws high peaks (D, and the runs of E1 with the radio on) | cfc478045a97634ca8c98e1e3ea8ee53201ff35b6ad97c83f8eefae32fe46405 |
| s_opt.bin | ESP32-S3, ESP-NN (E1, D) | 4fc65beb51ef82b3dea22f1d3bb04237ae18530d2d0a32ccbc568acab66a37ba |
| e_refs.bin | ESP32, TFLM reference kernels, single rounding (P) | 3391443ef59bf81b194b904a81eeea0ca9416bdeff06a2096152be32ef4f9e30 |
| s_refs.bin | ESP32-S3, TFLM reference kernels, single rounding (P) | ad9ebf117ddcb63fbc22432670133a32eb89e8ba289ad261a93fd400aeb92dc2 |
| probe.bin | constructed probes, written at 0x3D5000 | c2e91e403fc42f7d594bddf22c284d5cefe69e1435764a249a766062b75e8d21 |

In E0 the ESP32-S3 still ran an earlier build of the same program that lacks the command `VTO` and the voltage range in the line `J`.

A new build gives other hashes, because ESP-IDF writes the time of the build into the image.  The boards print the hash of their program in the line that starts with `I variant=`.

## Boards

ESP32-D0WD-V3 (revision 3.1) and ESP32-S3 (revision 0.2), both at 240 MHz.

## Runtimes of the survey

Commit, date, file and line of all entries: `survey/runtimes.csv`.  Routines that were cut out and compiled: `survey/survey_results.csv`.
