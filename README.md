# Bit-exact agreement of int8 inference on heterogeneous microcontrollers: code, logs and results

This package belongs to the paper "Bit-exact agreement in split and replicated 8-bit neural network inference on heterogeneous
microcontrollers" (Nitesh Kumar, Rituraj Singh, Aman Kumar, Priyadarshni). It holds everything that is needed to check the numbers in the paper
against the raw logs, and to repeat the experiments.

Repository: https://github.com/Niteshkumarxyz/mcu-bit-exact-agreement. The paper refers to release v1.0.0.

## Contents

| Folder | What it holds |
|---|---|
| `core/` | The engine around TensorFlow Lite Micro (`nk_core`), its host interface, the partition kernels (`part.c`) and the rounding rules U and T (`rules_common.cc`) |
| `firmware/` | The node program for ESP32 and ESP32-S3 (ESP-IDF v6.0.3) and its build scripts. `main/` is the second version (logs D, E and P), `version1/` holds the sources of the first one (logs A and B) |
| `host/` | Host experiments: `h01` operators and shifts, `h02` agreement, `h03` rounding law and mixed splits, `h04` LiteRT, `h05` partition, `h06` row slices, `h07` faults, `h08` admission with stored inputs, `h09` to `h11` constructed probes and the single-precision rule of XNNPACK, `h12` and `h13` larger networks and channels with constant accumulators; `probe.py` builds the probes |
| `survey/` | The rounding step of 21 projects: commit, file and line, and the test of the routines that could be cut out |
| `shim/` | Two small headers that let the ESP-NN kernels compile on a PC |
| `arm/` | The same engine for Cortex-M3, M4, M7 and M55 under QEMU, with the recorded output and `check_arm.py`, which compares it with classes D and S |
| `boards/` | `campaign.js` and `campaign2.js`, the lists of all commands sent to the boards, and one script per result (`b01` to `b14`) |
| `logs/` | Raw lines of both boards, compressed. Every line ends with the CRC-32 that the board computed |
| `data/` | Scripts that fetch and prepare the inputs, the digests expected for the stored inputs, tensor sizes |
| `results/` | Output of the scripts, as used for the tables and figures |
| `figures/` | One script that draws Figures 1 to 8, and the figures |
| `tests/` | Collision test of the digest functions |

The networks and data sets are not included, because they belong to others. The scripts in `data/` fetch them.

## Check the numbers from the logs (minutes, no hardware)

Python 3.10 or later with numpy and matplotlib:

    for s in boards/b*_*.py; do python3 $s; done
    python3 figures/figures.py

`b06` also repeats the injected faults on the host if the host libraries have been built, and `b07` needs these libraries and the stored inputs that `data/make_bench.py` writes; its results are in `results/board_mixed.json`. `b14` needs the library `cmsis_d` and the stored inputs as well. `CLAIMS.md` lists for every number of the paper the script and the file it comes from.

## Repeat the host experiments (about 30 minutes on two cores)

1. Put the sources into `src/`, at these versions:

| Folder | Source | Version |
|---|---|---|
| `src/esp-tflm` | github.com/espressif/esp-tflite-micro | v1.4.4 |
| `src/esp-nn-1.6.0` | github.com/espressif/esp-nn | 1.6.0, commit 9f16d67 |
| `src/cmsis-nn` | github.com/ARM-software/CMSIS-NN | v8.1.0, commit 1b0d6776 |
| `src/tflm` | github.com/tensorflow/tflite-micro | commit 0afb6241 (17 December 2026) |
| `src/mltiny` | github.com/mlcommons/tiny | commit 4addd0f |
| `src/er` | github.com/eembc/energyrunner | commit cf7c2f2 |
| `src/esp-idf` | github.com/espressif/esp-idf | v6.0.3 |

2. Copy the four int8 models of MLPerf Tiny from `src/mltiny/benchmark/training/*/trained_models` to `models/` as `ic.tflite`, `kws.tflite`, `vww.tflite` and `ad.tflite`
   (SHA-256 sums in `VERSIONS.md`).
3. In `data/`: save the binary version of CIFAR-10 as `cifar10.bin.tgz`, then run `get_ic_kws.py`, `get_vww.py`, `get_ad.py` and `make_bench.py`.
4. Build and run:

    python3 host/build_host.py ref_d ref_s ref_u ref_t espnn_ansi espnn_opt espnn_skip cmsis_d cmsis_s
    gcc -O3 -march=native -shared -fPIC -o build/libpart.so core/part.c -lm
    for s in host/h0*.py host/h10*.py host/h11*.py; do python3 $s; done

   For the larger networks copy `icl.tflite`, `person.tflite` and `mbv2.tflite` to `models/` (origin in `VERSIONS.md`), then:

    python3 data/get_more.py
    python3 host/build_host.py ref_d ref_s ref_u ref_t espnn_opt cmsis_d cmsis_s --more
    python3 host/h12_larger_networks.py; python3 host/h13_constant_channels.py

`h04` needs the Python package ai-edge-litert 2.5.0. `h07` and `h08` need `results/` from `boards/b01`.

## Repeat the board experiments

1. `python3 firmware/make_expect.py` and `firmware/build_all.sh`. The images go to `flash/`.
2. Flash each board: bootloader (`boot_e.bin` at 0x1000 for the ESP32, `boot_s.bin` at 0x0 for the ESP32-S3), `table.bin` at 0x8000, the application at 0x10000, `bench.bin` at 0x120000 and, for the second version, `probe.bin` (from `firmware/make_probes.py`) at 0x3D5000.
3. Open both serial ports at 921,600 baud. A command is one line, `<tag> COMMAND arguments`; the answer ends with `#E <tag>`. One board gets `SERVE`, the other one drives the pair.
   `campaign.js` lists all commands in order (`campaignA`, then `campaignB` with the image `s_skip` and `campaignC` with `s_refs` on the ESP32-S3); we sent them from a web page over Web Serial, any serial terminal works too.
4. The second version is driven by `campaign2.js`: `NK.energy(0)` and `NK.energy(1)` for the power, `NK.campaignD()` for probes, faults, frame loss and the wire, `NK.probesS()` for the probes on class S.
   Wires: ESP32 GPIO16 to S3 GPIO17, ESP32 GPIO17 to S3 GPIO16, GND to GND; INA219 with SDA on GPIO4 and SCL on GPIO5 of both boards, VCC, VIN+ on 3V3 of the ESP32, VIN- on 3V3 of the ESP32-S3.
   Only one USB cable may be plugged in while VIN- is connected.

Commands and output lines are described in the comments of `firmware/main/main.cc`.

## Names

Class D: double rounding. S: single rounding. U and T: the two further rules of the paper. `ic`, `kws`, `vww` and `ad` are image classification, keyword spotting, visual wake words and
anomaly detection. In the logs, model numbers 0 to 3 stand for these four, `A...` runs have kernels of class D on both boards, and `B...` runs have other kernels: `s_skip` and `s_refs` on the ESP32-S3 next to an unchanged ESP32, and `s_ref`, `e_ref` and `e_refs` on one board alone
(`s_` ESP32-S3, `e_` ESP32, `ref` double rounding, `refs` single rounding). In `B_s_refs`, a first list was stopped by hand because the reference kernels are slow; it is marked in the log and not used.

## How to cite

N. Kumar, R. Singh, A. Kumar, Priyadarshni, Bit-exact agreement of int8 inference on heterogeneous microcontrollers: code, logs and results, version 1.0.0, GitHub, 2026,
https://github.com/Niteshkumarxyz/mcu-bit-exact-agreement. If you use the method, please cite the paper as well.

## Licence

Code: Apache License 2.0 (`LICENSE`). Logs, results, figures and texts: CC BY 4.0 (`LICENSE-CC-BY-4.0.txt`). Licences of the projects and data sets of others that are used
here: `THIRD_PARTY_LICENSES.md`.

An AI tool helped to write the programs and to operate the boards.
