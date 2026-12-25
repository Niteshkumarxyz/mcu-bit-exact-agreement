# Licences

## This repository

| What | Licence | Text |
|---|---|---|
| Source code: `core/`, `firmware/`, `host/`, `boards/*.py`, `boards/*.js`, `arm/`, `shim/`, `survey/*.py`, `tests/`, `figures/*.py`, scripts in `data/` | Apache License 2.0 | `LICENSE` |
| Logs, results, figures, tables and texts: `logs/`, `results/`, `figures/*.pdf`, `survey/*.csv`, prepared files in `data/`, `*.md` | Creative Commons Attribution 4.0 International (CC BY 4.0) | `LICENSE-CC-BY-4.0.txt` |

Copyright 2026 Nitesh Kumar, Rituraj Singh, Aman Kumar and Priyadarshni.

## Work of others

This repository holds no source file, network or data set of others. The programs are built with, or read, the projects below. They have to be
obtained from their own addresses, and their own licences hold for them. The versions are in `VERSIONS.md` and `survey/runtimes.csv`.

### Needed to build and run

| Project | Address | Licence |
|---|---|---|
| ESP-IDF | https://github.com/espressif/esp-idf | Apache 2.0 |
| esp-tflite-micro | https://github.com/espressif/esp-tflite-micro | Apache 2.0 |
| ESP-NN | https://github.com/espressif/esp-nn | Apache 2.0 |
| TensorFlow Lite Micro (networks `person` and `mbv2` included) | https://github.com/tensorflow/tflite-micro | Apache 2.0 |
| CMSIS-NN | https://github.com/ARM-software/CMSIS-NN | Apache 2.0 |
| MLPerf Tiny (networks `ic`, `kws`, `vww`, `ad` and `icl`) | https://github.com/mlcommons/tiny | Apache 2.0 |
| EEMBC energyrunner (accuracy sets) | https://github.com/eembc/energyrunner | copyright of EEMBC, see its README |
| ai-edge-litert (LiteRT) | https://github.com/google-ai-edge/LiteRT | Apache 2.0 |
| esptool-js (web page used to flash the boards) | https://github.com/espressif/esptool-js | Apache 2.0 |

### Read for the survey of rounding steps

| Project | Licence |
|---|---|
| gemmlowp, muRISCV-NN, NNoM, PULP-NN, TinyMaix, TVM | Apache 2.0 |
| ESP-DL, TinyEngine, ONNX Runtime | MIT |
| MicroFlow | Apache 2.0 or MIT |
| ExecuTorch, XNNPACK, PyTorch (QNNPACK), embARC MLI | BSD 3-Clause (PyTorch lists further notices in its file) |
| CMix-NN, TOSA specification, Cadence HiFi 4 library | no licence file in the top folder; see the notices in their source files |

### Data sets

CIFAR-10, Speech Commands, COCO and ToyADMOS are not included. The scripts in `data/` fetch them from the addresses of their owners, whose terms hold.
