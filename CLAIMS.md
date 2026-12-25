# Where the numbers of the paper come from

Every row names the script that prints the number and the file that holds it.  `H` marks host experiments, `B` board logs, `S` source code of others, `P` projections.

| Statement in the paper | Kind | Script | Result file |
|---|---|---|---|
| Rules D, S, U and T, their offsets, difference of exactly one step (Prop. 1); rates of all six pairs with random accumulators | H | `host/h05_partition.py` | `results/partition.json` |
| Class of each kernel library (Table 2) | H, B | `host/h02_agreement.py`, `host/h04_litert.py`, `arm/check_arm.py`, `boards/b07_mixed_boards.py` | `results/agreement_*.npz`, `litert_rules.json`, `board_mixed.json` |
| Rounding step of 21 projects (Table 3) | S | `survey/make_table.py`, `survey/run_survey.py` | `survey/runtimes.csv`, `survey/survey_results.csv` |
| XNNPACK: 1,510 of 1,113,092 steps at another accumulator, 46 of 58 operators, at most two units; 3 of 7.8 million values | H | `host/h11_float_scale.py` | `results/float_scale.json` |
| Digest functions: cycles per byte and undetected changes (Table 4) | B, H | `boards/b01_boards_alone_and_link.py`, `tests/` | `results/board_cycles.json` |
| Boards: time per inference (Table 5) | B | `boards/b01_boards_alone_and_link.py` | `results/board_times.json` |
| Networks, equal digests, differing values, accuracy (Table 6); observed against predicted (Fig. 2b) | H | `host/h02_agreement.py`, `host/h03_law_and_mixed_splits.py` | `results/agreement_*.npz`, `splits_*.npz` |
| Larger networks (Table 7) | H | `host/h12_larger_networks.py` | `results/larger_networks.json` |
| Channel with one accumulator for 2,304 values; ratio 1.02 without such channels | H | `host/h13_constant_channels.py` | `results/constant_channels.json` |
| Outputs of neither class in mixed splits (Fig. 3), changed labels | H | `host/h03_law_and_mixed_splits.py` | `results/splits_*.npz` |
| Partition inside operators (Table 8) | H, B | `host/h05_partition.py`, `host/h06_row_slices.py`, `boards/b04_rows.py` | `results/partition.json`, `row_slices.json` |
| Split and pipeline times (Fig. 4), link model | B | `boards/b02_split.py`, `boards/b03_pipeline.py` | `results/board_split.json`, `board_pipe.json`, `board_link.json` |
| Replication: overhead, 5,120 bit flips, recovery (Table 9, Fig. 5), run of 22,000 inferences | B | `boards/b05_replication.py`, `boards/b06_faults.py` | `results/board_replication.json`, `board_faults_*.npy` |
| Seven kinds of faults, 7,000 in all (Section 7.8) | B | `boards/b11_fault_kinds.py` | `results/board_fault_kinds.json` |
| Frame loss and wired link (Section 7.8) | B | `boards/b12_loss_and_wire.py` | `results/board_loss_wire.json` |
| Energy (Table 10), idle power, current traces (Fig. 6) | B | `boards/b10_power.py` | `results/board_power.json`, `logs/E0.log.gz`, `logs/E1.log.gz` |
| Tolerance against digests (Fig. 7), flipped weights | H | `host/h07_faults.py` | `results/faults_*.npy`, `weight_faults_*.npy` |
| Stored inputs for admission (Table 11) | H | `host/h08_admission.py` | `results/admission.json` |
| Constructed probes: 348 cases, 250 exposed, distances at most 0.043 | H | `host/h09_probes.py` | `results/probes.json`, `data/probes.npz` |
| Probes on whole builds (host, LiteRT, emulated Arm) | H | `host/h10_probe_runtimes.py` | `results/probe_runtimes.json` |
| Probes on the boards | B | `boards/b13_probes_and_twice.py` | `results/board_probes.json` |
| Mixed boards (Table 12) | B | `boards/b07_mixed_boards.py` | `results/board_mixed.json` |
| Pipelines of up to eight boards (Fig. 8) | P | `boards/b08_projection.py` | `results/projection.json` |
| Numbers of inferences and faults in the abstract | B | `boards/b09_totals.py` | `results/totals.json` |
| Outputs of the second program version equal class D | B | `boards/b14_output_digests.py` | `results/board_output_digests.json` |

Statements about the work of others carry a reference in the paper.  For five of them only the abstract was accessible to us: SwarmInfer (Myroshnyk and Biriukov), Gava et al., Abich et al., the preprint of Nguyen Tien, and McFearin and Matula.  The paper uses nothing from them that is not in the abstract or the title.
