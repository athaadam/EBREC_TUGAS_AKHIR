# Enhancing Item-level Bundle Representation for Bundle Recommendation

Extension: **Knowledge Distillation + Early Stopping** (PRD Metode, revisi).

## Requirements
* python == 3.7.3 or above
* supported(tested) CUDA versions: 10.2+
* Pytorch == 1.9.0 or above
* tensorboard (TensorBoard logging)
* pytest (test suite)

Verified on this repository with Python 3.14 + PyTorch 2.14.1 (cu126).

## How to run the original baseline (teacher)
```bash
python train.py -g 0 -m EBRec -d iFashion
```

You can specify the gpu id and the used dataset by cmd line arguments, while you can tune the hyper-parameters by revising the config file [config.yaml]. The detailed introduction of the hyper-parameters can be seen in the config file, and you are highly encouraged to read the paper to better understand the effects of some key hyper-parameters.

## Running the KD + Early Stopping experiments

All experiment entry points go through `train.py`. Choose the scenario with
`--scenario` and, for the early-stopping scenarios, the stopping type with
`--es`.

### Step 1 — Train the teacher (S0)
```bash
python train.py -d Youshu --scenario S0 --seed 2022
```
* Writes the checkpoint to `checkpoints/<dataset>/EBRec/model/S0_seed<seed>`.
* Logs (config, per-epoch `log.csv`, `test_metrics.json`) go to
  `logs/<dataset>/S0/seed<seed>/`.
* TensorBoard logs go to `runs/<dataset>/S0/seed<seed>/`:
  ```bash
  tensorboard --logdir runs
  ```

### Step 2 — Export the frozen teacher representations
```bash
python cache_teacher.py -d Youshu -c checkpoints/Youshu/EBRec/model/S0_seed2022
```
* Writes `savamodel/<dataset>/teacher_cache.pt` containing the frozen
  user/bundle representations of both views (item-level `IL_*` and
  bundle-level `BL_*`), plus metadata (dataset, embedding size, source
  checkpoint).
* If `-c` is omitted, the newest teacher checkpoint is auto-discovered.

### Step 3 — Baseline + Early Stopping (S1)
```bash
python train.py -d Youshu --scenario S1 --es ES1 --seed 2022
python train.py -d Youshu --scenario S1 --es ES2 --seed 2022
python train.py -d Youshu --scenario S1 --es ES3 --seed 2022
```
* ES1: Pearson correlation (train/val loss) window `es_window`, threshold
  `es_tau`.
* ES2: representation stability `r_rep` threshold `es_tau_rep`.
* ES3: patience on validation NDCG@20 with minimum improvement `es_delta`.
* Output folders are tagged with the ES type (e.g. `logs/Youshu/S1-ES2/seed2022/`)
  so the three runs never overwrite each other.

### Step 4 — Students with KD only (S2)
```bash
python train.py -d Youshu --scenario S2-CL   --seed 2022
python train.py -d Youshu --scenario S2-LGN  --seed 2022
python train.py -d Youshu --scenario S2-GNN  --seed 2022
```
* `S2-CL`   → Student-CL (LightGCN propagation + contrastive loss)
* `S2-LGN`  → Student-LightGCN (no contrastive loss)
* `S2-GNN`  → Student-GNN (weighted GNN layers + activation)
* Checkpoints: `savamodel/<dataset>/student_<variant>_<scenario>_seed<seed>.pt`

### Step 5 — Students with KD + Early Stopping (S3)
```bash
python train.py -d Youshu --scenario S3-CL  --es ES3 --seed 2022
python train.py -d Youshu --scenario S3-LGN --es ES3 --seed 2022
python train.py -d Youshu --scenario S3-GNN --es ES3 --seed 2022
```
Repeat with `--es ES1` and `--es ES2` to compare the three stopping types.

### Step 6 — Ablation: students without KD (C)
```bash
python train.py -d Youshu --scenario C-CL  --seed 2022
python train.py -d Youshu --scenario C-LGN --seed 2022
python train.py -d Youshu --scenario C-GNN --seed 2022
```

### Datasets
```bash
python train.py -d Youshu  --scenario S0 --seed 2022
python train.py -d iFashion --scenario S0 --seed 2022
python train.py -d NetEase  --scenario S0 --seed 2022
```

### CLI summary
| Argument | Values | Notes |
| --- | --- | --- |
| `-d/--dataset` | `Youshu`, `iFashion`, `NetEase` | dataset name (folder under `datasets/`) |
| `-g/--gpu` | `0`, `1`, ... | CUDA device id |
| `-m/--model` | `EBRec` | model name (teacher baseline) |
| `--scenario` | `S0`, `S1`, `S2-{CL,LGN,GNN}`, `S3-{CL,LGN,GNN}`, `C-{CL,LGN,GNN}` | experiment type |
| `--es` | `none`, `ES1`, `ES2`, `ES3` | early stopping type (used by `S1`/`S3`) |
| `--seed` | any int | random seed (minimum 3 seeds per configuration) |
| `--epochs` | any int | override `Emax` (default 100) |

## Configuration (shared blocks in `config.yaml`)
The top-level blocks below are merged into each dataset configuration by
`get_dataset_conf()` in `train.py`:

* `runtime:` — `num_workers` (DataLoader workers; `0` avoids Windows spawn overhead).
* `student:` — `student_variant`, `student_embedding_size`, `student_num_layers`,
  `gnn_type`, `gnn_activation`, `student_lambda_cl`.
* `kd:` — `teacher_cache`, `kd_alpha` (w of L_feat), `kd_beta` (w of L_rel),
  `kd_rho` (temperature of L_rel), `kd_m` (subset size), `kd_use_feat`,
  `kd_use_rel`, `kd_rel_entity` (`both`/`user`/`bundle`).
* `early_stopping:` — `es_type`, `es_window`, `es_tau`, `es_tau_rep`,
  `es_delta`, `es_patience`.

## Outputs per run
```
logs/<dataset>/<scenario-tag>/seed<n>/
├── config.json          # full resolved configuration
├── log.csv              # per-epoch loss, r, r_rep, val metrics, time, memory
└── test_metrics.json    # best-epoch test Recall/NDCG@20/@40 + efficiency summary
runs/<dataset>/<scenario-tag>/seed<n>/   # TensorBoard event files
```
`scenario-tag` is `<scenario>` when `es_type=none`, otherwise
`<scenario>-<es_type>` (e.g. `S1-ES2`).

`test_metrics.json` also reports the profiling summary:
`avg_epoch_time_s` (warm-up epoch excluded), `total_train_time_s`,
`total_eval_time_s`, `epochs_timed`, `peak_memory_gb`, and `num_params`.

## Tests
```bash
python -m pytest tests/ -v
```
Covers: baseline EBRec, teacher cache, all three student variants,
projection layer, distillation losses (L_feat/L_rel, toggles, subset cap),
the three early stopping criteria, metrics, profiler, and an end-to-end
KD + ES integration test on a tiny synthetic dataset.
