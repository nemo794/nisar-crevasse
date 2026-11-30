# NISAR SLURM jobs: soft labels at several scales -> shard -> train -> eval

**Status: not yet run on a cluster.** Written and `bash -n` checked; the label generator
behind `build_labels.slurm` was tested on 3 real 025_019 tiles (see "Scale sets" below). The
shard -> train -> eval chain has only been import-checked.

## Scale sets

`build_crevasse_labels.py --ridge-factors` takes any integers >= 1; the **first is the primary
scale** (the RF/orientation gating, `n_lines` and `orient_conc` all come from it).

- **One factor** (`4`): the calibrated target `soft x rect(orient_agree, 0.7)`.
- **Several** (`4,2,1`): mean of `soft()` over scales, **no orientation factor**. The script
  sets `--no-orient-rect` for you, because `RECT_T` was fitted to f4 only. The cost is far
  more labelled area: 3 real tiles gave 0.74% mean coverage for `4` and 10.75% for `4,2,1`.
- **Large factors:** on a 512 px tile f8 leaves a 64 px image and found **no ridges at all**
  (0 components vs 4 at f4). A set whose *first* factor is 8 keeps 0 tiles and writes no
  file. Put a smaller factor first (`4,8`). Whether f8 adds anything as a secondary scale is
  untested.

Output names encode the rule, so scale sets cannot collide: labels
`$DATA_DIR/crevasse_labels/<tag>/crevasse_labels_<granule>_..._f421_..._meansoft.npz`, shards
`$DATA_DIR/train_<granule id>_<tag>.npz` with `<tag>` like `f4_2_1`. Order is kept, so
`4,2` and `2,4` are different labels.

## Jobs

| file | what | resources |
|---|---|---|
| `setup_env.slurm` | conda env + `pip install -e .`, once per machine | CPU |
| `build_labels.slurm` | per scale set (job array): label generation -> `build_shard` -> `check_labels` | CPU, 16c / 64G |
| `train.slurm` | train + val-control eval + figures for one shard | 1 GPU |
| `eval.slurm` | score any checkpoint on any shard | 1 GPU |
| `submit_sweep.sh` | chains build_labels[i] -> train[i] with `afterok` | - |
| `common.sh` | sourced by all of the above | - |

## Quick start

```bash
cd <repo>
sbatch scripts/nisar/slurm/setup_env.slurm

G=/path/to/NISAR_L2_PR_GSLC_025_019_..._frequencyA_HH_amplitude.tif

# smoke test: 20 tiles, one scale set
GRANULE=$G MAX_TILES=20 SCALES="4" sbatch --array=0 scripts/nisar/slurm/build_labels.slurm

# the sweep: build + train per scale set
GRANULE=$G GID=025_019 SCALES="4 4,2,1 4,2" scripts/nisar/slurm/submit_sweep.sh

# evaluate on the second acquisition (never trained on)
CKPT=models/runs/nisar_unet_025_019_f4/unet_best.safetensors \
SHARD=data/train_025_091_f4.npz SUBSET=all sbatch scripts/nisar/slurm/eval.slurm
```

## What you must modify for your cluster

**1. Scheduler options (partition, account).** Not in the `#SBATCH` headers. Set them in the
submitting shell: `export SBATCH_PARTITION=gpu SBATCH_ACCOUNT=myproject` (or `sbatch -p -A`).
`site.env` cannot do this; it is sourced inside the job.

**2. The `--gres` line.** `train.slurm`/`eval.slurm` request `#SBATCH --gres=gpu:1`. Edit it if
your site needs a GPU type or `--gpus=1`.

**3. Resource limits**, in the `#SBATCH` headers if your partition is smaller:

| file | `--cpus-per-task` | `--mem` | `--time` | notes |
|---|---|---|---|---|
| `build_labels.slurm` | 16 | 64G | 24:00:00 | full-granule label run is CPU-bound and scales with tiles x factors; a granule has ~15,750 candidate tiles, ~9,300 with data. Estimate, not measured |
| `train.slurm` | 8 | 64G | 12:00:00 | |
| `eval.slurm` | 4 | 48G | 02:00:00 | |
| `setup_env.slurm` | 4 | 16G | 01:00:00 | |

**4. Paths, via environment variables** (`slurm/site.env` is sourced automatically, or export
before `sbatch`):

| variable | default | meaning |
|---|---|---|
| `GRANULE` | **required** for labels | the GSLC `frequencyA` HH amplitude `.tif`, filename kept as-is (the granule id is parsed from it) |
| `GID` | **required** for `train`/`submit_sweep` with `SCALES` | granule id, e.g. `025_019`, to find the shard `build_labels` wrote |
| `CREVASSE_ENV` | `crevasse` | conda env |
| `CONDA_SH` | auto | path to `conda.sh` |
| `DATA_DIR` | `<repo>/data` | labels and shards |
| `GATE_MODEL` | `models/nisar/gate/gate_5m_freqA_2gran.joblib` | RF gate (P >= 0.65 before Frangi). 512 px tiles only |
| `MODEL_DIR` | `<repo>/models/runs` | checkpoints |
| `CONTEXT_NPZ` | unset | if set, `train.slurm` uses the grounded-ice block split (`--split-mode blocks --block-tiles 3 --split-buffer-tiles 1 --min-grounded 0.5`); otherwise `SPLIT_MODE` (default `spatial`), which is the split known to put ~69% of validation on floating ice |

**5. Per-submission knobs:** `SCALES`, `MAX_TILES`, `OVERWRITE=1`, `EPOCHS` (50), `BATCH` (8),
`SPLIT_MODE`, `SHARD`/`SHARDS`, `OUT_DIR`, `TRAIN_ARGS`.

## Inputs you must already have

- the granule `.tif` (`docs/nisar/DATA.md` for the exact products);
- for the grounded split: the per-granule context sidecar `context_<granule>_t512.npz`
  (`docs/nisar/UNET_PIPELINE.md`, stage 6b), required by `--context-npz`;
- the RF gate bundle shipped in `models/nisar/gate/`.

## Things to know

- `train`/`eval` **abort if CUDA is unavailable** (exit 3).
- `build_labels` refuses to overwrite an existing shard (`OVERWRITE=1`).
- The default `SPLIT_MODE=spatial` is the older band split; use `CONTEXT_NPZ` for the grounded
  block split the docs recommend.
- Same `scontrol show job` self-location caveat as the BIOMASS jobs, untested here.
- Do not rank scale sets on headline IoU alone (it tracks `orient_conc`, r = +0.84).
