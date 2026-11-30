# BIOMASS SLURM jobs: shards at several scales -> train -> eval

**Status: not yet run on a cluster.** Written and syntax-checked (`bash -n`); the `--factors`
flag was exercised on a synthetic tile and the 22 unit tests pass. The first submission on a
real allocation is the real test, so start with the smoke test below.

## Scale factors

`--factors` on `bio_build_shard_frangi.py` is the set of `ridge_downscale_factor`s whose
Frangi responses are averaged into one soft label. The factor slides the ridge-**width**
band (5 m native): f4 = 40-200 m, f2 = 20-100 m, f1 = 10-50 m. Each set is therefore a
*different label*, not a refinement. Default stays `4,2,1`. Cost is linear in the number of
factors. The shard records its factors in `ridge_factors`; the file name carries them
(`train_biomass_frangi_f4_2_1.npz`; factors sorted descending, so `1,2,4` == `4,2,1`).

## Jobs

| file | what | resources |
|---|---|---|
| `setup_env.slurm` | conda env + `pip install -e .`, once per machine | CPU |
| `build_shard.slurm` | one shard per scale set (job array) + label check | CPU, 16c / 96G |
| `train.slurm` | train + val-control eval + figures for one shard | 1 GPU |
| `eval.slurm` | score any checkpoint on any shard (cross-scale test) | 1 GPU |
| `submit_sweep.sh` | chains build[i] -> train[i] with `afterok` | - |
| `common.sh` | sourced by all of the above; env vars, conda, CUDA check | - |

## Quick start

```bash
cd <repo>                                  # jobs write logs/ relative to the submit dir
sbatch scripts/biomass/slurm/setup_env.slurm

# smoke test: 50 tiles, one scale. Do this before anything big.
MAX_TILES=50 SCALES="4" sbatch --array=0 scripts/biomass/slurm/build_shard.slurm

# the real sweep: one build + one train per scale set
SCALES="4 2 1 4,2,1" scripts/biomass/slurm/submit_sweep.sh
SCALES="4 2 1 8 4,2,1 8,4,2,1" scripts/biomass/slurm/submit_sweep.sh   # more scales

# test a checkpoint on another scale's shard
CKPT=models/runs/bio_unet_f4/unet_best.safetensors \
SHARD=data/train_biomass_frangi_f2.npz SUBSET=all sbatch scripts/biomass/slurm/eval.slurm
```

To add a scale, add a token to `SCALES`; the array width is derived from it. Each token is a
comma list; space separates sets.

## What you must modify for your cluster

Nothing in the repo is edited for the common case. Everything site-specific is one of these,
in order of how likely you are to need it:

**1. Scheduler options (partition, account, GPU type).** Deliberately *not* in the `#SBATCH`
headers. Set them in the shell you submit from; sbatch reads them natively:

```bash
export SBATCH_PARTITION=gpu SBATCH_ACCOUNT=myproject      # or: sbatch -p gpu -A myproject ...
```

`site.env` cannot set these: it is sourced *inside* the job, after the allocation is made.

**2. The `--gres` line (GPU request).** `train.slurm` and `eval.slurm` ask for
`#SBATCH --gres=gpu:1`. Some sites need a type (`gpu:a100:1`) or use `--gpus=1`. Edit that
line in both files if `sbatch` rejects it.

**3. Resource limits, if your partition is smaller.** Edit the `#SBATCH` headers:

| file | `--cpus-per-task` | `--mem` | `--time` | why this size |
|---|---|---|---|---|
| `build_shard.slurm` | 16 | 96G | 24:00:00 | Frangi is CPU-bound (~12 s per gate-passed tile at 3 factors, single-threaded); the shard holds a float16 4-pol stack (~10 GB at ~4800 tiles) plus targets. 64G is the floor for the full tile set. More factors = more time |
| `train.slurm` | 8 | 64G | 12:00:00 | 50 epochs; loads the whole shard |
| `eval.slurm` | 4 | 48G | 02:00:00 | |
| `setup_env.slurm` | 4 | 16G | 01:00:00 | |

The time and memory values are estimates, not measurements on a cluster.

**4. Paths and env name, via environment variables** (put them in `slurm/site.env`, which
`common.sh` sources automatically, or export them before `sbatch`):

| variable | default | meaning |
|---|---|---|
| `CREVASSE_ENV` | `crevasse` | conda env name |
| `CONDA_SH` | auto-detected | path to `conda.sh` if `conda` is not on PATH in batch jobs |
| `DATA_DIR` | `<repo>/data` | where shards are written and read |
| `GRANULE_BASE` | `$DATA_DIR/biomass` | directory holding the BIOMASS granule directories |
| `FEATURES` | `$DATA_DIR/bio_tile_features_t512.npz` | tile feature table the builder reads |
| `MODEL_DIR` | `<repo>/models/runs` | checkpoints go to `$MODEL_DIR/bio_unet_<scale tag>/` |
| `LOG_DIR` | `<repo>/logs` | |
| `ENV_FILE` | `environment.yml` | which env file `setup_env.slurm` builds. For a GPU node you may need a CUDA build of torch: edit the file or install torch yourself afterwards |

**5. Job knobs, per submission** (env vars, no file edits): `SCALES`, `MAX_TILES`,
`OVERWRITE=1` (replace an existing shard), `EPOCHS` (50), `BATCH` (8), `CHANNELS`
(`HH,HV,VH,VV`), `OUT_DIR`, `SHARD`/`SHARDS` (train/eval a specific shard instead of deriving
one from `SCALES`), and `TRAIN_ARGS` for any extra trainer flag, e.g.
`TRAIN_ARGS="--aux-noise-branch --noise-weight 0.02"`.

The training recipe itself (82 km blocks / 41 km buffer, lr 1e-4, base channels 64,
consistency weight 0.1) is hard-coded in `train.slurm`, matching `run_train.sh`. Edit the file
to change it.

## Inputs you must already have

The jobs do not create these (see the top-level README, "Building the training data"):

- the **granule directories** under `$GRANULE_BASE` (`*_{HH,HV,VH,VV}_intensity.tif` each);
- the **tile feature table** at `$FEATURES`, built by `bio_tile_features.py`/`bio_tile_cache.py`
  and carrying the AlphaEarth comparison columns;
- the default **RF gate bundle** in `models/biomass/gate/` (the shard builder runs it first).

## Things to know

- `train`/`eval` **abort if CUDA is unavailable** (exit 3) rather than silently training on
  CPU for 50x longer.
- `build_shard` **refuses to overwrite** an existing shard (`OVERWRITE=1` to replace).
- The scripts locate themselves through `scontrol show job` because sbatch runs a copy from
  the spool directory. That fallback is untested here; if `common.sh` is not found on your
  cluster, that line is the first suspect.
- **Comparing scales:** the val split depends only on tile positions (`x_m`, `y_m`) and the
  seed, so shards built from the same `--features` and the same tile set share one split (not
  with `MAX_TILES`, which subsamples). IoU tracks `orient_conc` (r = +0.84), so do not rank
  scales on headline IoU alone: stratify, and prefer the cross-scale `eval.slurm` run.
- The older `scripts/biomass/run_*.sh` still point at pre-merge `src/bio_*.py` paths and a
  `unet_best.pth` checkpoint; they are not touched by this directory.
