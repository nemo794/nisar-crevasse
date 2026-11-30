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
| `aoi.slurm` | **stage -1**: mosaic `AOI_DIR`'s Earth Engine tiles into one VRT (validates the grid) | CPU, 1c / 8G |
| `features.slurm` | **stage 0**: per-tile feature table over every granule dir under `GRANULE_BASE` | CPU, 4c / 48G |
| `build_shard.slurm` | one shard per scale set (job array) + label check | CPU, 16c / 96G |
| `train.slurm` | train + val-control eval + figures for one shard | 1 GPU |
| `eval.slurm` | score any checkpoint on any shard (cross-scale test) | 1 GPU |
| `gate.slurm` | **stage 1**: train the RF gate from the labelled table -> `$GATE_OUT` | CPU, 8c / 32G |
| `submit_full.sh` | **everything**: aoi -> features -> gate -> build[i] -> train[i] | - |
| `submit_pipeline.sh` | features -> build[i] -> train[i] (no AOI/gate stage) | - |
| `check_shard.slurm` | acceptance test on a shard, holding a GPU (partition/driver/torch check) | GPU |
| `diagnose_psf.slurm` | do a checkpoint's false positives cluster on the PSF axis (~50/140 deg)? | GPU |
| `submit_sweep.sh` | build[i] -> train[i] only (table already exists) | - |
| `common.sh` | sourced by all of the above; env vars, conda, CUDA check | - |

## Run order

Two inputs: **a directory of Earth Engine / AlphaEarth label tiles (`AOI_DIR`)** and **a
directory of granules (`GRANULE_BASE`)**. `submit_full.sh` runs everything:

```
setup_env  (once per machine)
   |
aoi        (AOI_DIR/*.tif -> one mosaic VRT; refuses anything off the BIOMASS grid)
   |
features   (every granule dir under GRANULE_BASE -> $FEATURES, labelled from the AOI)
   |
gate       (train the RF gate on those labels -> $GATE_OUT; never the shipped bundle)
   |
build_shard[i]   one array task per scale set; the gate you just trained filters tiles
   |             BEFORE Frangi, then the soft labels are made at that scale set
train[i]         after build_shard[i] only; train -> val-control eval -> figures
   |
check_shard      optional, by hand: acceptance test + GPU check on any shard
eval             separate, by hand: any checkpoint on any shard (checkpoint STEM, no extension)
diagnose_psf     separate, by hand
```

The shard builder takes its granule list **from the feature table, not from the directory**,
and its pre-Frangi gate from the bundle `gate` wrote. So a different AOI gives a different
gate and therefore different soft-label shards. `submit_full.sh` handles the ordering.

## Quick start

```bash
cd <repo>
sbatch scripts/biomass/slurm/setup_env.slurm

# THE WHOLE THING. New table/gate names keep the old six-granule ones untouched.
AOI_DIR=/path/to/earth_engine_export  GRANULE_BASE=/path/to/granules \
FEATURES=data/bio_tile_features_t512_all.npz  GATE_OUT=models/runs/bio_gate_all.joblib \
SCALES="4 2 1 4,2,1" scripts/biomass/slurm/submit_full.sh

# skip stages that already have their output
SKIP_AOI=1 SKIP_FEATURES=1 SKIP_GATE=1 SCALES="4 4,2,1" scripts/biomass/slurm/submit_full.sh

# smoke test one stage first: 5 tiles per granule
MAX_TILES=5 FEATURES=data/feat_smoke.npz sbatch scripts/biomass/slurm/features.slurm

# test a checkpoint on another scale's shard
CKPT=models/runs/bio_unet_f4/unet_best \
SHARD=data/train_biomass_frangi_f2.npz SUBSET=all sbatch scripts/biomass/slurm/eval.slurm
```

**Exporting the AOI from Earth Engine.** `crs='EPSG:3031'`, `scale=5`, one Byte band, `1` =
crevasse and `0` = none. Export tiles as they come (`name-0000000000-0000065536.tif`); `aoi`
mosaics them. **Byte 0 outside your export box means "never evaluated"**, and only tiles
inside the box's bounds can be negatives, so draw the box around ground whose negatives you
trust. `aoi.slurm` refuses a tile that is not EPSG:3031, 5 m square, one Byte band, or on the
same pixel lattice as the others, or that holds values other than 0/1.

**Reading the gate log (`gate.slurm`).** It aborts below 30 positive or negative labelled
tiles. The only quotable table is the *buffered* per-fold one; read the per-fold `n` and `pos`
before any summary. A test on 3 M01 granules (300 tiles each, 797 labelled) trained fine but
showed why: one fold held 2 positives, and the three summaries disagreed on the sign of the
margin over (x,y) alone (+0.394 pooled, -0.073 within-fold). With a small AOI the gate is
real but its quality is unproven; do not read its AUC as a result.

**Granules skipped by default.** `features.slurm` drops a granule whose grounded cross-pol
median is at or below the noise floor (NESZ, -27 dB); the M03 S3 granule was skipped at -32 dB
in a test. The job prints the tile count per granule at the end; read it. `NO_SKIP_NESZ=1`
keeps them all.

**Labels from AOI.** Without `CREVASSE_AOI` the table is scoring-only (`aoi_pos` NaN): fine for
Frangi shards, but `gate` aborts, because there is nothing to train on.

To add a scale, add a token to `SCALES`; the array width is derived from it. Each token is a
comma list; space separates sets.

## What you must modify for your cluster

**Edit one file: `scripts/slurm_site.conf`, then run `scripts/slurm_apply_site.sh`.**

```bash
$EDITOR scripts/slurm_site.conf        # partition, account, email, per-job -n / --mem / -t
scripts/slurm_apply_site.sh            # re-stamps the #SBATCH header of EVERY *.slurm (both sensors)
scripts/slurm_apply_site.sh --check    # change nothing; exit 1 if a job is out of date
```

`#SBATCH` lines are read by `sbatch` as plain text before any shell runs, so they cannot use
variables. That is why the headers are *generated* into each job, between the `# >>> SBATCH` and
`# <<< SBATCH` markers, instead of being edited by hand. Edit the conf, not the job files; the
script is idempotent and touches nothing outside those markers. Commit the result.

What the conf holds:

| setting | stamped as | notes |
|---|---|---|
| `PARTITION_CPU` / `PARTITION_GPU` | `-p` | CPU-only jobs vs `train`/`eval`. GPU jobs also get `-G 1` |
| `ACCOUNT` | `--account=` | empty = line omitted |
| `MAIL_USER` / `MAIL_TYPE` | `--mail-user=` / `--mail-type=` | empty `MAIL_USER` = no mail lines |
| `NODES`, `NTASKS_PER_CORE` | `-N`, `--ntasks-per-core=` | |
| one `job` row per job | `-J -o -e -n --mem -t` | `-n` is also the worker count Python uses (`$NCPU`) |

Logs go to `logs/<name>.o<jobid>` and `.e<jobid>` (arrays: `%A_%a`), relative to where you
`sbatch`, so **submit from the repo root** and make sure `logs/` exists (the `submit_*.sh`
scripts create it).

**Per-job limits.** Each job has its own row in `slurm_site.conf` (`-n`, `--mem`, `-t`, partition class), so
a 30-minute check and a 48-hour training run do not share one limit. The GPU jobs mirror your old jobs
(`-n 32`, `128G`; `train` 48h, `eval` 1h, `check_shard` / `diagnose_psf` 30 min, `setup_env` 1h). The
CPU-only jobs (`aoi`, `features`, `gate`, `build_shard`) had no old equivalent; their values are my
estimates, not cluster measurements, so check them against your partition's limits. A single job can
override the account, mail, partition or GPU count on its row, e.g. `... bio_train account=other_acct
partition=gpu_long gpus=2`.

**`-n` means tasks.** Matching your other jobs, the header uses `-n`. Our jobs launch one
Python process that spawns its own worker pool, sized from `$NCPU` (= `$SLURM_NTASKS`). If your
site wants `--cpus-per-task` for a single multi-threaded process, change the `echo "#SBATCH -n"`
line in `slurm_apply_site.sh` (one place) and re-stamp.

**Paths and the conda env** are not in the headers. Set them in the conf (uncomment the lines at
the bottom of `slurm_site.conf`) or export them before `sbatch`; a value exported in your shell
wins over the conf. The variables are `CREVASSE_ENV`, `CONDA_SH`, `DATA_DIR`, `GRANULE_BASE`,
`MODEL_DIR`, `CREVASSE_CONTEXT_GRID`, `AOI_DIR`; the per-run knobs (`SCALES`, `MAX_TILES`, `OVERWRITE=1`, ...) are listed under
"Things to know".

**`--gres`:** GPU jobs are stamped `-G 1`, as in your other jobs; a site that needs a GPU type
changes that one `echo "#SBATCH -G 1"` line in `slurm_apply_site.sh`.

## Variables the jobs read

Set in `slurm_site.conf` (uncomment) or export before `sbatch`; an exported value wins.

| variable | default | meaning |
|---|---|---|
| `AOI_DIR` | unset | **directory of Earth Engine label `.tif` tiles**, read by `aoi` |
| `GRANULE_BASE` | `$DATA_DIR/biomass` | directory holding the granule directories |
| `CREVASSE_AOI` | `$DATA_DIR/aoi_mosaic.vrt` | the mosaic `aoi` writes (or point at an existing one) |
| `FEATURES` | `$DATA_DIR/bio_tile_features_t512.npz` | tile feature table; the shard builder reads its granule list from here |
| `GATE_OUT` | `$MODEL_DIR/bio_gate_retrained.joblib` | where `gate` writes, and what `build_shard` uses if it exists |
| `GATE_BUNDLE` | unset | force a specific gate for `build_shard` |
| `CREVASSE_CONTEXT_GRID` | `$DATA_DIR/context_grid_2560m.npz` | 7.2 MB continent grid for the grounded fraction; **must exist** (copy it from the old research tree's `data/`) |
| `DATA_DIR`, `MODEL_DIR` | `<repo>/data`, `<repo>/models/runs` | shards / checkpoints |
| `CREVASSE_ENV`, `CONDA_SH` | `crevasse`, auto | conda env; path to `conda.sh` if `conda` is not on PATH in batch jobs |
| `ENV_FILE` | `environment.yml` | what `setup_env` builds. A GPU node may need a CUDA build of torch: edit the file or install torch afterwards |

Per-run knobs (env vars, no file edits): `SCALES`, `MAX_TILES`, `OVERWRITE=1`, `ONLY` /
`NO_SKIP_NESZ` / `MIN_GROUNDED` (feature table), `EPOCHS` (50), `BATCH` (8), `CHANNELS`
(`HH,HV,VH,VV`), `OUT_DIR`, `SHARD`/`SHARDS`, and `TRAIN_ARGS` for any extra trainer flag, e.g.
`TRAIN_ARGS="--aux-noise-branch --noise-weight 0.02"`. The training recipe (82 km blocks / 41 km
buffer, lr 1e-4, base channels 64, consistency weight 0.1) is hard-coded in `train.slurm`,
matching `run_train.sh`.

## Inputs you must already have

The jobs do not create these (see the top-level README, "Building the training data"):

- the **granule directories** under `$GRANULE_BASE` (`*_{HH,HV,VH,VV}_intensity.tif` each);
- the **tile feature table** at `$FEATURES`, built by `bio_tile_features.py`/`bio_tile_cache.py`
  and carrying the AlphaEarth comparison columns;
- the default **RF gate bundle** in `models/biomass/gate/` (the shard builder runs it first).

## What each job tells you

Every job prints, to `logs/<name>.o<jobid>` (and the failure block also to `.e`):

- **Start:** the job name, host, job id (and array task).
- **Each step:** a `=== step [time]` banner, so a failure names which step died.
- **On success:** `=== <job> OK`, the elapsed time and a `NEXT:` block with the command to run next
  (with the shard/checkpoint path already filled in).
- **On failure:** a block ending the log, with the exit code, elapsed time, the **step** and the exact
  **command and line** that failed, a decoded **why** (out-of-memory for 137, the time limit for 143,
  no GPU for 3, a missing input or an existing output for 2), requested-vs-used memory from `sacct`
  when available, which **next step was not run**, and how to retry.

A job counts as OK only if it reaches its last line (`job_end`), so an input guard that aborts early
can never print a success banner. This is in `scripts/slurm_lib.sh`, shared by both sensors.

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
