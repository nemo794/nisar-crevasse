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
`$OUTPUT_DIR/data/crevasse_labels/<tag>/crevasse_labels_<granule>_..._f421_..._meansoft.npz`, shards
`$OUTPUT_DIR/data/train_<granule id>_<tag>.npz` with `<tag>` like `f4_2_1`. Order is kept, so
`4,2` and `2,4` are different labels.

## Jobs

| file | what | resources |
|---|---|---|
| `setup_env.slurm` | conda env + `pip install -e .`, once per machine | CPU |
| `build_labels.slurm` | per scale set (job array): label generation -> `build_shard` -> `check_labels` | CPU |
| `check_shard.slurm` | acceptance test on a shard, holding a GPU (partition/driver/torch check) | 1 GPU |
| `train.slurm` | train + val-control eval + figures for one shard | 1 GPU |
| `eval.slurm` | score any checkpoint on any shard | 1 GPU |
| `submit_sweep.sh` | chains build_labels[i] -> train[i] with `afterok` | - |
| `common.sh` | sourced by all of the above (env, paths, GPU check, failure reporting) | - |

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
CKPT=$OUTPUT_DIR/models/nisar_unet_025_019_f4/unet_best \
SHARD=$OUTPUT_DIR/data/train_025_091_f4.npz SUBSET=all sbatch scripts/nisar/slurm/eval.slurm
```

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

Logs go to `$OUTPUT_DIR/logs/<RUN_ID>/<name>.<jobid>.log` (arrays: `%A_%a`), stdout and stderr
together, every line prefixed with the job name; see "One log to send back".

**Per-job limits.** Each job has its own row in `slurm_site.conf` (`-n`, `--mem`, `-t`, partition class).
GPU jobs mirror your old jobs (`-n 32`, `128G`; `train` 48h, `eval` 1h, `check_shard` 30 min, `setup_env`
1h). `build_labels` is CPU-only with no old equivalent: its values are estimates, not measurements. A
row can override account, mail, partition or GPU count (see the comments in the conf).

**`-n` means tasks.** Matching your other jobs, the header uses `-n`. Our jobs launch one
Python process that spawns its own worker pool, sized from `$NCPU` (= `$SLURM_NTASKS`). If your
site wants `--cpus-per-task` for a single multi-threaded process, change the `echo "#SBATCH -n"`
line in `slurm_apply_site.sh` (one place) and re-stamp.

**Paths and the conda env** are not in the headers. Set them in the conf (uncomment the lines at
the bottom of `slurm_site.conf`) or export them before `sbatch`; a value exported in your shell
wins over the conf. The variables are `CREVASSE_ENV`, `CONDA_SH`, `OUTPUT_DIR`, `GRANULE`; per-run knobs are `SCALES`, `GRANULE`, `GID`, `MAX_TILES`, `OVERWRITE=1`.

**`--gres`:** GPU jobs are stamped `-G 1`, as in your other jobs; a site that needs a GPU type
changes that one `echo "#SBATCH -G 1"` line in `slurm_apply_site.sh`.

## Variables the jobs read

Set in `slurm_site.conf` (uncomment) or export before `sbatch`; an exported value wins.

| variable | default | meaning |
|---|---|---|
| `GRANULE` | **required** for labels | the GSLC `frequencyA` HH amplitude `.tif`, filename kept as-is (the granule id is parsed from it) |
| `GID` | **required** for `train` / `submit_sweep` with `SCALES` | granule id, e.g. `025_019`, to find the shard `build_labels` wrote |
| `GATE_MODEL` | `models/nisar/gate/gate_5m_freqA_2gran.joblib` | RF gate (P >= 0.65 before Frangi); 512 px tiles only |
| `CONTEXT_NPZ` | unset | if set, `train` uses the grounded-ice block split (`--split-mode blocks --block-tiles 3 --split-buffer-tiles 1 --min-grounded 0.5`); otherwise `SPLIT_MODE` (default `spatial`), the older band split that put ~69% of validation on floating ice |
| `OUTPUT_DIR` | `<repo>/output` | **output**: everything generated; labels and shards in `data/`, checkpoints in `models/` |
| `DATA_DIR`, `MODEL_DIR` | `$OUTPUT_DIR/data`, `$OUTPUT_DIR/models` | finer control: split them across two places |
| `CREVASSE_ENV`, `CONDA_SH` | `crevasse`, auto | conda env; path to `conda.sh` |

Per-run knobs: `SCALES`, `MAX_TILES`, `OVERWRITE=1`, `EPOCHS` (50), `BATCH` (8), `SPLIT_MODE`,
`SHARD`/`SHARDS`, `OUT_DIR`, `TRAIN_ARGS`.

## Inputs you must already have

- the granule `.tif` (`docs/nisar/DATA.md` for the exact products);
- for the grounded split: the per-granule context sidecar `context_<granule>_t512.npz`
  (`docs/nisar/UNET_PIPELINE.md`, stage 6b), required by `--context-npz`;
- the RF gate bundle shipped in `models/nisar/gate/`.

## One log to send back

`submit_full.sh` / `submit_sweep.sh` queue every job with `--dependency=afterok` (a job starts only
when the previous one finished OK; if one fails its dependents are cancelled, not run on bad input),
then a last **collector** job (`afterany`, so it runs even after a failure) merges everything into
ONE file:

```
$OUTPUT_DIR/logs/<RUN_ID>/run.log        # also: $OUTPUT_DIR/logs/latest/run.log
```

It holds the submission (commands, job ids), the site config (account/email redacted), a `sacct`
table with a VERDICT line, then each job's output in order: environment, versions, step banners,
tracebacks, the FAILED block and the NEXT block. Progress bars are dropped, repeated warnings are
counted instead of repeated, and very long sections keep the head and tail (the per-job files stay
next to it). **If anything goes wrong, send `run.log`.**

```bash
DRY_RUN=1 scripts/biomass/slurm/submit_full.sh     # prints the sbatch lines, queues nothing
MAX_TILES=20 ... scripts/biomass/slurm/submit_full.sh   # then a small real run first
```

**Where to run it from.** Anywhere. The submit scripts and the jobs locate the repo from their own
path, and logs go to the absolute `$OUTPUT_DIR/logs/...`, so the current directory does not matter:
`/path/to/crevasse/scripts/nisar/slurm/submit_full.sh` works. Submitting one job by hand,
`sbatch scripts/.../train.slurm`, only needs the path to resolve (repo root, or give the full path).

What to set once: `ACCOUNT`, `MAIL_USER`, `PARTITION_CPU/GPU` in `scripts/slurm_site.conf` (then
`scripts/slurm_apply_site.sh`), and in the environment or conf: `GRANULE_BASE`, `OUTPUT_DIR`
(`AOI_DIR` only if not using the AOI in the repo), plus `CUDA_MODULE`/`CREVASSE_ENV` if your cluster
needs them.

## What each job tells you

Every job prints (into its own file and into `run.log`):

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

- `train`/`eval` **abort if CUDA is unavailable** (exit 3).
- `build_labels` refuses to overwrite an existing shard (`OVERWRITE=1`).
- The default `SPLIT_MODE=spatial` is the older band split; use `CONTEXT_NPZ` for the grounded
  block split the docs recommend.
- Same `scontrol show job` self-location caveat as the BIOMASS jobs, untested here.
- Do not rank scale sets on headline IoU alone (it tracks `orient_conc`, r = +0.84).
