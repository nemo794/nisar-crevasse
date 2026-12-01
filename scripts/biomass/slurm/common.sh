# Sourced by every job in this directory. Not a job itself.
#
# Everything site-specific lives in scripts/slurm_site.conf (headers + paths) or is an
# environment variable with a default; nothing here is edited per cluster.
#
#   CREVASSE_ENV   conda env name                          [crevasse]
#   CONDA_SH       path to conda.sh if `conda` is not on PATH   [auto]
#   GRANULE_BASE, AOI_DIR, OUTPUT_DIR   the three directories you point it at (see below)
#   FEATURES       feature table                    [$DATA_DIR/bio_tile_features_t512.npz]
#   REQUIRE_GPU    1 = abort if CUDA is missing (train/eval)   [set per job]

set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
# Shared site settings: the non-"job" lines of scripts/slurm_site.conf are plain shell. Values
# exported in your shell win (each default below is ${VAR:-default}); the conf only sets
# anything it uncomments.
[ -f "$REPO/scripts/slurm_site.conf" ] && eval "$(grep -v '^job ' "$REPO/scripts/slurm_site.conf")"
# CPU count the job was given with -n. Python worker pools read this, so editing -n in
# slurm_site.conf (and re-stamping) is the only place to change it.
NCPU="${SLURM_NTASKS:-${SLURM_CPUS_PER_TASK:-4}}"


CREVASSE_ENV="${CREVASSE_ENV:-crevasse}"
# ---- the three directories you point the pipeline at ---------------------------------------
# INPUTS
#   GRANULE_BASE  directory of granule directories (BIOMASS: BIO_*/ each holding *_{HH,HV,VH,VV}_intensity.tif)
#   AOI_DIR       directory of Earth Engine label .tif tiles (EPSG:3031, 5 m, Byte, 1 = crevasse).
#                 NOT SET -> the AOI shipped in the repo (aoi/thwaites) is used.
# OUTPUT
#   OUTPUT_DIR    everything the pipeline generates lands under here (default <repo>/output):
#                   $OUTPUT_DIR/data    AOI mosaic, feature table, label files, shards
#                   $OUTPUT_DIR/models  RF gate bundle, U-Net checkpoints
# Set any of them in scripts/slurm_site.conf or export them before sbatch (exported wins).
[ -z "${AOI_DIR:-}" ] && AOI_IS_DEFAULT=1 || AOI_IS_DEFAULT=0
GRANULE_BASE="${GRANULE_BASE:-$REPO/data/biomass}"
AOI_DIR="${AOI_DIR:-$REPO/aoi/thwaites}"
OUTPUT_DIR="${OUTPUT_DIR:-$REPO/output}"
DATA_DIR="${DATA_DIR:-$OUTPUT_DIR/data}"
MODEL_DIR="${MODEL_DIR:-$OUTPUT_DIR/models}"
mkdir -p "$DATA_DIR" "$MODEL_DIR"
FEATURES="${FEATURES:-$DATA_DIR/bio_tile_features_t512.npz}"
LOG_DIR="${LOG_DIR:-$REPO/logs}"
# continent-wide 2560 m context grid (7.2 MB); read by feature/shard/gate code via this var
# (an INPUT, not an output: it lives with the granules, not under OUTPUT_DIR)
export CREVASSE_CONTEXT_GRID="${CREVASSE_CONTEXT_GRID:-$REPO/data/context_grid_2560m.npz}"
# AlphaEarth label mosaic (a VRT that aoi.slurm writes from AOI_DIR). Absent -> scoring-only
# feature table: fine for Frangi shards, but it cannot train the RF gate.
export CREVASSE_AOI="${CREVASSE_AOI:-$DATA_DIR/aoi_mosaic.vrt}"
# RF gate: the one gate.slurm trains from your AOIs. build_shard uses it when it exists
# (or when GATE_BUNDLE is set); otherwise it falls back to the shipped bundle.
GATE_OUT="${GATE_OUT:-$MODEL_DIR/bio_gate_retrained.joblib}"
mkdir -p "$LOG_DIR"

# GPU nodes: load the CUDA toolkit before conda, as the old jobs did (CUDA_MODULE, empty = skip)
if [ -n "${CUDA_MODULE:-}" ] && command -v module >/dev/null 2>&1; then
  module purge 2>/dev/null || true
  module load "$CUDA_MODULE"
fi

# failure/next-step reporting shared by every job (see scripts/slurm_lib.sh)
source "$REPO/scripts/slurm_lib.sh"

if [ -n "${CONDA_ACTIVATE:-}" ] && [ -f "$CONDA_ACTIVATE" ]; then
  set +u; source "$CONDA_ACTIVATE"; set -u      # old-style: a miniconda bin/activate
elif ! command -v conda >/dev/null 2>&1; then
  for c in "${CONDA_SH:-}" "$HOME/miniconda3/etc/profile.d/conda.sh" \
           "$HOME/anaconda3/etc/profile.d/conda.sh" "$HOME/miniforge3/etc/profile.d/conda.sh"; do
    [ -n "$c" ] && [ -f "$c" ] && { source "$c"; break; }
  done
else
  source "$(conda info --base)/etc/profile.d/conda.sh"
fi
# CONDA_ENV (old name) is accepted as an alias for CREVASSE_ENV
[ -n "${CONDA_ENV:-}" ] && CREVASSE_ENV="$CONDA_ENV"
set +u; conda activate "$CREVASSE_ENV" || { echo "ABORT: cannot activate conda env '$CREVASSE_ENV'. Build it first: sbatch scripts/<sensor>/slurm/setup_env.slurm" >&2; exit 2; }; set -u

# CPU-bound jobs must not oversubscribe: Frangi runs its own Pool, so each worker's BLAS
# must stay single-threaded or N workers x M threads thrashes the allocation.
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"

# scale_tag "4,2,1" -> f4_2_1   (sorted descending, matching bio_build_shard_frangi)
scale_tag() { echo "$1" | tr ',' '\n' | sort -rnu | paste -sd_ - | sed 's/^/f/'; }

require_gpu() {
  # A 12 h allocation that silently falls back to CPU runs correctly and ~50x slower, which looks
  # like success. Abort instead. REQUIRE_GPU=0 skips the check, for a smoke test on a laptop only.
  if [ "${REQUIRE_GPU:-1}" = 0 ]; then
    echo "WARNING: REQUIRE_GPU=0 -- running WITHOUT the GPU check (smoke test only; a real run on CPU is ~50x slower)" >&2
    return 0
  fi
  python - <<'P' || { echo "ABORT: torch.cuda.is_available() is False" >&2; exit 3; }
import sys, torch
sys.exit(0 if torch.cuda.is_available() else 1)
P
}

echo "host=$(hostname) job=${SLURM_JOB_ID:-local} task=${SLURM_ARRAY_TASK_ID:-} env=$CREVASSE_ENV"
