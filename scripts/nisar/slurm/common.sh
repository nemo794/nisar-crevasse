# Sourced by every job in this directory. Not a job itself.
#
# Everything site-specific lives in scripts/slurm_site.conf (headers + paths) or is an
# environment variable with a default; nothing here is edited per cluster.
#
#   CREVASSE_ENV   conda env name                          [crevasse]
#   CONDA_SH       path to conda.sh if `conda` is not on PATH   [auto]
#   OUTPUT_DIR     everything generated goes under here  [$REPO/output]
#   GRANULE        NISAR GSLC frequencyA HH amplitude .tif     [required for label jobs]
#   GATE_MODEL     RF gate bundle                              [models/nisar/gate/gate_5m_freqA_2gran.joblib]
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
# ---- directories ---------------------------------------------------------------------------
# INPUT   GRANULE (a NISAR .tif, set per job); the RF gate bundle (GATE_MODEL) ships in models/.
# OUTPUT  OUTPUT_DIR (default <repo>/output): $OUTPUT_DIR/data holds label files and shards,
#         $OUTPUT_DIR/models holds U-Net checkpoints. Same variable as the BIOMASS jobs.
OUTPUT_DIR="${OUTPUT_DIR:-$REPO/output}"
DATA_DIR="${DATA_DIR:-$OUTPUT_DIR/data}"
GATE_MODEL="${GATE_MODEL:-$REPO/models/nisar/gate/gate_5m_freqA_2gran.joblib}"
MODEL_DIR="${MODEL_DIR:-$OUTPUT_DIR/models}"
mkdir -p "$DATA_DIR" "$MODEL_DIR"
LOG_DIR="${LOG_DIR:-$REPO/logs}"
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

# scale_tag "4,2,1" -> f4_2_1 (order kept: the FIRST factor is the primary scale, so
# "4,2" and "2,4" are different labels)
scale_tag() { echo "$1" | tr ',' '_' | sed 's/^/f/'; }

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
