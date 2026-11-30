# Sourced by every job in this directory. Not a job itself.
#
# Everything site-specific is an environment variable with a default, so nothing here is
# edited per cluster -- export the override (or put it in slurm/site.env, sourced below).
#
#   CREVASSE_ENV   conda env name                          [crevasse]
#   CONDA_SH       path to conda.sh if `conda` is not on PATH   [auto]
#   DATA_DIR       features npz, shards, granule dirs live under here  [$REPO/data]
#   GRANULE_BASE   directory holding BIOMASS granule directories       [$DATA_DIR/biomass]
#   FEATURES       bio_tile_features_t512.npz                  [$DATA_DIR/bio_tile_features_t512.npz]
#   MODEL_DIR      checkpoints are written under here          [$REPO/models/runs]
#   REQUIRE_GPU    1 = abort if CUDA is missing (train/eval)   [set per job]

set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
[ -f "$REPO/scripts/biomass/slurm/site.env" ] && source "$REPO/scripts/biomass/slurm/site.env"

CREVASSE_ENV="${CREVASSE_ENV:-crevasse}"
DATA_DIR="${DATA_DIR:-$REPO/data}"
GRANULE_BASE="${GRANULE_BASE:-$DATA_DIR/biomass}"
FEATURES="${FEATURES:-$DATA_DIR/bio_tile_features_t512.npz}"
MODEL_DIR="${MODEL_DIR:-$REPO/models/runs}"
LOG_DIR="${LOG_DIR:-$REPO/logs}"
mkdir -p "$LOG_DIR"

if ! command -v conda >/dev/null 2>&1; then
  for c in "${CONDA_SH:-}" "$HOME/miniconda3/etc/profile.d/conda.sh" \
           "$HOME/anaconda3/etc/profile.d/conda.sh" "$HOME/miniforge3/etc/profile.d/conda.sh"; do
    [ -n "$c" ] && [ -f "$c" ] && { source "$c"; break; }
  done
else
  source "$(conda info --base)/etc/profile.d/conda.sh"
fi
conda activate "$CREVASSE_ENV"

# CPU-bound jobs must not oversubscribe: Frangi runs its own Pool, so each worker's BLAS
# must stay single-threaded or N workers x M threads thrashes the allocation.
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"

# scale_tag "4,2,1" -> f4_2_1   (sorted descending, matching bio_build_shard_frangi)
scale_tag() { echo "$1" | tr ',' '\n' | sort -rnu | paste -sd_ - | sed 's/^/f/'; }

require_gpu() {
  # A 12 h allocation that silently falls back to CPU runs correctly and ~50x slower,
  # which looks like success. Abort instead.
  python - <<'P' || { echo "ABORT: torch.cuda.is_available() is False" >&2; exit 3; }
import sys, torch
sys.exit(0 if torch.cuda.is_available() else 1)
P
}

echo "host=$(hostname) job=${SLURM_JOB_ID:-local} task=${SLURM_ARRAY_TASK_ID:-} env=$CREVASSE_ENV"
