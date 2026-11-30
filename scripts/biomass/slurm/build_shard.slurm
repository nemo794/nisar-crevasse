#!/usr/bin/env bash
# Build one Frangi soft-label shard per scale set. A job ARRAY: one task per scale set.
#
#   sbatch --array=0-2 build_shard.slurm                         # default SCALES below
#   SCALES="4 2 1 4,2 4,2,1 8,4,2,1" sbatch --array=0-5 build_shard.slurm
#
# SCALES is a space-separated list of scale sets; each set is a comma list of
# ridge_downscale_factors that get averaged (see bio_build_shard_frangi.py --factors).
# Array index i builds the i-th set. Add a scale by adding a token and widening --array;
# nothing else changes. Output: $DATA_DIR/train_biomass_frangi_<tag>.npz
#
# Frangi is CPU-only (~12 s per gate-passed tile at 3 factors, single-threaded) and the
# cost is linear in the number of factors, so size --cpus-per-task and --time to the
# largest set. The gate itself needs no GPU.
#
# Set --time/--mem to what your partition allows; the shard holds a float16 4-pol stack
# (~10 GB at ~4800 tiles) plus targets, so 64G is the floor for the full tile set.
#SBATCH --job-name=bio-shard
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x_%A_%a.out
set -euo pipefail
# sbatch runs a COPY of this file from the spool dir, so $0 is useless there: ask slurm
# where the submitted script really lives (falls back to $0 when run outside slurm).
_SELF="$0"; [ -n "${SLURM_JOB_ID:-}" ] && _SELF="$(scontrol show job "$SLURM_JOB_ID" | tr ' ' '\n' | sed -n 's/^Command=//p' | head -1)"
source "$(cd "$(dirname "$_SELF")" && pwd)/common.sh"

SCALES="${SCALES:-4 2 1 4,2 4,2,1}"
read -r -a SETS <<<"$SCALES"
IDX="${SLURM_ARRAY_TASK_ID:-0}"
if [ "$IDX" -ge "${#SETS[@]}" ]; then
  echo "array index $IDX but SCALES has only ${#SETS[@]} sets: $SCALES" >&2; exit 2
fi
SET="${SETS[$IDX]}"
TAG="$(scale_tag "$SET")"
OUT="${SHARD_OUT:-$DATA_DIR/train_biomass_frangi_${TAG}.npz}"

[ -f "$FEATURES" ] || { echo "missing features: $FEATURES" >&2; exit 2; }
[ -d "$GRANULE_BASE" ] || { echo "missing granule dir: $GRANULE_BASE" >&2; exit 2; }
[ -e "$OUT" ] && [ "${OVERWRITE:-0}" != 1 ] && { echo "$OUT exists; OVERWRITE=1 to replace" >&2; exit 2; }

echo "scale set [$IDX]: $SET  -> $OUT"
python -m crevasse.biomass.bio_build_shard_frangi \
  --features "$FEATURES" --base "$GRANULE_BASE" --out "$OUT" \
  --factors "$SET" --num-workers "${SLURM_CPUS_PER_TASK:-8}" \
  ${MAX_TILES:+--max-tiles "$MAX_TILES"}

python -m crevasse.biomass.bio_check_labels "$OUT"
