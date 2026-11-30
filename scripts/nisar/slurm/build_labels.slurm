#!/usr/bin/env bash
# Generate NISAR soft pseudo-labels (and a packed shard) for one scale set per array task.
#
#   GRANULE=/path/NISAR_..._025_019_..._HH_amplitude.tif sbatch --array=0-2 build_labels.slurm
#   SCALES="4 4,2,1 8,4,2,1" GRANULE=... sbatch --array=0-2 build_labels.slurm
#
# Each scale set is a comma list of ridge downscale factors (FIRST = primary: gating,
# n_lines and orient_conc come from it). A single factor uses the calibrated
# soft x rect(orient_agree, RECT_T) target; more than one needs --no-orient-rect because
# RECT_T was fitted to f4 only, which this script sets for you.
# Output: $DATA_DIR/crevasse_labels/*.npz  then  $DATA_DIR/train_<granule>_<tag>.npz
#SBATCH --job-name=nisar-labels
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x_%A_%a.out
set -euo pipefail
# sbatch runs a COPY of this file from the spool dir, so $0 is useless there: ask slurm
# where the submitted script really lives (falls back to $0 when run outside slurm).
_SELF="$0"; [ -n "${SLURM_JOB_ID:-}" ] && _SELF="$(scontrol show job "$SLURM_JOB_ID" | tr ' ' '\n' | sed -n 's/^Command=//p' | head -1)"
source "$(cd "$(dirname "$_SELF")" && pwd)/common.sh"
: "${GRANULE:?set GRANULE=/path/to/NISAR_..._frequencyA_HH_amplitude.tif}"

SCALES="${SCALES:-4 4,2,1}"
read -r -a SETS <<<"$SCALES"
IDX="${SLURM_ARRAY_TASK_ID:-0}"
[ "$IDX" -lt "${#SETS[@]}" ] || { echo "index $IDX >= ${#SETS[@]} sets: $SCALES" >&2; exit 2; }
SET="${SETS[$IDX]}"; TAG="$(scale_tag "$SET")"
LBL_DIR="$DATA_DIR/crevasse_labels/$TAG"; mkdir -p "$LBL_DIR"
GID="$(basename "$GRANULE" | grep -oE 'GSLC_[0-9]{3}_[0-9]{3}' | sed 's/GSLC_//' || true)"
SHARD="${SHARD_OUT:-$DATA_DIR/train_${GID:-granule}_$TAG.npz}"
[ -e "$SHARD" ] && [ "${OVERWRITE:-0}" != 1 ] && { echo "$SHARD exists; OVERWRITE=1" >&2; exit 2; }

EXTRA=""; case "$SET" in *,*) EXTRA="--no-orient-rect";; esac
echo "scale set [$IDX]: $SET ($TAG)  ${EXTRA:-single-scale, rect target}"
python -m crevasse.nisar.build_crevasse_labels --raster "$GRANULE" --tile-size 512 \
  --ridge-factors "$SET" $EXTRA --gate-model "$GATE_MODEL" \
  --num-workers "${SLURM_CPUS_PER_TASK:-8}" --output-dir "$LBL_DIR" \
  ${MAX_TILES:+--max-tiles "$MAX_TILES"}

LBL="$(ls -t "$LBL_DIR"/*.npz | head -1)"
python -m crevasse.nisar.build_shard --results-npz "$LBL" --raster "$GRANULE" --out "$SHARD"
python -m crevasse.nisar.check_labels "$SHARD"
