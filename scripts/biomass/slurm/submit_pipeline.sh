#!/usr/bin/env bash
# The whole BIOMASS flow in one command, with dependencies:
#
#   features -> build_shard[scale i] -> train[scale i] (+ val-control eval + figures)
#
#   SCALES="4 2 1 4,2,1" scripts/biomass/slurm/submit_pipeline.sh
#   FEATURES=data/bio_tile_features_t512_all.npz NO_SKIP_NESZ=1 SCALES="4 4,2,1" \
#       scripts/biomass/slurm/submit_pipeline.sh
#   SKIP_FEATURES=1 SCALES="4 2" scripts/biomass/slurm/submit_pipeline.sh   # reuse existing table
#
# All granule directories under GRANULE_BASE go in (one table, one shard per scale set).
# Dependency is afterok throughout: a failed stage leaves the later ones pending (sbatch
# reports DependencyNeverSatisfied); `scancel` them rather than leaving them queued.
# Evaluation on another shard is separate: eval.slurm.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
cd "$HERE/../../.."; mkdir -p logs   # -o/-e paths are relative to the submit dir and must exist
export SCALES="${SCALES:-4 2 1 4,2,1}"
LAST=$(( $(wc -w <<<"$SCALES") - 1 ))
echo "scale sets: $SCALES"

DEP=""
if [ "${SKIP_FEATURES:-0}" != 1 ]; then
  F=$(sbatch --parsable --export=ALL "$HERE/features.slurm"); echo "features:  $F"
  DEP="--dependency=afterok:$F"
else
  echo "features:  skipped (SKIP_FEATURES=1), using ${FEATURES:-\$DATA_DIR/bio_tile_features_t512.npz}"
fi
B=$(sbatch --parsable --array=0-$LAST $DEP --export=ALL "$HERE/build_shard.slurm"); echo "build:     $B"
for i in $(seq 0 "$LAST"); do
  T=$(sbatch --parsable --array=$i --dependency=afterok:${B}_$i --export=ALL "$HERE/train.slurm")
  echo "  train[$i]: $T  (after ${B}_$i)"
done
