#!/usr/bin/env bash
# Chain shard-build -> train for every scale set, with dependencies. Run from anywhere.
#
#   SCALES="4 2 1 4,2,1" scripts/biomass/slurm/submit_sweep.sh
#   SCALES="4 2 1 8 4,2,1 8,4,2,1" scripts/biomass/slurm/submit_sweep.sh
#
# Task i of the train array starts only after task i of the build array succeeds
# (afterok on the matching array element), so a short scale does not wait for a long one.
# Add a scale by adding a token to SCALES; the array width is derived from it.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
cd "$HERE/../../.."                       # repo root, so logs/ resolves
mkdir -p logs   # -o/-e paths are relative to the submit dir and must exist
export SCALES="${SCALES:-4 2 1 4,2,1}"
N=$(wc -w <<<"$SCALES")
LAST=$((N - 1))
echo "scale sets ($N): $SCALES"

BUILD=$(sbatch --parsable --array=0-$LAST --export=ALL "$HERE/build_shard.slurm")
echo "build array: $BUILD"
# one train job per element, each gated on its own build task
for i in $(seq 0 "$LAST"); do
  T=$(sbatch --parsable --array=$i --dependency="afterok:${BUILD}_$i" --export=ALL "$HERE/train.slurm")
  echo "  train[$i]: $T  (after ${BUILD}_$i)"
done
