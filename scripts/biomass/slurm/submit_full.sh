#!/usr/bin/env bash
# THE WHOLE THING from two inputs: your Earth Engine AOI label tiles and a directory of granules.
#
#   AOI_DIR=/data/ee_export GRANULE_BASE=/data/biomass_granules \
#   SCALES="4 2 1 4,2,1" scripts/biomass/slurm/submit_full.sh
#
#   aoi -> features -> gate (train RF) -> build_shard[scale i] -> train[scale i]
#
# The gate is TRAINED FROM YOUR AOIs and is what filters tiles before the Frangi soft labels,
# so a different AOI gives different shards. For a new run use new names so nothing is
# overwritten:   FEATURES=... GATE_OUT=... CREVASSE_AOI=... (all refuse to overwrite).
#
# SKIP_AOI=1 / SKIP_FEATURES=1 / SKIP_GATE=1 skip a stage that already produced its output.
# SKIP_GATE=1 with no GATE_BUNDLE uses the shipped gate. Each stage is `afterok` on the one
# before; if one fails the rest stay pending -- scancel them.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
cd "$HERE/../../.."; mkdir -p logs   # -o/-e paths are relative to the submit dir and must exist
export SCALES="${SCALES:-4 2 1 4,2,1}"
LAST=$(( $(wc -w <<<"$SCALES") - 1 ))
echo "scale sets: $SCALES"

prev=""
stage() {  # stage <name> <skipvar> <script> ; sets $prev to the new job id
  local name="$1" skip="$2" script="$3" dep=""
  [ -n "$prev" ] && dep="--dependency=afterok:$prev"
  if [ "${!skip:-0}" = 1 ]; then echo "$name: skipped ($skip=1)"; return; fi
  prev=$(sbatch --parsable $dep --export=ALL "$HERE/$script"); echo "$name: $prev"
}
if [ "${SKIP_AOI:-0}" != 1 ]; then : "${AOI_DIR:?set AOI_DIR (or SKIP_AOI=1 if CREVASSE_AOI already exists)}"; fi
stage aoi      SKIP_AOI      aoi.slurm
stage features SKIP_FEATURES features.slurm
stage gate     SKIP_GATE     gate.slurm

dep=""; [ -n "$prev" ] && dep="--dependency=afterok:$prev"
B=$(sbatch --parsable --array=0-$LAST $dep --export=ALL "$HERE/build_shard.slurm"); echo "build: $B"
for i in $(seq 0 "$LAST"); do
  T=$(sbatch --parsable --array=$i --dependency=afterok:${B}_$i --export=ALL "$HERE/train.slurm")
  echo "  train[$i]: $T  (after ${B}_$i)"
done
