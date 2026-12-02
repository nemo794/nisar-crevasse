#!/bin/bash
# THE WHOLE BIOMASS FLOW as ONE chain of dependent jobs, ONE merged log.
#
#   scripts/biomass/slurm/submit_full.sh                       # SCALES="4 2 1 4,2,1"
#   SCALES="4 4,2,1" scripts/biomass/slurm/submit_full.sh
#   DRY_RUN=1 scripts/biomass/slurm/submit_full.sh             # print every sbatch, submit nothing
#
#   [context_grid ->] aoi -> features -> gate (train RF) -> build_shard[scale i] -> train[scale i] -> collect -> run.log
#
# Inputs/outputs come from scripts/slurm_site.conf (GRANULE_BASE, AOI_DIR [default: the repo's
# aoi/thwaites], OUTPUT_DIR). Each job waits for the one before it (afterok); if one fails, every
# job that depended on it is CANCELLED, not left pending. The collector always runs last and writes
#   $OUTPUT_DIR/logs/<RUN_ID>/run.log     <- the single file to send when something goes wrong
#
# SKIP_AOI=1 / SKIP_FEATURES=1 / SKIP_GATE=1 / SKIP_SHARD=1 skip a stage whose output already exists
# (SKIP_SHARD=1 = retrain only, from the shards already built).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/../../slurm_submit_lib.sh"
export SCALES="${SCALES:-4 2 1 4,2,1}"
LAST=$(( $(wc -w <<<"$SCALES") - 1 ))

submit_begin "biomass full: aoi -> features -> gate -> shards[$SCALES] -> train"
echo "granules: ${GRANULE_BASE:-<default: <repo>/data/biomass>}"
echo "AOI:      ${AOI_DIR:-<not set: the AOI shipped in the repo, aoi/thwaites>}"
echo "output:   $OUTPUT_DIR"
echo "scales:   $SCALES"; echo

prev=""
stage() {  # stage <label> <skipvar> <script>
  local label="$1" skip="$2" script="$3"
  if [ "${!skip:-0}" = 1 ]; then echo "  $label: skipped ($skip=1)"; return; fi
  submit_job "$label" "$HERE/$script" "${prev:+afterok:$prev}"; prev="$JID"
}
# Context grid: regenerated first when ITSLIVE=<ITS_LIVE .tif> is given and the grid is missing
# (or REGEN_CONTEXT=1); otherwise the existing grid at $CREVASSE_CONTEXT_GRID is used as is.
if [ -n "${ITSLIVE:-}" ] && { [ ! -e "${CREVASSE_CONTEXT_GRID:-$REPO/data/context_grid_2560m.npz}" ] || [ "${REGEN_CONTEXT:-0}" = 1 ]; }; then
  export OVERWRITE=1   # only this job sees it matter: aoi/gate refuse to overwrite otherwise
  stage context_grid SKIP_CONTEXT ../../common/slurm/context_grid.slurm
  unset OVERWRITE
else echo "  context_grid: not regenerated (set ITSLIVE=<file> to build it if missing, REGEN_CONTEXT=1 to force)"; fi
stage aoi      SKIP_AOI      aoi.slurm
stage features SKIP_FEATURES features.slurm
stage gate     SKIP_GATE     gate.slurm

# SKIP_SHARD=1: reuse the shards already in $DATA_DIR (retrain with other settings, e.g. BLOCK_TILES).
# build_shard refuses to overwrite a finished shard, so without this a retrain would fail at step 1.
if [ "${SKIP_SHARD:-0}" = 1 ]; then
  echo "  build_shard: skipped (SKIP_SHARD=1) -- train reads the existing shards under $OUTPUT_DIR/data"
  for i in $(seq 0 "$LAST"); do
    submit_job "train[$i]" "$HERE/train.slurm" "${prev:+afterok:$prev}" "$i"
  done
else
  submit_job build_shard "$HERE/build_shard.slurm" "${prev:+afterok:$prev}" "0-$LAST"; B="$JID"
  for i in $(seq 0 "$LAST"); do
    submit_job "train[$i]" "$HERE/train.slurm" "afterok:${B}_$i" "$i"
  done
fi
submit_end
