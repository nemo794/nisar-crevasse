#!/bin/bash
# build_shard[scale i] -> train[scale i] only (the feature table and gate already exist).
#   SCALES="4 2 1 4,2,1" scripts/biomass/slurm/submit_sweep.sh
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/../../slurm_submit_lib.sh"
export SCALES="${SCALES:-4 2 1 4,2,1}"; LAST=$(( $(wc -w <<<"$SCALES") - 1 ))
submit_begin "biomass: shards[$SCALES] -> train"
submit_job build_shard "$HERE/build_shard.slurm" "" "0-$LAST"; B="$JID"
for i in $(seq 0 "$LAST"); do submit_job "train[$i]" "$HERE/train.slurm" "afterok:${B}_$i" "$i"; done
submit_end
