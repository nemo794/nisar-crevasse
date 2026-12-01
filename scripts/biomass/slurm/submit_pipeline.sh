#!/bin/bash
# BIOMASS flow without the AOI/gate stages (the feature table and gate already exist):
#   features -> build_shard[scale i] -> train[scale i] -> collect -> run.log
#   SKIP_FEATURES=1 SCALES="4 2" scripts/biomass/slurm/submit_pipeline.sh   # reuse an existing table
# Same log layout as submit_full.sh. See that file.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/../../slurm_submit_lib.sh"
export SCALES="${SCALES:-4 2 1 4,2,1}"; LAST=$(( $(wc -w <<<"$SCALES") - 1 ))
submit_begin "biomass: features -> shards[$SCALES] -> train"
prev=""
if [ "${SKIP_FEATURES:-0}" != 1 ]; then submit_job features "$HERE/features.slurm"; prev="$JID"
else echo "  features: skipped (SKIP_FEATURES=1)"; fi
submit_job build_shard "$HERE/build_shard.slurm" "${prev:+afterok:$prev}" "0-$LAST"; B="$JID"
for i in $(seq 0 "$LAST"); do submit_job "train[$i]" "$HERE/train.slurm" "afterok:${B}_$i" "$i"; done
submit_end
