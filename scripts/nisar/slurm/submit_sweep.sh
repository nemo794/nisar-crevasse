#!/bin/bash
# NISAR: build_labels[scale i] -> train[scale i] -> collect -> run.log   (one granule per call)
#   GRANULE=/path/NISAR_..._025_019_..._HH_amplitude.tif GID=025_019 SCALES="4 4,2,1" \
#     scripts/nisar/slurm/submit_sweep.sh
#   DRY_RUN=1 ...   print every sbatch, submit nothing
# Each job waits for the one before it (afterok); a failure cancels the jobs that depended on it.
# The collector always runs last: $OUTPUT_DIR/logs/<RUN_ID>/run.log is the single file to send.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/../../slurm_submit_lib.sh"
: "${GRANULE:?set GRANULE=/path/to/NISAR_..._frequencyA_HH_amplitude.tif}" "${GID:?set GID=025_019 (granule id, matches the shard name)}"
export SCALES="${SCALES:-4 4,2,1}"; LAST=$(( $(wc -w <<<"$SCALES") - 1 ))
submit_begin "nisar $GID: labels[$SCALES] -> train"
echo "granule:  $GRANULE"; echo "output:   $OUTPUT_DIR"; echo "scales:   $SCALES"; echo
submit_job build_labels "$HERE/build_labels.slurm" "" "0-$LAST"; B="$JID"
for i in $(seq 0 "$LAST"); do submit_job "train[$i]" "$HERE/train.slurm" "afterok:${B}_$i" "$i"; done
submit_end
