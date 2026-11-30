#!/usr/bin/env bash
# build_labels[i] -> train[i], per scale set.   GRANULE=... GID=025_019 SCALES="4 4,2,1" submit_sweep.sh
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; cd "$HERE/../../.."; mkdir -p logs   # -o/-e paths are relative to the submit dir and must exist
: "${GRANULE:?}" "${GID:?set GID=025_019 (granule id, matches the shard name)}"
export SCALES="${SCALES:-4 4,2,1}"; LAST=$(( $(wc -w <<<"$SCALES") - 1 ))
B=$(sbatch --parsable --array=0-$LAST --export=ALL "$HERE/build_labels.slurm"); echo "build: $B"
for i in $(seq 0 "$LAST"); do
  echo "  train[$i]: $(sbatch --parsable --array=$i --dependency=afterok:${B}_$i --export=ALL "$HERE/train.slurm")"
done
