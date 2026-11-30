#!/usr/bin/env bash
# Train the NISAR U-Net on one shard (or one per array task, from SCALES / SHARDS).
#   SHARD=data/train_025_019_f4_2_1.npz sbatch train.slurm
#   SCALES="4 4,2,1" GID=025_019 sbatch --array=0-1 train.slurm
# Context sidecar (grounded split) is optional: CONTEXT_NPZ=data/context_025_019_t512.npz
#SBATCH --job-name=nisar-train
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%A_%a.out
set -euo pipefail
# sbatch runs a COPY of this file from the spool dir, so $0 is useless there: ask slurm
# where the submitted script really lives (falls back to $0 when run outside slurm).
_SELF="$0"; [ -n "${SLURM_JOB_ID:-}" ] && _SELF="$(scontrol show job "$SLURM_JOB_ID" | tr ' ' '\n' | sed -n 's/^Command=//p' | head -1)"
source "$(cd "$(dirname "$_SELF")" && pwd)/common.sh"
require_gpu
IDX="${SLURM_ARRAY_TASK_ID:-0}"
if [ -n "${SCALES:-}" ]; then
  read -r -a SETS <<<"$SCALES"; SHARD="$DATA_DIR/train_${GID:?set GID=025_019}_$(scale_tag "${SETS[$IDX]}").npz"
elif [ -n "${SHARDS:-}" ]; then read -r -a L <<<"$SHARDS"; SHARD="${L[$IDX]}"
else SHARD="${SHARD:?set SHARD, SHARDS or SCALES+GID}"; fi
[ -f "$SHARD" ] || { echo "missing shard: $SHARD" >&2; exit 2; }
NAME="$(basename "${SHARD%.npz}")"; OUT="${OUT_DIR:-$MODEL_DIR/nisar_unet_${NAME#train_}}"
SPLIT="--split-mode ${SPLIT_MODE:-spatial}"
[ -n "${CONTEXT_NPZ:-}" ] && SPLIT="--split-mode blocks --block-tiles 3 --split-buffer-tiles 1 --min-grounded 0.5 --context-npz $CONTEXT_NPZ"
# shellcheck disable=SC2086
python -m crevasse.nisar.train_unet_supervised --shard "$SHARD" --epochs "${EPOCHS:-50}" \
  --batch-size "${BATCH:-8}" --lr 1e-4 --base-channels 64 --consistency-weight 0.1 $SPLIT \
  --num-workers "${SLURM_CPUS_PER_TASK:-4}" --output-dir "$OUT" ${TRAIN_ARGS:-}
CK="$OUT/unet_best.safetensors"
python -m crevasse.nisar.eval_shard --checkpoint "$CK" --shard "$SHARD" --subset val \
  --batch-size "${BATCH:-8}" --sweep --out-npz "$OUT/eval_${NAME}_val.npz"
python -m crevasse.nisar.plot_eval --eval-npz "$OUT/eval_${NAME}_val.npz" --tb-logdir "$OUT/logs"
