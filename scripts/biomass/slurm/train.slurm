#!/usr/bin/env bash
# Train the BIOMASS U-Net on one shard (or one shard per array task).
#
#   sbatch train.slurm                                   # SHARD defaults to f4_2_1
#   SHARDS="$DATA_DIR/train_biomass_frangi_f4.npz ..." sbatch --array=0-2 train.slurm
#   SCALES="4 2 1 4,2,1" sbatch --array=0-3 train.slurm  # shards derived from scale sets
#
# Output: $MODEL_DIR/bio_unet_<shardtag>/  (unet_best.safetensors, logs/ for tensorboard)
#
# The recipe matches run_train.sh (82 km blocks / 41 km buffer, 50 epochs). Extra trainer
# flags pass through TRAIN_ARGS, e.g. TRAIN_ARGS="--aux-noise-branch --noise-weight 0.02".
#SBATCH --job-name=bio-train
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
  read -r -a SETS <<<"$SCALES"
  SHARD="$DATA_DIR/train_biomass_frangi_$(scale_tag "${SETS[$IDX]}").npz"
elif [ -n "${SHARDS:-}" ]; then
  read -r -a LIST <<<"$SHARDS"; SHARD="${LIST[$IDX]}"
else
  SHARD="${SHARD:-$DATA_DIR/train_biomass_frangi_f4_2_1.npz}"
fi
[ -f "$SHARD" ] || { echo "missing shard: $SHARD" >&2; exit 2; }

NAME="$(basename "${SHARD%.npz}")"; NAME="${NAME#train_biomass_frangi_}"
OUT="${OUT_DIR:-$MODEL_DIR/bio_unet_$NAME}"
echo "shard=$SHARD out=$OUT"

# shellcheck disable=SC2086
python -m crevasse.biomass.bio_train_unet_supervised \
  --shard "$SHARD" --channels "${CHANNELS:-HH,HV,VH,VV}" \
  --epochs "${EPOCHS:-50}" --batch-size "${BATCH:-8}" --lr 1e-4 --base-channels 64 \
  --consistency-weight 0.1 --block-tiles 32 --buffer-tiles 16 \
  --num-workers "${SLURM_CPUS_PER_TASK:-4}" --output-dir "$OUT" ${TRAIN_ARGS:-}

# Eval + its control in the same job: val must reproduce the checkpoint's recorded val_iou
# (BATCH must equal the training batch size -- per-batch IoU is the only comparable one).
CK="$OUT/unet_best.safetensors"
TAG="${NAME}_val"
python -m crevasse.biomass.bio_eval_shard --checkpoint "$CK" --shard "$SHARD" \
  --subset val --batch-size "${BATCH:-8}" --sweep --out-npz "$OUT/eval_$TAG.npz"
python -m crevasse.biomass.bio_plot_eval --eval-npz "$OUT/eval_$TAG.npz" --tb-logdir "$OUT/logs"
