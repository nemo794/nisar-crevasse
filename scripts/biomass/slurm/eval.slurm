#!/usr/bin/env bash
# Score a checkpoint on a shard it may not have seen (test), and render figures.
#
#   CKPT=models/runs/bio_unet_f4/unet_best.safetensors \
#   SHARD=data/train_biomass_frangi_f2.npz SUBSET=all sbatch eval.slurm
#
# SUBSET=val on the training shard is the control (must reproduce recorded val_iou);
# SUBSET=all on another scale's shard is a cross-scale test. Quote the shard and the
# subset beside any number -- IoU tracks orient_conc, so always stratify (docs).
#SBATCH --job-name=bio-eval
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.out
set -euo pipefail
# sbatch runs a COPY of this file from the spool dir, so $0 is useless there: ask slurm
# where the submitted script really lives (falls back to $0 when run outside slurm).
_SELF="$0"; [ -n "${SLURM_JOB_ID:-}" ] && _SELF="$(scontrol show job "$SLURM_JOB_ID" | tr ' ' '\n' | sed -n 's/^Command=//p' | head -1)"
source "$(cd "$(dirname "$_SELF")" && pwd)/common.sh"
require_gpu
: "${CKPT:?set CKPT=path/to/unet_best.safetensors}" "${SHARD:?set SHARD=path/to/shard.npz}"
SUBSET="${SUBSET:-all}"; BATCH="${BATCH:-8}"
OUT="$(dirname "$CKPT")"; TAG="$(basename "${SHARD%.npz}")_$SUBSET"
python -m crevasse.biomass.bio_eval_shard --checkpoint "$CKPT" --shard "$SHARD" \
  --subset "$SUBSET" --batch-size "$BATCH" --sweep --out-npz "$OUT/eval_$TAG.npz"
python -m crevasse.biomass.bio_plot_eval --eval-npz "$OUT/eval_$TAG.npz" --tb-logdir "$OUT/logs"
