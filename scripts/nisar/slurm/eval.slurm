#!/usr/bin/env bash
# CKPT=models/runs/.../unet_best.safetensors SHARD=data/train_025_091_f4.npz SUBSET=all sbatch eval.slurm
#SBATCH --job-name=nisar-eval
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
: "${CKPT:?}" "${SHARD:?}"; SUBSET="${SUBSET:-all}"; BATCH="${BATCH:-8}"
OUT="$(dirname "$CKPT")"; TAG="$(basename "${SHARD%.npz}")_$SUBSET"
python -m crevasse.nisar.eval_shard --checkpoint "$CKPT" --shard "$SHARD" --subset "$SUBSET" \
  --batch-size "$BATCH" --sweep --out-npz "$OUT/eval_$TAG.npz"
python -m crevasse.nisar.plot_eval --eval-npz "$OUT/eval_$TAG.npz" --tb-logdir "$OUT/logs"
