#!/bin/bash
# >>> SBATCH (copy of train.slurm's header -- re-stamp with scripts/slurm_apply_site.sh)
#SBATCH -J bio_hand
#SBATCH -o logs/bio_hand.o%A_%a
#SBATCH -e logs/bio_hand.e%A_%a
#SBATCH -p gpu
#SBATCH -G 1
#SBATCH -N 1
#SBATCH -n 32
#SBATCH --mem=128G
#SBATCH -t 48:00:00
#SBATCH --mail-type=all
#SBATCH --mail-user=YOUR_EMAIL
#SBATCH --ntasks-per-core=1
#SBATCH --account=YOUR_ACCOUNT
# <<< SBATCH
# U-Net retrain on hand labels: data/biomass/gate/reports/unet_retrain_plan.md (v2).
# 9 runs = {R1, R1b, R2} x seeds {0, 1, 2}, all on ONE frozen split, all selected by
# unweighted Frangi val loss on the BASE shard's val rows. Hold-out rows are in no run.
#
#   sbatch --array=0-8 scripts/biomass/slurm/train_handlabels.slurm
#
# Needs these four files under $HAND_DIR (rsync them from the local repo's data/biomass/gate/data):
#   train_biomass_frangi_f4_2_1.npz   (R1, the ORIGINAL base shard -- not the gattaca2 rebuild)
#   train_biomass_r1b_f4_2_1.npz      (R1b: base + Larsen rows, no hand labels)
#   train_biomass_hand_f4_2_1_w3.npz  (R2: hand labels, Larsen negatives at weight 3)
#   split_8x4_s42_pib.npz             (frozen split + mu/sd)
# The script checks sha256 against HASHES below before training, so a different build aborts.
set -euo pipefail
for _d in "$(dirname "$0")" "${SLURM_SUBMIT_DIR:-}" "${SLURM_SUBMIT_DIR:-}/scripts/biomass/slurm" "$(pwd)"; do
  [ -n "$_d" ] && [ -f "$_d/common.sh" ] && source "$_d/common.sh" && { _found=1; break; }
done
[ "${_found:-0}" = 1 ] || { echo "cannot locate/source common.sh; sbatch from the repo root"; exit 1; }

HAND_DIR="${HAND_DIR:-$DATA_DIR/handlabels}"
EPOCHS="${EPOCHS:-100}"
IDX="${SLURM_ARRAY_TASK_ID:-0}"
ARMS=(R1 R1b R2); ARM="${ARMS[$((IDX / 3))]}"; SEED=$((IDX % 3))
case "$ARM" in
  R1)  SHARD="$HAND_DIR/train_biomass_frangi_f4_2_1.npz"; EXTRA="" ;;
  R1b) SHARD="$HAND_DIR/train_biomass_r1b_f4_2_1.npz";    EXTRA="" ;;
  R2)  SHARD="$HAND_DIR/train_biomass_hand_f4_2_1_w3.npz"; EXTRA="" ;;
esac
SPLIT="$HAND_DIR/split_8x4_s42_pib.npz"; BASE="$HAND_DIR/train_biomass_frangi_f4_2_1.npz"
RUN="bio_unet_hand_${ARM}_s${SEED}"; OUT="$MODEL_DIR/$RUN"

[ -f "${HASHES:-$HAND_DIR/SHA256SUMS}" ] || { echo "ABORT: no $HAND_DIR/SHA256SUMS (copy it with the shards)" >&2; exit 2; }
( cd "$HAND_DIR" && sha256sum -c --quiet SHA256SUMS ) || { echo "ABORT: shard/split hash mismatch" >&2; exit 2; }
[ -e "$OUT/unet_best_loss.safetensors" ] && [ "${OVERWRITE:-0}" != 1 ] && { echo "ABORT: $OUT exists" >&2; exit 2; }

job_begin "bio_hand[$RUN]" "evaluation: see unet_retrain_plan.md (run locally on the hold-outs)"
echo "arm=$ARM seed=$SEED shard=$SHARD out=$OUT"
stage "1/2  GPU check"; require_gpu
stage "2/2  train ($EPOCHS epochs)"
python -m crevasse.biomass.bio_train_unet_supervised --shard "$SHARD" \
  --split-file "$SPLIT" --select-on-base-val "$BASE" --seed "$SEED" \
  --channels HH,HV,VH,VV --epochs "$EPOCHS" --batch-size 8 --lr 1e-4 --lr-factor 0.5 --lr-patience 5 \
  --base-channels 64 --consistency-weight 0.1 --aux-noise-branch --noise-weight 0.02 \
  --num-workers "$NCPU" --output-dir "$OUT" $EXTRA
echo; ls -la "$OUT"
