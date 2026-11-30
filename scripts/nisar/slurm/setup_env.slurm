#!/usr/bin/env bash
# Create the conda env once per machine. REPLACE=1 renames an existing env aside first
# (nothing is deleted).
#SBATCH --job-name=crevasse-env
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%j.out
set -euo pipefail
_SELF="$0"; [ -n "${SLURM_JOB_ID:-}" ] && _SELF="$(scontrol show job "$SLURM_JOB_ID" | tr ' ' '\n' | sed -n 's/^Command=//p' | head -1)"
REPO="$(cd "$(dirname "$_SELF")/../../.." && pwd)"
mkdir -p "$REPO/logs"
source "$(conda info --base)/etc/profile.d/conda.sh"
ENV="${CREVASSE_ENV:-crevasse}"
if conda env list | awk '{print $1}' | grep -qx "$ENV"; then
  [ "${REPLACE:-0}" = 1 ] || { echo "env $ENV exists; REPLACE=1 to rebuild"; exit 0; }
  mv "$(conda info --base)/envs/$ENV" "$(conda info --base)/envs/${ENV}.old.$(date +%s)"
fi
conda env create -n "$ENV" -f "$REPO/${ENV_FILE:-environment.yml}"
conda activate "$ENV"
pip install -e "$REPO"
python -c "import torch, crevasse; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"
