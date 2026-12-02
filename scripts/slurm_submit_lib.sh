# Sourced by every submit_*.sh. One run = one RUN_ID = one directory of logs = one run.log.
#
#   source scripts/slurm_submit_lib.sh
#   submit_begin "<what this run is>"            # sets RUN_ID, RUN_LOGDIR, creates the log dir
#   submit_job <label> <script> [dependency] [array-spec]   # -> $JID
#   submit_end                                    # queues the collector that writes run.log
#
# Every job is submitted with --kill-on-invalid-dep=yes: when a job fails, the jobs that depended on
# it are CANCELLED automatically instead of sitting in the queue as DependencyNeverSatisfied.
# The collector depends on ALL jobs with afterany, so it runs whatever happened.

_SL_HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$_SL_HERE/.." && pwd)"; export REPO
# same site settings the jobs read, so OUTPUT_DIR agrees with the jobs'
source "$REPO/scripts/slurm_conf_load.sh"; load_site_conf "$REPO/scripts/slurm_site.conf"
OUTPUT_DIR="${OUTPUT_DIR:-$REPO/output}"

SL_JOB_IDS=()
SL_DRY="${DRY_RUN:-0}"

submit_begin() {
  SL_WHAT="${1:-run}"
  RUN_ID="${RUN_ID:-$(date +%Y%m%d_%H%M%S)}"
  RUN_LOGDIR="${RUN_LOGDIR:-$OUTPUT_DIR/logs/$RUN_ID}"
  mkdir -p "$RUN_LOGDIR"
  RUN_LOG="$RUN_LOGDIR/run.log"
  export RUN_ID RUN_LOGDIR RUN_LOG
  : > "$RUN_LOGDIR/manifest.tsv"
  {
    echo "run_id=$RUN_ID"; echo "what=$SL_WHAT"; echo "submitted=$(date '+%F %T %Z')"
    echo "user=$(id -un)  host=$(hostname)  cwd=$(pwd)"
    echo "command=$0 $*"
    echo "git=$(git -C "$REPO" rev-parse --short HEAD 2>/dev/null || echo none)$([ -n "$(git -C "$REPO" status --porcelain 2>/dev/null)" ] && echo ' (uncommitted changes)')"
    for v in GRANULE_BASE AOI_DIR OUTPUT_DIR GRANULE GID SCALES MAX_TILES ONLY SKIP_AOI SKIP_FEATURES SKIP_GATE SKIP_SHARD BLOCK_TILES BUFFER_TILES RUN FEATURES GATE_OUT \
             CREVASSE_ENV CUDA_MODULE REQUIRE_GPU OVERWRITE EPOCHS BATCH; do
      [ -n "${!v:-}" ] && echo "env $v=${!v}"
    done
  } > "$RUN_LOGDIR/submit.txt"
  echo "run:      $RUN_ID  ($SL_WHAT)"
  echo "log dir:  $RUN_LOGDIR"
  echo "ONE LOG:  $RUN_LOG   <- written when the run ends; this is the file to send"
}

# submit_job <label> <script path> [dependency spec e.g. afterok:123] [array spec e.g. 0-3]
submit_job() {
  local label="$1" script="$2" dep="${3:-}" arr="${4:-}"
  local args=(--parsable --kill-on-invalid-dep=yes "--export=ALL,RUN_ID=$RUN_ID,RUN_LOGDIR=$RUN_LOGDIR,RUN_LOG=$RUN_LOG")
  [ -n "$dep" ] && args+=(--dependency="$dep")
  if [ -n "$arr" ]; then
    args+=(--array="$arr" -o "$RUN_LOGDIR/%x.%A_%a.log" -e "$RUN_LOGDIR/%x.%A_%a.log")
  else
    args+=(-o "$RUN_LOGDIR/%x.%j.log" -e "$RUN_LOGDIR/%x.%j.log")
  fi
  if [ "$SL_DRY" = 1 ]; then JID="DRY$((${#SL_JOB_IDS[@]}+1))"; echo "  [dry-run] sbatch ${args[*]} $script"
  else
    JID="$(sbatch "${args[@]}" "$script")" || { echo "ABORT: sbatch failed for $label" >&2; return 1; }
    JID="${JID%%;*}"          # --parsable can print "id;cluster"
  fi
  SL_JOB_IDS+=("$JID")
  printf '%s\t%s\t%s\t%s\n' "$label" "$JID" "${dep:--}" "${arr:--}" >> "$RUN_LOGDIR/manifest.tsv"
  printf '  %-22s %s%s%s\n' "$label" "$JID" "${dep:+   (after ${dep#*:})}" "${arr:+   [array $arr]}"
}

submit_end() {
  local ids; ids="$(IFS=:; echo "${SL_JOB_IDS[*]}")"
  local args=(--parsable -o "$RUN_LOGDIR/collect.%j.out" -e "$RUN_LOGDIR/collect.%j.out" "--export=ALL,RUN_ID=$RUN_ID,RUN_LOGDIR=$RUN_LOGDIR,REPO=$REPO,OUTPUT_DIR=$OUTPUT_DIR")
  [ -n "$ids" ] && args+=(--dependency="afterany:$ids")
  if [ "$SL_DRY" = 1 ]; then echo "  [dry-run] sbatch ${args[*]} $_SL_HERE/common/slurm/collect.slurm"; return; fi
  local c; c="$(sbatch "${args[@]}" "$_SL_HERE/common/slurm/collect.slurm")" || { echo "WARNING: could not queue the log collector; per-job logs are in $RUN_LOGDIR" >&2; return 0; }
  c="${c%%;*}"; printf '%s\t%s\t%s\t%s\n' collect "$c" "afterany" "-" >> "$RUN_LOGDIR/manifest.tsv"
  printf '  %-22s %s   (after ALL jobs, whether they pass or fail)\n' "collect -> run.log" "$c"
  echo
  echo "If anything fails: wait for the collector, then send  $RUN_LOG"
  echo "Watch:  squeue -u \$USER        Cancel the whole run:  scancel ${SL_JOB_IDS[*]}"
  ln -sfn "$RUN_LOGDIR" "$OUTPUT_DIR/logs/latest" 2>/dev/null || true
}
