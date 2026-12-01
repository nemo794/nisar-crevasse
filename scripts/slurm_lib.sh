# Shared by every job (sourced from each sensor's common.sh). Gives each job:
#
#   job_begin NAME NEXT   banner + a "context" block (host, node, versions, GPU, memory, config)
#   stage "text"          marks the current step, so a failure says WHICH step died
#   need VAR "hint"       abort (exit 2) with a clear message if VAR is unset
#   job_end               last line of a job; a job that never reaches it counts as FAILED
#   (automatic)           on exit: success -> prints NEXT; failure -> prints WHEN, WHERE, WHY
#                         (decoded exit code, failing command + line, resources used vs requested)
#
# ONE LOG. Under SLURM every line this job prints (stdout AND stderr, merged) is prefixed with
# "[<job name>.<array task>] " and written to this job's stdout. The submit scripts point every job's
# stdout/stderr at the SAME file (--open-mode=append), so a whole run reads as one log, and parallel
# array tasks stay distinguishable by prefix. Outside SLURM nothing is prefixed (set LOG_PREFIX=1 to).
# A job killed by SIGKILL (the out-of-memory killer) cannot print anything; the run's final
# summary job (scripts/slurm_summary.slurm) adds the sacct table that shows it.

_JOB_T0=$(date +%s)
JOB_NAME="${JOB_NAME:-${SLURM_JOB_NAME:-job}}"
JOB_NEXT=""
JOB_STAGE="startup"
_JOB_REPORTED=0
JOB_FINISHED=0
_LAST_CMD=""; _LAST_LINE=""
_LOG_PID=""

# Python must not buffer: a job killed by the OOM killer or the time limit would otherwise lose
# everything it had "printed" but not yet flushed -- exactly the lines needed to debug it.
export PYTHONUNBUFFERED=1

# ---- single-log plumbing: prefix every line, through a fifo, to the real stdout ---------------
if [ -n "${SLURM_JOB_ID:-}" ] || [ "${LOG_PREFIX:-0}" = 1 ]; then
  _TAG="[${SLURM_JOB_NAME:-job}${SLURM_ARRAY_TASK_ID:+.$SLURM_ARRAY_TASK_ID}] "
  _FIFO="$(mktemp -u "${TMPDIR:-/tmp}/crevasse_log.XXXXXX")"
  if mkfifo "$_FIFO" 2>/dev/null; then
    exec 3>&1
    awk -v p="$_TAG" '{ print p $0; fflush() }' <"$_FIFO" >&3 &
    _LOG_PID=$!
    exec >"$_FIFO" 2>&1
    rm -f "$_FIFO"
  fi
fi

# let the prefixing process drain before the shell exits (bounded: a straggler child that still
# holds the pipe open must not hang the job)
_log_close() {
  [ -n "$_LOG_PID" ] || return 0
  exec 1>&- 2>&-
  local i; for i in $(seq 1 40); do kill -0 "$_LOG_PID" 2>/dev/null || break; sleep 0.25; done
}

# whitelist only: never dump the whole environment (tokens, keys)
job_context() {
  echo "--- context"
  echo "user=$(id -un 2>/dev/null)  host=$(hostname)  date=$(date '+%F %T %Z')  bash=${BASH_VERSION:-?}"
  echo "slurm: job=${SLURM_JOB_ID:-none} array=${SLURM_ARRAY_JOB_ID:-}/${SLURM_ARRAY_TASK_ID:-} name=${SLURM_JOB_NAME:-} partition=${SLURM_JOB_PARTITION:-} nodes=${SLURM_JOB_NODELIST:-} ntasks=${SLURM_NTASKS:-} mem_per_node=${SLURM_MEM_PER_NODE:-} gpus=${SLURM_GPUS:-}${CUDA_VISIBLE_DEVICES:+ CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES} submit_dir=${SLURM_SUBMIT_DIR:-}"
  local v out=""; for v in RUN_ID REPO OUTPUT_DIR DATA_DIR MODEL_DIR GRANULE_BASE AOI_DIR AOI_IS_DEFAULT GRANULE GID FEATURES \
      CREVASSE_AOI CREVASSE_CONTEXT_GRID GATE_OUT GATE_BUNDLE GATE_MODEL CREVASSE_ENV SCALES MAX_TILES TILE_OFFSET ONLY \
      EPOCHS BATCH BASE_CHANNELS BLOCK_TILES BUFFER_TILES REQUIRE_GPU OVERWRITE RUN SHARD CKPT NCPU; do
    [ -n "${!v:-}" ] && out="$out $v=${!v}"
  done
  echo "config:$out"
  if [ -n "${REPO:-}" ] && command -v git >/dev/null 2>&1; then
    echo "git: $(git -C "$REPO" rev-parse --short HEAD 2>/dev/null || echo none)$([ -n "$(git -C "$REPO" status --porcelain 2>/dev/null)" ] && echo ' (uncommitted changes)')"
  fi
  if command -v python >/dev/null 2>&1; then
    echo "python: $(command -v python)"
    python - <<'P' 2>&1 | sed 's/^/  /' || true
import sys
print("python", sys.version.split()[0])
for m in ("numpy", "torch", "rasterio", "sklearn", "albumentations", "skimage"):
    try:
        mod = __import__(m); v = getattr(mod, "__version__", "?")
        extra = ""
        if m == "torch": extra = f"  cuda_available={mod.cuda.is_available()}  cuda_build={mod.version.cuda}"
        if m == "rasterio": extra = f"  GDAL {mod.__gdal_version__}"
        print(f"{m} {v}{extra}")
    except Exception as e:
        print(f"{m}: NOT IMPORTABLE ({type(e).__name__}: {e})")
P
  fi
  command -v module >/dev/null 2>&1 && echo "modules: $(module list 2>&1 | tr '\n' ' ')"
  command -v nvidia-smi >/dev/null 2>&1 && echo "gpu: $(nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader 2>&1 | head -2 | tr '\n' ';')"
  command -v free >/dev/null 2>&1 && echo "memory: $(free -g | awk 'NR==2{print "total " $2 "G, free " $4 "G, available " $7 "G"}')"
  [ -n "${OUTPUT_DIR:-}" ] && [ -d "$OUTPUT_DIR" ] && echo "disk: $(df -h "$OUTPUT_DIR" 2>/dev/null | awk 'NR==2{print $4 " free on " $6}')"
  echo "---"
}

job_begin() {
  JOB_NAME="${1:-$JOB_NAME}"; JOB_NEXT="${2:-}"
  echo "=== $JOB_NAME  started $(date '+%F %T')  host=$(hostname)  job=${SLURM_JOB_ID:-local}${SLURM_ARRAY_TASK_ID:+ task=$SLURM_ARRAY_TASK_ID}"
  job_context || true
}

# Success must be EXPLICIT: a job is OK only if it reaches job_end. Relying on the exit status alone
# is not safe -- on bash 3.2 a failed `: "${VAR:?msg}"` leaves $? == 0 inside the EXIT trap, which
# would print "OK" and a NEXT step for a job that died. No job_end reached == failure.
job_end() { JOB_FINISHED=1; }

# need VAR "what to do": abort (exit 2) with a clear message if VAR is empty/unset
need() { local v="$1"; shift; if [ -z "${!v:-}" ]; then echo "ABORT: $v is not set. $*" >&2; exit 2; fi; }

stage() { JOB_STAGE="$*"; echo; echo "=== $*  [$(date '+%T')] ================================================"; }

# exit-code meanings that actually occur on SLURM; anything else falls through to the log
_explain() {
  case "$1" in
    2)   echo "A pre-flight check failed (a required input is missing or an output already exists). The message just above names it. Nothing was computed.";;
    3)   echo "No usable GPU (torch.cuda.is_available() is False). The job was stopped on purpose instead of running 50x slower on CPU. Check the partition has GPUs (-p / -G in slurm_site.conf), the CUDA module (CUDA_MODULE), and that torch is a CUDA build.";;
    137) echo "SIGKILL. Almost always the out-of-memory killer: the job used more than --mem. Raise --mem for this job in scripts/slurm_site.conf and re-run scripts/slurm_apply_site.sh. (Also what SLURM sends if a job overruns its time limit and ignores SIGTERM.)";;
    143) echo "SIGTERM. SLURM stopped the job: most likely the -t time limit was reached, or it was scancel'd. If it was the time limit, raise -t for this job in scripts/slurm_site.conf (and re-stamp); training can continue with RESUME=<run>/unet_last.";;
    139) echo "Segmentation fault. Usually a torch/GDAL build problem on this node, not your inputs. The environment pins torch==2.5.1 for a known macOS ARM64 crash; on the cluster check the torch build matches the CUDA module.";;
    124) echo "A timeout wrapper fired.";;
    1)   echo "The Python step raised an error (see the traceback just above this block).";;
    *)   echo "Unrecognised exit code; see the log above.";;
  esac
}

_job_report() {
  local rc="$1"
  local dt=$(( $(date +%s) - _JOB_T0 )); local el; el=$(printf '%02d:%02d:%02d' $((dt/3600)) $((dt%3600/60)) $((dt%60)))
  if [ "$rc" = 0 ] && [ "$JOB_FINISHED" != 1 ]; then rc=1; JOB_STAGE="${JOB_STAGE} (the job exited before reaching its end -- an input guard or an unset variable, see the message above)"; fi
  if [ "$rc" = 0 ]; then
    echo
    echo "=== $JOB_NAME OK  [$(date '+%F %T')]  elapsed $el"
    [ -n "$JOB_NEXT" ] && { echo "NEXT:"; printf '%s\n' "$JOB_NEXT" | sed 's/^/    /'; }
    return
  fi
  echo
  echo "################################################################################"
  echo "# FAILED: $JOB_NAME   exit code $rc   after $el   at $(date '+%F %T')"
  echo "# step     : $JOB_STAGE"
  [ -n "$_LAST_CMD" ] && echo "# command  : $_LAST_CMD   (line ${_LAST_LINE:-?} of ${BASH_SOURCE[${#BASH_SOURCE[@]}-1]:-the job script})"
  echo "# host     : $(hostname)   job ${SLURM_JOB_ID:-local}${SLURM_ARRAY_TASK_ID:+  array task $SLURM_ARRAY_TASK_ID}"
  echo "# why      : $(_explain "$rc")"
  if [ -n "${SLURM_JOB_ID:-}" ] && command -v sacct >/dev/null 2>&1; then
    echo "# resources: (requested vs used)"
    sacct -j "${SLURM_JOB_ID}${SLURM_ARRAY_TASK_ID:+_$SLURM_ARRAY_TASK_ID}" -X --noheader \
      --format=ReqMem,MaxRSS,Elapsed,Timelimit,State 2>/dev/null | sed 's/^/#     /' || true
  fi
  if [ -n "${SLURM_JOB_ID:-}" ]; then
    echo "# log      : ${RUN_LOG:-the job stdout file}   (look for lines starting with ${_TAG:-[$JOB_NAME] })"
  else
    echo "# log      : (not running under SLURM, output is on this terminal)"
  fi
  [ -n "$JOB_NEXT" ] && echo "# not run  : the next step, so nothing downstream should be submitted until this is fixed:" \
    && printf '%s\n' "$JOB_NEXT" | sed 's/^/#     /'
  echo "# retry    : fix the cause, then re-submit the SAME command (jobs refuse to overwrite finished outputs; OVERWRITE=1 to replace)"
  echo "################################################################################"
}

_job_exit() {
  local rc=$?
  [ "$_JOB_REPORTED" = 1 ] && return
  _JOB_REPORTED=1
  _job_report "$rc"
  _log_close
}

_job_err() { _LAST_LINE="$1"; _LAST_CMD="$(printf '%s' "$2" | head -n 1 | cut -c1-200)"; }
_job_term() { echo "!!! received SIGTERM at $(date '+%T') (time limit or scancel)"; exit 143; }

set -E
trap '_job_err "$LINENO" "$BASH_COMMAND"' ERR
trap _job_exit EXIT
trap _job_term TERM
