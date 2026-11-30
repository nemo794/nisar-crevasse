# Shared by every job (sourced from each sensor's common.sh). Gives each job three things:
#
#   job_begin NAME NEXT   banner, and remembers what to tell you on success
#   stage "text"          marks the current step, so a failure says WHICH step died
#   (automatic)           on exit: success -> prints NEXT; failure -> prints WHEN, WHERE,
#                         WHY (decoded exit code, failing command + line, resources used
#                         vs requested) and what to do about it
#
# Failure output goes to BOTH stdout (-> logs/*.o) and stderr (-> logs/*.e), so it is the last
# thing in whichever log you open. (On a terminal, which merges the two, it therefore shows twice.) Nothing here changes a job's exit code.

_JOB_T0=$(date +%s)
JOB_NAME="${JOB_NAME:-${SLURM_JOB_NAME:-job}}"
JOB_NEXT=""
JOB_STAGE="startup"
_JOB_REPORTED=0
JOB_FINISHED=0
_LAST_CMD=""; _LAST_LINE=""

job_begin() {
  JOB_NAME="${1:-$JOB_NAME}"; JOB_NEXT="${2:-}"
  echo "=== $JOB_NAME  started $(date '+%F %T')  host=$(hostname)  job=${SLURM_JOB_ID:-local}${SLURM_ARRAY_TASK_ID:+ task=$SLURM_ARRAY_TASK_ID}"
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

_job_exit() {
  local rc=$?
  [ "$_JOB_REPORTED" = 1 ] && return
  _JOB_REPORTED=1
  local dt=$(( $(date +%s) - _JOB_T0 )); local el; el=$(printf '%02d:%02d:%02d' $((dt/3600)) $((dt%3600/60)) $((dt%60)))
  if [ "$rc" = 0 ] && [ "$JOB_FINISHED" != 1 ]; then rc=1; JOB_STAGE="${JOB_STAGE} (the job exited before reaching its end -- an input guard or an unset variable, see the message above)"; fi
  if [ "$rc" = 0 ]; then
    echo
    echo "=== $JOB_NAME OK  [$(date '+%F %T')]  elapsed $el"
    [ -n "$JOB_NEXT" ] && { echo "NEXT:"; printf '%s\n' "$JOB_NEXT" | sed 's/^/    /'; }
    return
  fi
  {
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
      _lid="${SLURM_ARRAY_JOB_ID:+${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}}"; _lid="${_lid:-$SLURM_JOB_ID}"
      echo "# logs     : logs/${SLURM_JOB_NAME}.o${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID}${SLURM_ARRAY_TASK_ID:+_$SLURM_ARRAY_TASK_ID}   (stderr: same name, .e)"
    else
      echo "# logs     : (not running under SLURM, output is on this terminal)"
    fi
    [ -n "$JOB_NEXT" ] && echo "# not run  : the next step, so nothing downstream should be submitted until this is fixed:" \
      && printf '%s\n' "$JOB_NEXT" | sed 's/^/#     /'
    echo "# retry    : fix the cause, then re-submit the SAME command (jobs refuse to overwrite finished outputs; OVERWRITE=1 to replace)"
    echo "################################################################################"
  } | tee /dev/stderr
}

_job_err() { _LAST_LINE="$1"; _LAST_CMD="$2"; }
_job_term() { echo "!!! received SIGTERM at $(date '+%T') (time limit or scancel)"; exit 143; }

set -E
trap '_job_err "$LINENO" "$BASH_COMMAND"' ERR
trap _job_exit EXIT
trap _job_term TERM
