# load_site_conf <file>: source the non-"job" lines of slurm_site.conf as shell, but a variable that is
# ALREADY set in the environment keeps its value (so `OUTPUT_DIR=/x scripts/.../submit_full.sh` wins
# over the conf, as the docs say). Plain `eval` would let the conf silently override the command line.
load_site_conf() {
  local f="$1" line name
  [ -f "$f" ] || return 0
  local saved=""
  while IFS= read -r line; do
    name="${line%%=*}"
    case "$line" in [A-Za-z_]*=*) ;; *) continue;; esac
    case "$name" in *[!A-Za-z0-9_]*) continue;; esac
    if [ -n "${!name+x}" ]; then saved="$saved
$name=$(printf '%q' "${!name}")"; fi
  done < <(grep -v '^job ' "$f")
  eval "$(grep -v '^job ' "$f")"
  [ -n "$saved" ] && eval "$saved"
  return 0
}
