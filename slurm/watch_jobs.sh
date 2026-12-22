#!/usr/bin/env bash
# Keep your queued jobs alive through bad nodes and launch failures (from distilling-wm's
# scripts/watch_jobs.sh). Run it from the repo root, in tmux (it exits when you have no jobs left):
#   tmux new -s watch 'bash slurm/watch_jobs.sh'           # Ctrl-b d to detach
#   bash slurm/watch_jobs.sh --once --dry-run               # show what it would do, once
#
# Every POLL seconds it looks at `squeue -u $USER` (live jobs) and `sacct` (jobs that ended in the
# last hour) and, per job, up to MAX_TRIES times:
#   - "launch failed requeued held" (Slurm could not start it)  -> scontrol release
#   - CONFIGURING for longer than CF_MIN minutes (stuck in CF)   -> scontrol requeue
#   - pending after a preflight failure (slurm/preflight.sh logged a bad node in
#     logs/preflight/<id>.failed)                                -> keep it off those nodes (ExcNodeList)
#   - ended FAILED / NODE_FAIL / BOOT_FAIL before its preflight passed (no "PREFLIGHT OK" in its log,
#     so a node or launch problem, not our code)                 -> scontrol requeue (same job id)
# A job that passed preflight and then failed is a real error: it is reported, never retried.
# Requeue keeps the job id, so --dependency=afterok:<id> chains survive; but if a job FAILED first,
# Slurm has already cancelled its --kill-on-invalid-dep dependents: those are listed for resubmission.
# Actions go to logs/watch.log.
set -uo pipefail
POLL="${POLL:-60}"          # sacct can only requeue an ended job for ~5 min (MinJobAge): keep it short
CF_MIN="${CF_MIN:-20}"
MAX_TRIES="${MAX_TRIES:-3}"
DRY=0 ONCE=0
for a in "$@"; do
  case "$a" in
    --dry-run) DRY=1 ;;
    --once) ONCE=1 ;;
    *) echo "usage: $0 [--once] [--dry-run]" >&2; exit 2 ;;
  esac
done
LOGDIR="${WATCH_LOGDIR:-logs}"
STATE="$LOGDIR/watch"
mkdir -p "$STATE"
LOG="$LOGDIR/watch.log"

say() { echo "$(date +%FT%T) $*" | tee -a "$LOG"; }
act() {  # act <job id> <reason> <command...>: run it unless dry-run or out of tries
  local id=$1 why=$2; shift 2
  local f="$STATE/$id.tries" n
  n=$(cat "$f" 2>/dev/null || echo 0)
  if (( n >= MAX_TRIES )); then
    [[ -e "$STATE/$id.gaveup" ]] || { say "GIVE UP $id after $n tries ($why): look at it"; touch "$STATE/$id.gaveup"; }
    return
  fi
  if (( DRY )); then say "DRY-RUN $id: $why -> $*"; return; fi
  if "$@"; then echo $((n + 1)) > "$f"; say "$id: $why -> $* (try $((n + 1))/$MAX_TRIES)"
  else say "$id: $why -> $* FAILED"; fi
}
minutes() {  # squeue elapsed ([d-]hh:mm:ss or mm:ss) -> minutes
  local t=$1 d=0 h=0 m=0 s=0
  [[ $t == *-* ]] && { d=${t%%-*}; t=${t#*-}; }
  IFS=: read -r -a p <<< "$t"
  case ${#p[@]} in 3) h=${p[0]} m=${p[1]} s=${p[2]} ;; 2) m=${p[0]} s=${p[1]} ;; *) s=${p[0]} ;; esac
  echo $(( 10#$d * 1440 + 10#$h * 60 + 10#$m + (10#$s >= 30) ))
}
logfile() { ls "$LOGDIR"/*-"$1".out 2>/dev/null | head -1; }  # the sbatch scripts write logs/%x-%j.out

while :; do
  live=$(squeue -u "$USER" -h -o "%i|%j|%T|%M|%r" 2>/dev/null)
  while IFS='|' read -r id name state elapsed reason; do
    [[ -n $id ]] || continue
    if [[ $reason == *"launch failed requeued held"* ]]; then
      act "$id" "$name held after a launch failure" scontrol release "$id"
    elif [[ $state == CONFIGURING ]] && (( $(minutes "$elapsed") >= CF_MIN )); then
      act "$id" "$name stuck in CONFIGURING for $elapsed" scontrol requeue "$id"
    elif [[ $state == PENDING && -s "$LOGDIR/preflight/$id.failed" && ! -e "$STATE/$id.excluded" ]]; then
      bad=$(awk '{print $2}' "$LOGDIR/preflight/$id.failed" | sort -u | paste -sd, -)
      old=$(scontrol show job "$id" 2>/dev/null | grep -o 'ExcNodeList=[^ ]*' | cut -d= -f2)
      [[ -n $old && $old != "(null)" ]] && bad="$old,$bad"
      if (( DRY )); then say "DRY-RUN $id: keep $name off $bad"
      elif scontrol update jobid="$id" ExcNodeList="$bad"; then
        say "$id: $name failed preflight before; excluded nodes $bad"; touch "$STATE/$id.excluded"
      fi
    fi
  done <<< "$live"
  # a new preflight failure after an exclusion: allow excluding again
  for f in "$STATE"/*.excluded; do
    [[ -e $f ]] || continue
    id=$(basename "$f" .excluded)
    [[ "$LOGDIR/preflight/$id.failed" -nt "$f" ]] && rm -f "$f"
  done

  ended=$(sacct -u "$USER" -X -n -P -S now-1hours -s F,NF,BF -o JobID,JobName,State,Elapsed,NodeList,End 2>/dev/null)
  while IFS='|' read -r id name state elapsed node end; do
    key="$STATE/$id.${end//[^0-9]/}.handled"  # per end time: a requeued job can fail again
    [[ -n $id && ! -e $key ]] || continue
    log=$(logfile "$id")
    # started = passed preflight (slurm/preflight.sh)
    if [[ -n $log ]] && grep -q "PREFLIGHT OK" "$log"; then
      say "FAILED $id ($name, $state after $elapsed on $node) after it started: a real error, see $log"
      touch "$key"
      continue
    fi
    act "$id" "$name ended $state on ${node:-?} before its preflight passed" scontrol requeue "$id"
    # dependents Slurm cancelled because this job failed (they need resubmitting by hand)
    deps=$(sacct -u "$USER" -X -n -P -S now-1hours -s CA -o JobID,JobName 2>/dev/null |
      while IFS='|' read -r did dname; do
        scontrol show job "$did" 2>/dev/null | grep -q "Dependency=.*:$id" && echo "$did($dname)"
      done | paste -sd' ' -)
    [[ -n $deps ]] && say "WARNING: cancelled because $id failed, resubmit: $deps"
    (( DRY )) || touch "$key"
  done <<< "$ended"

  (( ONCE )) && break
  [[ -n $live ]] || { say "no jobs left in squeue -u $USER: done"; break; }
  sleep "$POLL"
done
