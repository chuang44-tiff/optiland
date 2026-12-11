#!/usr/bin/env bash
# Reorganize the folders around the optivibe training stack (see gym/docs/folder-layout-plan.md).
#
# DRY RUN BY DEFAULT: without --apply it only prints what it would do. It creates no folder, no
# link and no log, and it moves nothing.
#
#   bash gym/scripts/apply-folder-layout.sh                         # dry run, default phases
#   bash gym/scripts/apply-folder-layout.sh --phase logs --phase datasets   # dry run, chosen phases
#   bash gym/scripts/apply-folder-layout.sh --apply                 # act on the default phases
#
# Phases. The default is: parked pipeline archive.
#   parked    IR database, microscope and eyepiece outputs -> ~/optivibe-pipeline/parked/
#   pipeline  agy-tx batch dirs, work dirs, leads, re-reads -> agy-tx/{batches,work,leads,rereads}/
#   archive   superseded copies and backups -> ~/optivibe-pipeline/archive/
#   logs      (opt-in) finished agy-tx logs -> agy-tx/logs/
#   datasets  (opt-in) older patent_gym_agy* sets -> ~/optivibe-training/data/archive/
#             Only after run 4 has ended AND the trainer has confirmed the 23:00 snapshot and the
#             wave-3 swap. The live and staged datasets are never moved by this script.
#
# How it moves: same-filesystem `mv -T` only (never cp+rm), then a RELATIVE symlink at the old path,
# so every existing reference keeps working, including inside a container that mounts the whole
# root. Idempotent: each item is classified first:
#   todo      source is a real path, destination absent  -> mv -T, then ln -s
#   done      source is a link that resolves to the destination -> nothing
#   repair    source absent, destination present (a crash between mv and ln) -> ln -s only
#   absent    neither exists (e.g. the staged set after the swap) -> nothing, not an error
#   CONFLICT  anything else -> --apply refuses before moving anything
#
# --apply refuses when:
#   - anything under ~/optivibe-training/data/patent_gym_camera_mtf changed in the last 30 minutes
#   - an agy_tx.py, stabilise or pytest process is running
#   - a running docker container bind-mounts a path that would move (or one inside it)
#   - a move would cross filesystems, or touch a protected path, or any item is a CONFLICT
# Every move and link is appended to ~/optivibe-pipeline/folder-layout-moves.log (only with --apply).
set -euo pipefail

APPLY=0
PHASES=()
while [ $# -gt 0 ]; do
  case "$1" in
    --apply) APPLY=1 ;;
    --phase) shift; PHASES+=("${1:?--phase needs a name}") ;;
    -h|--help) sed -n '2,33p' "$0"; exit 0 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
  shift
done
if [ ${#PHASES[@]} -eq 0 ]; then PHASES=(parked pipeline archive); fi
for p in "${PHASES[@]}"; do
  case "$p" in parked|pipeline|archive|logs|datasets) ;; *) echo "unknown phase: $p" >&2; exit 2 ;; esac
done
want() { local x; for x in "${PHASES[@]}"; do [ "$x" = "$1" ] && return 0; done; return 1; }

DATA=$HOME/optivibe-training/data
PIPE=$HOME/optivibe-pipeline
AGY=$PIPE/gym-pipeline/agy-tx
LIVE=$DATA/patent_gym_camera_mtf
LOG=$PIPE/folder-layout-moves.log
REPO=$(cd -P -- "$(dirname -- "$0")/../.." && pwd)
CKPT=${OPTIVIBE_CKPT:-/media/$USER/Dataset1/optivibe-ckpt}   # trainer checkpoints and gym-cache

# Never moved by this script, nor anything inside them.
PROTECTED=(
  "$LIVE"
  "$DATA/patent_gym_camera_mtf-w3-staged"
  "$AGY/agy-micro1"
  "$PIPE/gym-pipeline/patent-pages"
  "$AGY/gym-snowball.json"
  "$PIPE/drafts"
  "$REPO"
  "$CKPT"
)

t() { local s="$1"; echo "${s//$HOME/\~}"; }   # print paths with ~/

# ------------------------------------------------------------------ move list: "phase|src|dst"
MOVES=()
add() { MOVES+=("$1|$2|$3"); }

# parked: data sets kept for later, never fed into the gym
add parked "$PIPE/ir-parked"                 "$PIPE/parked/ir"
add parked "$AGY/micro2-out"                 "$PIPE/parked/microscope/micro2-out"
add parked "$AGY/eyep-out"                   "$PIPE/parked/eyepiece/eyep-out"
add parked "$AGY/eyep-gym.jsonl"             "$PIPE/parked/eyepiece/eyep-gym.jsonl"

# pipeline: finished agy batches (agy-micro1 is running and stays)
for b in agy-camera-run1 agy-eyep-run1 agy-gym-run1 agy-micro2 agy-nikon agy-recheck-US4241983 agy-snow1; do
  add pipeline "$AGY/$b" "$AGY/batches/$b"
done
# pipeline: converter work dirs
for w in snow1-w1 snow1-w1p snow1-w3 nikon-w1; do
  add pipeline "$AGY/$w" "$AGY/work/$w"
done
# pipeline: leads (gym-snowball.json stays: the snowball crawl resumes from it and rewrites it)
for f in nikon-leads.json leads-nikon-cameragossip.md gym-leads.json gym-leads2.json; do
  add pipeline "$AGY/$f" "$AGY/leads/$f"
done
# pipeline: spec / asphere / eyepiece re-reads (their *-units scratch dirs stay)
for f in spec-reread-camera.json spec-reread-eyep.json spec-reread-gym.json spec-reread-nikon.json \
         spec-reread-snow1.json spec-reread-snow1-w3.json asph-reread-camera.json asph-reread-gym.json \
         eyep-reread2.json reread-targets-2026-12-11.md; do
  add pipeline "$AGY/$f" "$AGY/rereads/$f"
done

# archive: superseded copies and backups (proposed for archiving, never deleted)
add archive "$PIPE/patent_gym"                    "$PIPE/archive/handover-patent_gym-2026-12-10"
for r in phrases-run1 phrases-run2 phrases-run3 phrases-run4; do
  add archive "$PIPE/$r" "$PIPE/archive/phrases/$r"
done
add archive "$AGY/camera_mtf-w1-backup"           "$PIPE/archive/dataset-backups/camera_mtf-w1-backup"
add archive "$AGY/camera_mtf-w1b-backup"          "$PIPE/archive/dataset-backups/camera_mtf-w1b-backup"
add archive "$AGY/gym-out-g1"                     "$PIPE/archive/converter-out/gym-out-g1"
add archive "$AGY/gym-out-g2"                     "$PIPE/archive/converter-out/gym-out-g2"
for f in to_gym.pre-fieldfix.py to_gym.pre-firstnum.py to_gym.pre-phone.py to_gym.pre-round.py \
         to_gym.pre-varspace.py snowball.orig.py snowball.pre-mv.py; do
  add archive "$AGY/$f" "$PIPE/archive/script-backups/$f"
done
add archive "$AGY/gym-snowball.before-1258.json"  "$PIPE/archive/leads-backups/gym-snowball.before-1258.json"
add archive "$AGY/gym-snowball.pre-ir.json"       "$PIPE/archive/leads-backups/gym-snowball.pre-ir.json"

# logs (opt-in): finished runs only; agy-micro1*.log and micro1-reread.log stay with the running job
for f in agy-camera-run1.log agy-camera-run1b.log agy-eyep-run1.log agy-gym-run1.log agy-micro2.log \
         agy-nikon-20261211-1437.log agy-snow1.log agy-snow1-arb-20261211-1332.log \
         agy-snow1-arb-20261211-1335.log gym-leads.log gym-leads2.log gym-out.log gym-out3.log \
         gym-out4.log gym-snowball.log nikon-leads.log seeds-ir.log seeds-micro.log snowball-ir.log \
         snowball-linux.log snowball-micro.log snowball-micro2.log snowball-micro3.log snowball-mv.log \
         spec-reread-nikon.log spec-reread-snow1.log spec-reread-snow1-w3.log eyep-reread2.log; do
  add logs "$AGY/$f" "$AGY/logs/$f"
done

# datasets (opt-in): older sets the trainer used for baselines
for d in patent_gym_agy patent_gym_agy_mtf patent_gym_agy_stable; do
  add datasets "$DATA/$d" "$DATA/archive/$d"
done

# ------------------------------------------------------------------ helpers
exists() { [ -e "$1" ] || [ -L "$1" ]; }
# Physical path of p, even when p or its parents do not exist yet.
phys() { realpath -m -- "$1"; }
# Nearest existing ancestor (physical), for the filesystem check.
anc() { local p; p=$(phys "$1"); while [ ! -e "$p" ]; do p=$(dirname "$p"); done; echo "$p"; }
under() { case "$1/" in "$2"/*) return 0 ;; *) return 1 ;; esac; }   # $1 is $2 or inside it

state() {  # state SRC DST -> todo|done|repair|absent|CONFLICT:<why>
  local src=$1 dst=$2
  if [ -L "$src" ]; then
    if [ -e "$dst" ] && [ "$(phys "$src")" = "$(phys "$dst")" ]; then echo "done"
    else echo "CONFLICT:source is a link to $(t "$(readlink -- "$src")"), not to the destination"; fi
  elif [ -e "$src" ]; then
    if exists "$dst"; then echo "CONFLICT:both source and destination exist"; else echo todo; fi
  else
    if exists "$dst"; then echo repair; else echo absent; fi
  fi
}

# ------------------------------------------------------------------ guards
REFUSE=()
echo "== apply-folder-layout: $([ $APPLY = 1 ] && echo APPLY || echo 'DRY RUN (nothing is changed)'), phases: ${PHASES[*]}"
echo "== $(date '+%Y-%m-%d %H:%M')"

if [ -d "$LIVE" ]; then
  recent=$(find "$LIVE/" -mmin -30 -print -quit 2>/dev/null || true)
  if [ -n "$recent" ]; then REFUSE+=("live dataset changed in the last 30 min: $(t "$recent")"); fi
fi

# A process counts when its executable is python*, pytest or uv and its arguments name agy_tx.py,
# stabilise or pytest. Shell wrappers, editors and greps whose text merely mentions them do not.
procs=$(ps -eo pid=,args= | awk -v me=$$ -v pp=$PPID '
  $1 != me && $1 != pp {
    exe = $2; sub(".*/", "", exe)
    if (exe ~ /^(python[0-9.]*|pytest|uv)$/ && $0 ~ /agy_tx\.py|stabilise|pytest/) print
  }' || true)
if [ -n "$procs" ]; then
  while IFS= read -r l; do REFUSE+=("running: $(t "$(echo "$l" | cut -c1-140)")"); done <<< "$procs"
fi

MOUNTS=()
if command -v docker >/dev/null 2>&1; then
  ids=$(docker ps -q 2>/dev/null || true)
  if [ -n "$ids" ]; then
    while IFS= read -r m; do [ -n "$m" ] && MOUNTS+=("$m"); done < <(
      docker inspect --format '{{range .Mounts}}{{if eq .Type "bind"}}{{.Source}}{{"\n"}}{{end}}{{end}}' $ids 2>/dev/null)
  fi
fi

# ------------------------------------------------------------------ plan
declare -a TODO=()
n_todo=0; n_done=0; n_repair=0; n_absent=0; n_conf=0
for item in "${MOVES[@]}"; do
  IFS='|' read -r ph src dst <<< "$item"
  want "$ph" || continue
  for pr in "${PROTECTED[@]}"; do
    if under "$(phys "$src")" "$(phys "$pr")" || under "$(phys "$pr")" "$(phys "$src")"; then
      REFUSE+=("protected path in move list: $(t "$src")")
    fi
  done
  for m in "${MOUNTS[@]}"; do
    if under "$m" "$(phys "$src")"; then REFUSE+=("container bind-mounts $(t "$m"), which would move"); fi
  done
  st=$(state "$src" "$dst")
  case "$st" in
    todo)
      if [ "$(stat -c %d "$(anc "$src")")" != "$(stat -c %d "$(anc "$dst")")" ]; then
        REFUSE+=("cross-filesystem move: $(t "$src")"); fi
      n_todo=$((n_todo+1)); TODO+=("$item")
      printf '  [%-8s] move   %s -> %s\n' "$ph" "$(t "$src")" "$(t "$dst")" ;;
    repair) n_repair=$((n_repair+1)); TODO+=("$item")
      printf '  [%-8s] relink %s -> %s (already moved, link missing)\n' "$ph" "$(t "$src")" "$(t "$dst")" ;;
    done)   n_done=$((n_done+1))
      printf '  [%-8s] done   %s\n' "$ph" "$(t "$src")" ;;
    absent) n_absent=$((n_absent+1))
      printf '  [%-8s] absent %s (nothing to do)\n' "$ph" "$(t "$src")" ;;
    CONFLICT:*) n_conf=$((n_conf+1)); REFUSE+=("conflict at $(t "$src"): ${st#CONFLICT:}")
      printf '  [%-8s] CONFLICT %s: %s\n' "$ph" "$(t "$src")" "${st#CONFLICT:}" ;;
  esac
done
echo "== to move: $n_todo, to relink: $n_repair, already done: $n_done, absent: $n_absent, conflicts: $n_conf"

if [ ${#REFUSE[@]} -gt 0 ]; then
  echo "== GUARDS: --apply would be REFUSED now:"
  printf '   - %s\n' "${REFUSE[@]}" | sort -u
else
  echo "== GUARDS: clear"
fi

if [ $APPLY = 0 ]; then
  echo "== dry run: nothing changed. Re-run with --apply to act."
  exit 0
fi
if [ ${#REFUSE[@]} -gt 0 ]; then
  echo "REFUSED: fix the items above and re-run." >&2
  exit 1
fi

# ------------------------------------------------------------------ apply
log() { printf '%s %s\n' "$(date '+%Y-%m-%dT%H:%M:%S')" "$*" >> "$LOG"; }
log "BEGIN phases=${PHASES[*]} moves=$n_todo relinks=$n_repair"
for item in "${TODO[@]}"; do
  IFS='|' read -r ph src dst <<< "$item"
  mkdir -p -- "$(dirname "$dst")"
  if [ -e "$src" ] && [ ! -L "$src" ]; then
    if exists "$dst"; then log "ABORT destination appeared: $dst"; echo "destination appeared: $dst" >&2; exit 1; fi
    mv -T -- "$src" "$dst"
    log "MOVE [$ph] $src -> $dst"
  fi
  linkdir=$(cd -P -- "$(dirname "$src")" && pwd)
  rel=$(realpath --relative-to="$linkdir" -- "$(phys "$dst")")
  ln -sT -- "$rel" "$src"   # -T: fail if something recreated the old path, never link inside it
  if [ "$(phys "$src")" != "$(phys "$dst")" ]; then log "ABORT link check failed: $src"; echo "link check failed: $src" >&2; exit 1; fi
  log "LINK [$ph] $src -> $rel"
  echo "  moved+linked $(t "$src")"
done
log "END"
echo "== done. Log: $(t "$LOG"). Check: python3 -I gym/scripts/inventory.py | diff - <previous output>"
