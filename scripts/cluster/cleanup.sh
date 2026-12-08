#!/bin/bash
# Free space in the cluster home directory (quota 9.8 GB): keep only what the next run, the joint evaluation
# (scripts/cluster/joint.sbatch), needs, and delete everything else in the home directory.
#
#   bash ~/drone-swarm-search-p4/scripts/cluster/cleanup.sh          # list what would be deleted, with sizes
#   bash ~/drone-swarm-search-p4/scripts/cluster/cleanup.sh --yes    # delete it
#
# Kept:
#   ~/drone-swarm-search-p4      the code the jobs run from, its sites/ data and small result files
#   ~/drone-swarm-search/.git    the git data that checkout uses (it is a worktree of this one)
#   one Python environment       ~/drone-swarm-search-p4/.venv, or ~/drone-swarm-search/.venv if that is the one used
#   the search policy and flight controllers the evaluation and later checks use (KEEP below)
#   settings: ~/.ssh, ~/.bashrc and other dot files (except caches), and ~/scratch (its own quota)
# Deleted: everything else at the top of the home directory, caches, the rest of ~/drone-swarm-search,
# and files over 5 MB under runs/, logs/ and tools/ in the -p4 checkout (checkpoints, rollouts, videos).
# Result files under 5 MB stay, so earlier results can still be pushed (push_results.sh skips bigger ones).
set -uo pipefail
YES=${1:-}
P4=$HOME/drone-swarm-search-p4
MAIN=$HOME/drone-swarm-search
KEEP='/pbt/m04/model.pt$|/long_m04/start.pt$|/flight/best.pt$|/flight_ap/best.pt$|/flight_ap0/best.pt$|/joint/policy.pt$'
[ -d "$P4" ] || { echo "ERROR: $P4 not found; nothing deleted" >&2; exit 1; }

list=()
add() { if [ -e "$1" ] || [ -L "$1" ]; then list+=("$1"); fi; }

# 1. caches
for d in .cache .npm .conda/pkgs .local/share/Trash; do add "$HOME/$d"; done

# 2. everything else at the top of the home directory (not dot files)
for f in "$HOME"/*; do
  case "$(basename "$f")" in drone-swarm-search|drone-swarm-search-p4|scratch) ;; *) add "$f" ;; esac
done

# 3. the main checkout: only its git data (and its Python environment, if the jobs use it) are needed
venv_main=no
[ -d "$P4/.venv" ] || venv_main=yes
if [ -d "$MAIN" ]; then
  for f in "$MAIN"/* "$MAIN"/.[!.]*; do
    case "$(basename "$f")" in .git) ;; .venv) [ $venv_main = yes ] || add "$f" ;; *) add "$f" ;; esac
  done
fi

# 4. big files in the -p4 checkout's outputs
for d in runs logs tools; do
  [ -d "$P4/$d" ] || continue
  while IFS= read -r -d '' f; do
    grep -qE "$KEEP" <<<"$f" || add "$f"
  done < <(find "$P4/$d" -type f -size +5M -print0 2>/dev/null)
done

if [ ${#list[@]} -eq 0 ]; then echo "nothing to delete"; quota -s 2>/dev/null; exit 0; fi
du -sh "${list[@]}" 2>/dev/null | sort -h
echo "----"
du -sch "${list[@]}" 2>/dev/null | tail -1
echo "kept: $P4 (code, sites, small results), $MAIN/.git$([ $venv_main = yes ] && echo ", $MAIN/.venv"), $( [ $venv_main = no ] && echo "$P4/.venv, ")policy and controller weights, dot files, ~/scratch"
if [ "$YES" != "--yes" ]; then
  echo; echo "Nothing deleted. To delete the above: bash $0 --yes"
  exit 0
fi
rm -rf -- "${list[@]}"
echo "deleted ${#list[@]} items"
quota -s 2>/dev/null
