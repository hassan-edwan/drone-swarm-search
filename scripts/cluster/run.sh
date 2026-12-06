#!/bin/bash
# (Re)start the current cluster runs: update the code, then submit each job that is not already queued or
# running and has not finished. Training jobs resume from their last checkpoint.
#   bash scripts/cluster/run.sh                     # account msml642-class
#   ACCOUNT=other bash scripts/cluster/run.sh
#   JOBS="flight" bash scripts/cluster/run.sh       # only some of: flight flightap flightap0 hardtrain hard sitl joint
set -uo pipefail
ACCOUNT=${ACCOUNT:-msml642-class}
JOBS=${JOBS:-"joint"}
HERE="$(cd "$(dirname "$0")" && pwd)"
cd "$HERE/../.." || exit 1
REAL_RUN=${REAL_RUN:-runs/realism}

# 1. the latest code (one passphrase)
if ! ssh-add -l >/dev/null 2>&1; then
  eval "$(ssh-agent -s)" >/dev/null && ssh-add && trap 'ssh-agent -k >/dev/null 2>&1' EXIT
fi
BRANCH=${CODE_BRANCH:-claude/amazing-sagan-94egt2}
git fetch -q origin "$BRANCH" && git merge --ff-only -q FETCH_HEAD && git log -1 --format='code: %h %s' \
  || echo "WARNING: could not update the code; submitting what is here"

# 2. packages the jobs need (login node: compute nodes may have no internet)
VENV=${VENV:-$HOME/drone-swarm-search/.venv}
[ -d .venv ] && VENV=$PWD/.venv
"$VENV/bin/python" -c "import skimage" 2>/dev/null || "$VENV/bin/python" -m pip install -q scikit-image

# 3. submit what is not queued, running or finished
queued=$(squeue --me -h -o "%j" 2>/dev/null)
submit() {  # name, script, finished-marker, [sbatch options]
  local name=$1 script=$2 done_file=$3
  shift 3
  if grep -qx "$name" <<<"$queued"; then echo "$name: already queued or running"; return; fi
  if [ -f "$done_file" ]; then echo "$name: finished ($done_file); delete it to run again"; return; fi
  echo -n "$name: "; sbatch -A "$ACCOUNT" -J "$name" "$@" "scripts/cluster/$script"
}
for j in $JOBS; do
  case $j in
    flight)    submit swarm-flight flight_train.sbatch "$REAL_RUN/flight/compare.json" ;;
    flightap)  submit swarm-flightap flight_ap.sbatch "$REAL_RUN/flight_ap/compare.json" ;;
    flightap0) submit swarm-flightap0 flight_ap.sbatch "$REAL_RUN/flight_ap0/compare.json" \
                 --export=ALL,F_INIT=none,F_ITERS=500,F_OUT=$REAL_RUN/flight_ap0 ;;
    sitl)      submit swarm-sitlflight sitl_flight.sbatch "$REAL_RUN/sitl_flight/summary.md" ;;
    hardtrain) submit swarm-hardtrain realism_hardtrain.sbatch "${H_OUT:-$REAL_RUN/hardtrain}/compare.json" ;;
    hard)      submit swarm-hard realism_hard.sbatch "$REAL_RUN/hard/hard.json" ;;
    joint)     submit swarm-joint joint.sbatch "$REAL_RUN/joint/joint.json" ;;
    *) echo "unknown job $j (flight, flightap, flightap0, hardtrain, hard, sitl, joint)" ;;
  esac
done
echo; squeue --me -o "%.10i %.16j %.8T %.10M %.10l %R" 2>/dev/null
echo "progress and results: bash scripts/cluster/sync.sh"
