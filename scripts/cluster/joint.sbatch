#!/bin/bash
#SBATCH --job-name=swarm-joint
#SBATCH --cpus-per-task=128
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out
# The two learned parts together: full searches on the two real sites in which the search method (the rule,
# or the learned target policy) picks where to look, and every close look under the crowns is flown as a
# recorded ArduPilot SITL flight of one controller (swarmsearch/close_looks.json): the fixed-time model,
# the current method (map route, stop and re-plan), the first learned controller, and the two retrained
# ones. Same missions for every method.
#   sbatch -A <account> scripts/cluster/joint.sbatch
source "$(dirname "$0")/common.sh" 2>/dev/null || source "$SLURM_SUBMIT_DIR/scripts/cluster/common.sh"
source scripts/cluster/realism.env
POLICY=${POLICY:-$REAL_RUN/pbt/m04/model.pt}   # tuning member 4, the recommended search policy
J_EPISODES=${J_EPISODES:-300}
OUT=${J_OUT:-$REAL_RUN/joint}
mkdir -p "$OUT"
[ -f "$POLICY" ] || [ ! -f "$REAL_RUN/long_m04/start.pt" ] || POLICY=$REAL_RUN/long_m04/start.pt
[ -f "$POLICY" ] || { echo "ERROR: no policy at $POLICY (in $PWD)" >&2; exit 1; }
cp "$POLICY" "$OUT/policy.pt"
P="$OUT/policy.pt"
M=()
for s in rule "targets:$P"; do
  M+=("$s" "$s~planner" "$s~learned_first" "$s~learned_scratch" "$s~learned_tuned")
done
python scripts/paired_eval.py --methods "${M[@]}" --conditions wild_real_hamlet wild_real_catoctin \
  --episodes "$J_EPISODES" --workers "$CPUS" --out "$OUT/joint.json" | tee "$OUT/joint.md"
