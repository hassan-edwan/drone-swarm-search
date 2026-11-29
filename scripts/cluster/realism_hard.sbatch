#!/bin/bash
#SBATCH --job-name=swarm-hard
#SBATCH --cpus-per-task=128
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x-%j.out
# Evaluation only (no training): detection rates that are wrong and a calibrated detector (S1b), and the
# hard-reality conditions (cases 1-6, docs/ASSUMPTIONS.md "Hard reality"). Same missions for every method.
#   sbatch -A <account> scripts/cluster/realism_hard.sbatch
#   POLICY=runs/realism/long_m04/best.pt H_EPISODES=200 sbatch -A <account> scripts/cluster/realism_hard.sbatch
source "$(dirname "$0")/common.sh" 2>/dev/null || source "$SLURM_SUBMIT_DIR/scripts/cluster/common.sh"
source scripts/cluster/realism.env
POLICY=${POLICY:-$REAL_RUN/pbt/m04/model.pt}   # the learned target policy to test (default: tuning member 4)
H_EPISODES=${H_EPISODES:-300}
OUT=${H_OUT:-$REAL_RUN/hard}
mkdir -p "$OUT"
[ -f "$POLICY" ] || [ ! -f "$REAL_RUN/long_m04/start.pt" ] || POLICY=$REAL_RUN/long_m04/start.pt  # member 4, as kept
[ -f "$POLICY" ] || { echo "ERROR: no policy at $POLICY (in $PWD)" >&2; exit 1; }
cp "$POLICY" "$OUT/policy.pt"   # keep the weights tested (the long run may overwrite its files)
P="$OUT/policy.pt"

# 1. Wrong detection rates: the rule with the assumed curves, after calibration, learning further, the
#    upper bound; and the learned policy with the assumed curves and calibrated.
python scripts/paired_eval.py --methods rule rule_calib rule_calib_learn rule_podoracle "targets:$P" "targets:$P@calib" \
  --conditions wild_pod_wrong urban_pod_wrong flood_pod_wrong real_catoctin_pod_wrong \
  --episodes "$H_EPISODES" --workers "$CPUS" --out "$OUT/pod.json"

# 2. Hard reality: all six effects together (three worlds), then one at a time (wilderness).
python scripts/paired_eval.py --methods rule "targets:$P" \
  --conditions wild_hard_reality urban_hard_reality real_catoctin_hard_reality \
    wild_hr_prior wild_hr_hidden wild_hr_stealth wild_hr_heli wild_hr_outside wild_hr_reports \
  --episodes "$H_EPISODES" --workers "$CPUS" --out "$OUT/hard.json"
