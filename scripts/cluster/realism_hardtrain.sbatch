#!/bin/bash
#SBATCH --job-name=swarm-hardtrain
#SBATCH --cpus-per-task=128
#SBATCH --time=14:00:00
#SBATCH --output=logs/%x-%j.out
# Train the target policy for the real world: from a tuning member (default member 4) with its settings,
# on a mix where half the missions have the hard-reality effects (cases 1-6, docs/ASSUMPTIONS.md) and a
# third have wrong detection rates with the map calibrated. A stronger hold on the rule than member 4's
# (the longer run drifted away from it after about 120 iterations); best.pt is the best validation
# (paired with the rule on the same mix). Then a paired comparison on the hard and the usual conditions.
# Re-submitting resumes training from the last checkpoint.
#   sbatch -A <account> scripts/cluster/realism_hardtrain.sbatch
#   H_ITERS=300 sbatch -A <account> scripts/cluster/realism_hardtrain.sbatch
source "$(dirname "$0")/common.sh" 2>/dev/null || source "$SLURM_SUBMIT_DIR/scripts/cluster/common.sh"
source scripts/cluster/realism.env
FROM=${FROM:-$REAL_RUN/pbt/m04}
H_ITERS=${H_ITERS:-240}            # about 10 h at about 140 s an iteration on 128 cores
H_LR_SCALE=${H_LR_SCALE:-0.75}
H_KL=${H_KL:-0.03}                 # hold towards the rule (member 4: about 0.01)
H_HARD=${H_HARD:-0.5}
H_POD=${H_POD:-0.33}
OUT=${H_OUT:-$REAL_RUN/hardtrain}
# member 4's weights: in the tuning run, or the copy the long run kept (start.pt)
[ -f "$FROM/model.pt" ] || [ ! -f "$REAL_RUN/long_m04/start.pt" ] || [ "$FROM" != "$REAL_RUN/pbt/m04" ] || FROM=$REAL_RUN/long_m04
W=$FROM/model.pt; [ "$(basename "$FROM")" = long_m04 ] && W=$FROM/start.pt
[ -f "$W" ] && [ -f "$FROM/hp.json" ] || { echo "ERROR: no weights / hp.json in $FROM (in $PWD)" >&2; exit 1; }
mkdir -p "$OUT"
[ -f "$OUT/start.pt" ] || cp "$W" "$OUT/start.pt"
[ -f "$OUT/hp.json" ] || cp "$FROM/hp.json" "$OUT/hp.json"
HP=$(python - "$OUT/hp.json" "$H_LR_SCALE" "$H_KL" <<'PY'
import json, sys
hp = json.load(open(sys.argv[1]))
hp["lr"] = hp["lr"] * float(sys.argv[2])
hp["kl_rule"] = float(sys.argv[3])
print(" ".join(f"--{k.replace('_', '-')} {v}" for k, v in hp.items()))
PY
)
echo "start: $FROM  settings: $HP  hard share: $H_HARD  wrong-detection share: $H_POD  out: $OUT"

python scripts/train_targets.py --field wilderness urban --init "$OUT/start.pt" --iters "$H_ITERS" \
  --episodes "$T_EPISODES" --workers $(( CPUS - 8 )) --threads 8 --val-every 20 --val-episodes "$T_VAL_EPISODES" \
  --hard-share "$H_HARD" --pod-share "$H_POD" $HP --resume --out "$OUT"

# The rule, the starting model, and the best and last of this run, on the same missions.
M=(rule "targets:$OUT/start.pt" "targets:$OUT/best.pt" "targets:$OUT/model.pt")
python scripts/paired_eval.py --methods "${M[@]}" \
  --conditions wild_hard_reality urban_hard_reality real_catoctin_hard_reality flood_mix_heldout \
  --episodes "$T_EVAL_EPISODES" --workers "$CPUS" --out "$OUT/compare_hard.json"
python scripts/paired_eval.py --methods "${M[@]}" --conditions $T_CONDITIONS \
  --episodes "$T_EVAL_EPISODES" --workers "$CPUS" --out "$OUT/compare.json"
