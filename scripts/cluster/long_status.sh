#!/bin/bash
# Progress of the long target-policy run(s) (scripts/cluster/realism_long.sbatch):
# queue state, iteration and time left, every validation against the rule, and the final comparison.
#   bash scripts/cluster/long_status.sh            # all runs in runs/realism/long_*
#   bash scripts/cluster/long_status.sh 400        # if you set L_ITERS to something other than 400
TOTAL=${1:-${L_ITERS:-400}}
cd "${SWARM_DIR:-$(cd "$(dirname "$0")/../.." && pwd)}" || exit 1
echo "=== queue"
squeue --me --name=swarm-long -o "%.10i %.12j %.8T %.10M %.10l %R" 2>/dev/null || echo "(squeue not available)"
for D in runs/realism/long_*/; do
  D=${D%/}; [ -d "$D" ] || { echo "no runs/realism/long_* yet"; exit 0; }
  echo; echo "=== $D"
  TL=$D/train_log.csv; VL=$D/val_log.csv
  if [ -f "$TL" ] && [ "$(wc -l < "$TL")" -gt 1 ]; then
    python3 - "$TL" "$TOTAL" <<'PY'
import csv, sys
rows = list(csv.DictReader(open(sys.argv[1]))); total = int(sys.argv[2])
it, secs = int(rows[-1]["iter"]), float(rows[-1]["secs"])
recent = rows[-10:]
per = (float(recent[-1]["secs"]) - float(recent[0]["secs"])) / max(1, len(recent) - 1) if len(recent) > 1 else secs / max(1, it)
left = (total - it) * per
found = sum(float(r["found"]) for r in recent) / len(recent)
print(f"iteration {it}/{total} ({100*it/total:.0f}%), {per:.0f} s per iteration, "
      f"about {left/3600:.1f} h of training left; share found in training (last 10): {found:.2f}")
print(f"last row: kl_rule {rows[-1]['kl_rule']}  entropy {rows[-1]['ent']}")
PY
  else
    echo "training not started yet"
  fi
  if [ -f "$VL" ] && [ "$(wc -l < "$VL")" -gt 1 ]; then
    echo "validation (vs rule in points, ± one standard error; iteration 0 = the starting model):"
    python3 - "$VL" <<'PY'
import csv, sys
rows = [r for r in csv.DictReader(open(sys.argv[1])) if r.get("vs_rule") not in ("", "nan", None)]
best = max(rows, key=lambda r: float(r["score"]))
for r in rows:
    mark = "  <- best (best.pt)" if r is best else ""
    print(f"  iter {int(r['iter']):4d}: {100*float(r['vs_rule']):+5.1f} ± {100*float(r['vs_rule_se']):.1f}{mark}")
PY
  fi
  LOG=$(ls -t logs/swarm-long-*.out 2>/dev/null | head -1)
  if [ -f "$D/compare.json" ]; then
    echo "final comparison (done):"; [ -n "$LOG" ] && grep -A40 '^| Condition' "$LOG" | grep '^|\|missions'
  else
    echo "final comparison: not yet (runs after training)"
  fi
  if [ -n "$LOG" ]; then
    E=$(grep -iE 'error|traceback|killed|cancelled|time limit' "$LOG" | tail -3)
    [ -n "$E" ] && { echo "problems in $LOG:"; echo "$E"; }
  fi
done
