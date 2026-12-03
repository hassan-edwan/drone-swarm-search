#!/bin/bash
# Progress of the target-policy training runs (realism_long.sbatch: runs/realism/long_*;
# realism_hardtrain.sbatch: runs/realism/hardtrain*, e.g. hardtrain_kl01) and the evaluation-only job (realism_hard.sbatch:
# runs/realism/hard): queue state, iteration and time left, every validation against the rule, comparisons.
#   bash scripts/cluster/long_status.sh            # everything
#   bash scripts/cluster/long_status.sh 400        # if you set L_ITERS to something other than 400
cd "$(cd "$(dirname "$0")/../.." && pwd)" || exit 1   # the checkout this script is in
echo "=== checkout: $PWD"
echo "=== queue"
squeue --me --name=swarm-long,swarm-hardtrain,swarm-hard,swarm-flight,swarm-flightap,swarm-flightap0,swarm-sitlflight -o "%.10i %.12j %.8T %.10M %.10l %R" 2>/dev/null || echo "(squeue not available)"
for D in runs/realism/long_*/ runs/realism/hardtrain*/; do
  D=${D%/}; [ -d "$D" ] || continue
  echo; echo "=== $D"
  case $D in
    */hardtrain*) TOTAL=${H_ITERS:-240}; JOB=swarm-hardtrain ;;
    *) TOTAL=${1:-${L_ITERS:-400}}; JOB=swarm-long ;;
  esac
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
  LOG=$(ls -t logs/$JOB-*.out 2>/dev/null | head -1)
  if [ -f "$D/compare.json" ] || [ -f "$D/compare_hard.json" ]; then
    echo "final comparison (done):"; [ -n "$LOG" ] && grep -A40 '^| Condition' "$LOG" | grep '^|\|missions'
  else
    echo "final comparison: not yet (runs after training)"
  fi
  if [ -n "$LOG" ]; then
    E=$(grep -iE 'error|traceback|killed|cancelled|time limit' "$LOG" | tail -3)
    [ -n "$E" ] && { echo "problems in $LOG:"; echo "$E"; }
  fi
done

D=runs/realism/hard
if [ -d "$D" ]; then
  echo; echo "=== $D (evaluation only)"
  LOG=$(ls -t logs/swarm-hard-*.out 2>/dev/null | head -1)
  for f in pod hard; do [ -f "$D/$f.json" ] && echo "$f.json: done" || echo "$f.json: not yet"; done
  [ -n "$LOG" ] && grep '^|\|missions' "$LOG"
  if [ -n "$LOG" ]; then
    E=$(grep -iE 'error|traceback|killed|cancelled|time limit' "$LOG" | tail -3)
    [ -n "$E" ] && { echo "problems in $LOG:"; echo "$E"; }
  fi
fi

for D in runs/realism/flight runs/realism/flight_ap runs/realism/flight_ap0; do
  [ -d "$D" ] || continue
  case $D in
    */flight)     J=swarm-flight;     N=500; W="learned flight controller" ;;
    */flight_ap)  J=swarm-flightap;   N=300; W="retrained against ArduPilot's response, from the first controller" ;;
    */flight_ap0) J=swarm-flightap0;  N=500; W="retrained against ArduPilot's response, from scratch" ;;
  esac
  echo; echo "=== $D ($W)"
  [ -f "$D/train_log.csv" ] && tail -1 "$D/train_log.csv" | awk -F, '{printf "iteration %s of %s, %s s so far; training flights: close %s, collided %s\n", $1, "'"$N"'", $12, $4, $5}'
  LOG=$(ls -t logs/$J-*.out 2>/dev/null | head -1)
  [ -n "$LOG" ] && grep -E "^  (planner|tight|it [0-9]+|learned) +all" "$LOG" | tail -8
  if [ -n "$LOG" ]; then
    E=$(grep -iE 'error|traceback|killed|cancelled|time limit' "$LOG" | tail -3)
    [ -n "$E" ] && { echo "problems in $LOG:"; echo "$E"; }
  fi
done

D=runs/realism/sitl_flight
if [ -d "$D" ]; then
  echo; echo "=== $D (learned flight controller with ArduPilot in the loop)"
  [ -f "$D/flights.jsonl" ] && echo "flights done: $(wc -l < "$D/flights.jsonl") of 1200 (3 methods x 200 flights x 2 winds)"
  for f in summary_model.md summary.md; do [ -f "$D/$f" ] && { echo "$f:"; grep '| all |' "$D/$f"; tail -n +3 "$D/$f" | grep -v '^|'; }; done
  LOG=$(ls -t logs/swarm-sitlflight-*.out 2>/dev/null | head -1)
  if [ -n "$LOG" ]; then
    tail -2 "$LOG" | grep flights
    E=$(grep -iE 'error|traceback|killed|cancelled|time limit' "$LOG" | tail -3)
    [ -n "$E" ] && { echo "problems in $LOG:"; echo "$E"; }
  fi
fi
