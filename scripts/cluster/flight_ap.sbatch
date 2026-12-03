#!/bin/bash
#SBATCH --job-name=swarm-flightap
#SBATCH --cpus-per-task=128
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%j.out
# Retrain the learned flight controller against ArduPilot's response (swarmsearch/learned_flight.py, AP_FIT:
# fitted to SITL flights by scripts/real_site/fit_autopilot.py). In training each flight draws an autopilot
# around the fit (constants x U(0.6, 1.4), send delay U(0, 100 ms); 10% the first training model); the
# controller also sees its three earlier commands; collisions cost 40 instead of 20; validation (200
# held-out flights, on the fit with a 60 ms send delay) picks best.pt by close - 5 x collided.
# F_INIT set: fine-tune that checkpoint (default the first controller); F_INIT=none: from scratch.
#   sbatch -A <account> scripts/cluster/flight_ap.sbatch
#   F_INIT=none F_ITERS=500 F_OUT=runs/realism/flight_ap0 sbatch -A <account> scripts/cluster/flight_ap.sbatch
source "$(dirname "$0")/common.sh" 2>/dev/null || source "$SLURM_SUBMIT_DIR/scripts/cluster/common.sh"
source scripts/cluster/realism.env
F_ITERS=${F_ITERS:-300}
F_STEPS=${F_STEPS:-2048}
F_INIT=${F_INIT:-$REAL_RUN/flight/best.pt}
OUT=${F_OUT:-$REAL_RUN/flight_ap}
mkdir -p "$OUT"
INIT=()
if [ "$F_INIT" != none ]; then
  [ -f "$F_INIT" ] || { echo "ERROR: $F_INIT missing (the first controller's weights)" >&2; exit 1; }
  INIT=(--init "$F_INIT")
fi
AP=(--autopilot fit --hist 3 --collide-pen 40 --col-weight 5)
python scripts/train_flight.py --iters "$F_ITERS" --workers $(( CPUS - 8 )) --steps "$F_STEPS" --threads 8 \
  --minibatch 8192 --val-every 20 --val-flights 200 --train-truths 1 2 3 4 5 --val-truths 11 12 "${AP[@]}" \
  "${INIT[@]}" --resume --out "$OUT"
python scripts/train_flight.py --eval-only --workers $(( CPUS - 8 )) --val-flights 200 --val-truths 11 12 \
  --train-truths 1 "${AP[@]}" --out "$OUT"
