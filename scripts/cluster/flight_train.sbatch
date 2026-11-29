#!/bin/bash
#SBATCH --job-name=swarm-flight
#SBATCH --cpus-per-task=128
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%j.out
# Train the learned under-canopy flight controller (swarmsearch/learned_flight.py, scripts/train_flight.py):
# velocity commands from the depth camera, its memory of what it has seen and the map route, in real
# worlds with what the map lacks, wind, and camera or GPS navigation. Validation every 20 iterations on
# 200 held-out flights (east half of the site, other real-world draws), against the current method (map
# route + stop and re-plan) and the same method with the controller's clearances. Re-submitting resumes.
#   sbatch -A <account> scripts/cluster/flight_train.sbatch
#   F_ITERS=800 sbatch -A <account> scripts/cluster/flight_train.sbatch
source "$(dirname "$0")/common.sh" 2>/dev/null || source "$SLURM_SUBMIT_DIR/scripts/cluster/common.sh"
source scripts/cluster/realism.env
python -c "import skimage" 2>/dev/null || { echo "ERROR: scikit-image missing; on the login node run: source $VENV/bin/activate && pip install scikit-image" >&2; exit 1; }
F_ITERS=${F_ITERS:-500}
F_STEPS=${F_STEPS:-2048}            # steps per worker per iteration (0.1 s each)
OUT=${F_OUT:-$REAL_RUN/flight}
mkdir -p "$OUT"
python scripts/train_flight.py --iters "$F_ITERS" --workers $(( CPUS - 8 )) --steps "$F_STEPS" --threads 8 \
  --minibatch 8192 --val-every 20 --val-flights 200 --train-truths 1 2 3 4 5 --val-truths 11 12 --resume --out "$OUT"
python scripts/train_flight.py --eval-only --workers $(( CPUS - 8 )) --val-flights 200 --val-truths 11 12 \
  --train-truths 1 --out "$OUT"
