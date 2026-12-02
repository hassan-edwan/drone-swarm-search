#!/bin/bash
#SBATCH --job-name=swarm-sitlflight
#SBATCH --cpus-per-task=128
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x-%j.out
# The learned under-canopy flight controller (runs/realism/flight/best.pt) and the route planners
# flown with ArduPilot's copter firmware in the loop (scripts/real_site/sitl_learned.py): the same 200
# held-out flights as flight_train.sbatch, in two winds under the crowns. Re-submitting skips flights
# already done. Results: $REAL_RUN/sitl_flight/summary.md (and summary_model.md: the training model
# of the autopilot on the same flights, for reference).
#   sbatch -A <account> scripts/cluster/sitl_flight.sbatch
source "$(dirname "$0")/common.sh" 2>/dev/null || source "$SLURM_SUBMIT_DIR/scripts/cluster/common.sh"
source scripts/cluster/realism.env
OUT=${S_OUT:-$REAL_RUN/sitl_flight}
POLICY=${S_POLICY:-$REAL_RUN/flight/best.pt}
[ -f "$POLICY" ] || { echo "ERROR: no $POLICY (run flight_train.sbatch first)" >&2; exit 1; }
python -c "import skimage" 2>/dev/null || pip install -q scikit-image
python -c "import pymavlink" 2>/dev/null || pip install -q pymavlink
# ArduCopter SITL: this checkout's tools, the main checkout's, ~/ardupilot; else download the official build
for d in "$ARDUPILOT" "$HOME/drone-swarm-search/tools/ardupilot" "$HOME/ardupilot"; do
  [ -x "$d/arducopter" ] && [ -f "$d/copter.parm" ] && { ARDUPILOT=$d; break; }
done
if [ ! -x "$ARDUPILOT/arducopter" ]; then
  mkdir -p "$ARDUPILOT"
  curl -fsSL -o "$ARDUPILOT/arducopter" https://firmware.ardupilot.org/Copter/stable/SITL_x86_64_linux_gnu/arducopter
  chmod +x "$ARDUPILOT/arducopter"
  curl -fsSL -o "$ARDUPILOT/copter.parm" \
    https://raw.githubusercontent.com/ArduPilot/ardupilot/master/Tools/autotest/default_params/copter.parm
fi
echo "ArduPilot: $ARDUPILOT"; "$ARDUPILOT/arducopter" --help 2>&1 | head -1 || true
mkdir -p "$OUT"
python scripts/real_site/sitl_learned.py --backend model --policy "$POLICY" --flights 200 --slots $(( CPUS - 8 )) --out "$OUT"
python scripts/real_site/sitl_learned.py --backend sitl --policy "$POLICY" --flights 200 --winds 0.5 2.0 \
  --slots $(( CPUS / 2 )) --speedup "${S_SPEEDUP:-4}" --ardupilot "$ARDUPILOT" --workdir "${TMPDIR:-/tmp}/sitl_$SLURM_JOB_ID" --out "$OUT"
