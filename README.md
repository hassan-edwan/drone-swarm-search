# Cooperative Drone Swarm Search

MSML642 project (Hassan Edwan). A team of drones searches for a missing person. The project builds a search
simulator that runs from a 2D grid world to real lidar-mapped forest flown with ArduPilot flight software,
and trains two learned components for it: a **search policy** that picks where each drone looks next, and a
**flight controller** that flies a drone under the trees to check an alert.

![A search for a lost hiker over the real Catoctin site](results/figures/real_site_demo.png)

## Results

| Question | Answer | Where |
|---|---|---|
| Does a learned swarm policy beat a fixed sweep? | Yes where there is something to learn: up to 2x faster to find 90% when survivors move or likely zones are known; a tie on pure coverage | [REPORT.md](docs/REPORT.md) §3 |
| Does it beat a strong hand-written rule on the same probability map? | By a little: tuned policy 4 is ahead in all five conditions, +1.9 points on average (300 paired missions each), including two real sites it never trained on | [PHASE4.md](docs/PHASE4.md), [REALISM.md](docs/REALISM.md) |
| What if the camera's detection rates are wrong? | Calibrating the detector before the search recovers what knowing the true rates is worth (up to +4.4 points) | [REALISM.md](docs/REALISM.md) |
| Real-world failure cases (people hidden or outside the area, airspace closures, wrong reports) | Cut the share found by a third; no learned policy beats the rule under them | [ASSUMPTIONS.md](docs/ASSUMPTIONS.md) "Hard reality" |
| Can a learned controller fly under the trees among unmapped obstacles? | Reaches the alert spot on 95% of 200 held-out flights, against 19% for map routes with stop and re-plan; 1% collide | [REALISM.md](docs/REALISM.md) §11 |
| ... with ArduPilot in the loop? | 87.5% reached, 9.5% collided at first; 2 to 4.5% collided after retraining against a fitted model of ArduPilot's response | [REALISM.md](docs/REALISM.md) §11 |
| Do the two learned parts together find more people? | No: at the real sites close looks almost never find the person, so the controller changes the share found by less than two standard errors, and the learned controllers lose more drones | [REALISM.md](docs/REALISM.md) §11 |

Reports: the Phase 1 report is [docs/REPORT.md](docs/REPORT.md); the final report (IEEE format) was submitted
separately, and its tables are reproduced by the commands below.

## Videos (`results/figures/`, GIFs in `results/figures/gif/`)

| Video | Shows |
|---|---|
| `real_site_demo.mp4`, `real_site_cameras.mp4` | A search over real terrain and imagery, and each drone's camera feed |
| `learned_flight.mp4` | One held-out flight under the trees: the current method, then the learned controller |
| `sitl_learned.mp4` | Learned-controller flights with ArduPilot SITL, seen from above |
| `avoid_realistic.mp4`, `avoid_demo.mp4` | Detect and avoid among trees and wires the map lacks |
| `field_wilderness.mp4`, `field_urban.mp4`, `field_flood.mp4` | The three field mission families |
| `field_base_sweep.mp4`, `field_base_rule.mp4`, `field_learned.mp4`, `field_drone_view.mp4` | One wilderness mission flown by the sweep, the rule and the learned policy |
| `all_models.mp4`, `flight_3d.mp4`, `camera_models.mp4`, `real_gaps.mp4` | The 2D grid world, 3D flight in PyBullet, the camera model, and the world disagreeing with the map |

## Setup

```bash
git clone https://github.com/hassan-edwan/drone-swarm-search && cd drone-swarm-search
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # CPU-only PyTorch is enough
python -m pytest                         # 117 tests, about 3 minutes on 4 cores
```

3D flight in PyBullet needs `pip install -r requirements-3d.txt` (Python 3.12 or older). The ArduPilot tests
need an ArduCopter SITL binary and `pymavlink`.

Exact tested versions (Python 3.12.3): `pip install -r requirements-lock.txt`.

**Weights used for the final report** are in `models/final/` (copied from the cluster's `hpc-results`
branch, `hpc/drone-swarm-search-p4/runs/realism/`):

| File | What it is | Cluster source |
|---|---|---|
| `search_policy_member4.pt` | Learned search policy (population-based tuning, member 4) | `pbt/m04/model.pt` (= `joint/policy.pt`) |
| `search_policy_member4_hp.json` | Its tuned settings (kl_rule, entropy, lr, gamma, look reward, counterfactual decisions, replay share) | `long_m04/hp.json` |
| `flight_controller_first.pt` | First learned flight controller | `flight/best.pt` |
| `flight_controller_ap_scratch.pt` | Retrained against ArduPilot's fitted response, from scratch | `flight_ap0/best.pt` |
| `flight_controller_ap_finetuned.pt` | Retrained against it, fine-tuned from the first | `flight_ap/best.pt` |

The recorded ArduPilot close-look flights used by the joint test are in `swarmsearch/close_looks.json`, and
ArduPilot's fitted response in `swarmsearch/autopilot_fit.json`. Older search models are in `models/`.

**External data.** The two real sites are in `sites/` (built from USGS 3DEP lidar, USDA NAIP, Microsoft US
Building Footprints and OpenStreetMap; `scripts/real_site/` re-downloads them, no keys needed). ArduPilot
SITL: `scripts/cluster/setup_realism.sh` downloads the official ArduCopter SITL build
(`firmware.ardupilot.org/Copter/stable/SITL_x86_64_linux_gnu/arducopter`).

**Seeds.** `paired_eval.py --episodes N` flies mission seeds 0 to N-1 for every method, so every
comparison is paired and repeatable. Flight-controller validation uses forest seeds (`--val-truths`) 11
and 12 on the east half of the hamlet site; training uses 1, 2, 3 on the west half.

## Reproducing the final report's tables

Each command flies the same mission seeds (0 to N-1) for every method. `--workers` is the number of CPU
processes; the cluster used 64 to 128. Smaller `--episodes` runs the same comparison faster, with more noise.

| Report table | Command |
|---|---|
| III. Grid world: MAPPO vs lawnmower | `python scripts/evaluate.py --models models/m1_infer_2m.pt --episodes 100` (no obstacles) and `python scripts/evaluate.py --models models/m2_2m.pt --m2 --episodes 100` (obstacles) |
| IV. Search: sweep, rule and learned policy, 5 conditions | `python scripts/paired_eval.py --methods rule sweep targets:models/final/search_policy_member4.pt --conditions wild_mix urban_mix flood_mix_heldout wild_real_catoctin wild_real_hamlet --episodes 300 --workers 8` |
| V. Hard reality (broken assumptions) | `python scripts/paired_eval.py --methods rule targets:models/final/search_policy_member4.pt --conditions wild_hard_reality urban_hard_reality real_catoctin_hard_reality wild_hr_prior wild_hr_hidden wild_hr_stealth wild_hr_heli wild_hr_outside wild_hr_reports --episodes 300 --workers 8` |
| VI. Wrong detection rates and calibration | `python scripts/paired_eval.py --methods rule rule_calib rule_calib_learn rule_podoracle targets:models/final/search_policy_member4.pt --conditions wild_pod_wrong urban_pod_wrong flood_pod_wrong real_catoctin_pod_wrong --episodes 300 --workers 8` |
| VII. Flight controller in ArduPilot SITL (needs the SITL binary) | `python scripts/real_site/sitl_learned.py --policy models/final/flight_controller_first.pt --ardupilot ~/ardupilot --flights 200 --winds 0.5 2.0 --out runs/sitl_first` (and the same with `flight_controller_ap_finetuned.pt`, `flight_controller_ap_scratch.pt`); without ArduPilot, `--backend model --model-ap fit` flies the fitted autopilot model |
| VIII. Both parts together (recorded close looks) | `python scripts/paired_eval.py --methods rule~planner rule~learned_first rule~learned_scratch rule~learned_tuned targets:models/final/search_policy_member4.pt~planner --conditions wild_real_hamlet wild_real_catoctin --episodes 300 --workers 8` |

Training, with the settings used (cluster jobs in `scripts/cluster/` hold the exact arguments):

```bash
# Search policy: PPO held near the rule, 8-member population-based tuning (realism_pbt.sbatch)
python scripts/pbt.py init --pop 8 --out runs/pbt
python scripts/train_targets.py --field wilderness urban --iters 25 --episodes 56 \
    $(python scripts/pbt.py args --member 0 --out runs/pbt) --out runs/pbt/m00   # one segment of one member
# Flight controller (flight_train.sbatch: 500 iterations), then retraining on ArduPilot's fitted response
python scripts/train_flight.py --iters 500 --workers 8 --steps 2048 --out runs/flight
python scripts/train_flight.py --iters 500 --workers 8 --steps 2048 --autopilot fit --hist 3 \
    --collide-pen 40 --out runs/flight_ap0
```

## More examples

```bash
# Search: the rule against a learned policy on the same missions (paired), e.g. the two real sites
python scripts/paired_eval.py --methods rule targets:runs/realism/joint/policy.pt \
    --conditions wild_real_catoctin wild_real_hamlet --episodes 300 --workers 8

# Search with every close look flown as a recorded ArduPilot flight of a controller (method~controller)
python scripts/paired_eval.py --methods rule~planner rule~learned_tuned \
    --conditions wild_real_hamlet --episodes 300 --workers 8

# Flight controller: train (small local run), then compare with the current method on 200 held-out flights
python scripts/train_flight.py --iters 50 --workers 4 --steps 1024 --out runs/flight
python scripts/train_flight.py --eval-only --out runs/flight --val-flights 200

# The same flights with ArduPilot SITL in the loop (or --backend mock to check without ArduPilot)
python scripts/real_site/sitl_learned.py --policy runs/flight/best.pt --ardupilot ~/ardupilot \
    --flights 200 --winds 0.5 2.0 --slots 3 --out runs/sitl_flight

# Fit ArduPilot's response from logged SITL flights (sitl_learned.py --log-steps)
python scripts/real_site/fit_autopilot.py --flights runs/realism/sitl_fit/flights.jsonl
```

The full-size runs were made on the UMD Zaratan cluster with the jobs in `scripts/cluster/`
(`run.sh` submits them, `push_results.sh` pushes their results to the `hpc-results` branch); see
[docs/PHASE2.md](docs/PHASE2.md) for setup.

| Result | Cluster job |
|---|---|
| Search policy training and tuning | `realism_targets.sbatch`, `realism_pbt.sbatch`, `realism_long.sbatch` |
| Wrong detection rates, failure cases | `realism_hard.sbatch` |
| Flight controller | `flight_train.sbatch`; retraining against ArduPilot's response: `flight_ap.sbatch` |
| Search and close-look flights together | `joint.sbatch` |

## Layout

```
swarmsearch/
  env.py, scenario.py, belief.py, mappo.py, ...   2D grid world, MAPPO / IPPO (Phase 1; docs/GRID_WORLD.md)
  sim3d.py                                        3D flight of the 2D mission (PyBullet or point mass)
  field/          field environment: wilderness, urban, flood; terrain, people, sensing, evidence
  baselines.py    lawnmower sweep and the rule (BeliefGreedy)
  targets.py, targets_train.py   the learned search policy (chooses each drone's next target) and its training
  planner.py      rollout planners
  learned_flight.py              the learned under-canopy flight controller, its tasks and the route planner
  world3d.py, flight3d.py, fly_exec.py   3D obstacle worlds from lidar and flight through them
  autopilot_fit.json, close_looks.json   ArduPilot's fitted response; recorded close-look flights
scripts/
  paired_eval.py, train_targets.py, train_flight.py, evaluate.py, eval_realism.py
  real_site/      building the real sites, ArduPilot SITL, autopilot fit, renders
  cluster/        Slurm jobs and helpers for Zaratan
sites/            the two real sites (Catoctin, hamlet): terrain, canopy, 3D worlds
docs/             reports and records (below)
tests/
```

## Documentation

| File | Contents |
|---|---|
| [docs/REPORT.md](docs/REPORT.md) | Phase 1 report |
| [docs/REALISM.md](docs/REALISM.md) | Every realism step and result: detection under trees, real sites, 3D obstacles, ArduPilot, the flight controller, the joint test |
| [docs/ASSUMPTIONS.md](docs/ASSUMPTIONS.md) | What the simulator assumes, the evidence for it, and the hard-reality cases |
| [docs/MISSIONS.md](docs/MISSIONS.md) | The named evaluation conditions |
| [docs/PHASE2.md](docs/PHASE2.md), [PHASE3.md](docs/PHASE3.md), [PHASE4.md](docs/PHASE4.md) | Training at scale, attempts to beat the rule, and the changes from the literature |
| [docs/GRID_WORLD.md](docs/GRID_WORLD.md) | The 2D grid world and 3D flight in detail (milestones M1 to M8) |
| [docs/DEMO.md](docs/DEMO.md) | The real-site demo videos |
