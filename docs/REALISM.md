# Making the simulator closer to real operations

Changes made to move the simulator toward something that transfers to a real
search, and what each one does to the results.

## 1. Drones are always in contact

Assumption: every drone is always in contact with the command post (cellular,
satellite or a mesh). `FieldScenario.always_linked = True` is the default:
one radio group with the base every step, no returns to regain contact. The
earlier radio model (line-of-sight range, terrain shadowing, link losses) is
still available with `always_linked=False`, and the two radio-limited
conditions (`wild_hard_radio`, `urban_radio`) keep it.

Consequence: the one place where learning beat the rule in Phase 2 (a short
radio range) no longer applies by default.

## 2. Detection under trees, from measured visibility (thermal and colour)

Each drone carries a colour and a thermal camera; the simulator uses
whichever detects better. Under trees, the old model kept thermal at 75% of
its open-ground rate even under full canopy, which the field literature does
not support. The new model (`canopy_model="visibility"`, the default) follows
what the field studies find:

- Detection from the air depends mainly on how much of the ground is
  visible through the canopy: its gap fraction, 1 - cover (thermal drone
  wildlife surveys in forest, *Ecological Informatics* 2023).
- Thermal needs only part of a warm body to show (factor gap^0.5); a
  colour camera needs more of the person and needs light (gap^1.2).
- Calibration: one pass at 40 m over dense leaf-on forest (cover 0.9) finds
  a person with thermal 15% of the time (colour 4%); open ground 73%
  (colour 85% by day). Thermal searches for carcasses in dense forest
  found under 25% (*Animals* 2025). Schedl et al. (2020, airborne optical
  sectioning) report that single-view thermal in dense forest is generally
  not workable, and found 38 of 42 hidden people only by combining many
  viewpoints. The simulator's per-direction hiding rewards looking again
  from a new side for the same reason.
- `canopy_model="linear"` reproduces the old model for earlier results.

### In standard SAR terms (`swarmsearch/field/sar.py`)

Effective sweep width W: the width of strip a single pass clears (as many
people found outside it as missed inside). Coverage = W × track length / area;
probability of detection for an area searched at coverage c is
POD = 1 - exp(-c) (39% at c = 0.5, 63% at 1, 86% at 2). Sweep widths of the
simulator's drone at cruise (10 m/s, motion blur, average sensor quality),
day (10:00, 15 °C) and night:

| Height | Footprint | Tree cover | Sensor | Day W (m) | Day km²/h | Night W (m) | Night km²/h |
|---|---|---|---|---|---|---|---|
| 40 m | 72 m | 0% | colour / thermal / both | 32 / 16 / 32 | 1.16 | 1 / 32 / 32 | 1.16 |
| 40 m | 72 m | 50% | both | 11 | 0.41 | 19 | 0.67 |
| 40 m | 72 m | 80% | both | 5 | 0.19 | 10 | 0.37 |
| 40 m | 72 m | 90% | both | 3 | 0.13 | 7 | 0.25 |
| 70 m | 126 m | 0% | both | 47 | 1.70 | 47 | 1.70 |
| 70 m | 126 m | 50% | both | 17 | 0.60 | 27 | 0.98 |
| 70 m | 126 m | 90% | both | 5 | 0.18 | 10 | 0.36 |
| 120 m | 216 m | 0% | both | 38 | 1.36 | 38 | 1.36 |
| 120 m | 216 m | 90% | both | 4 | 0.15 | 8 | 0.29 |

(`python -c "from swarmsearch.field import sar; print(sar.table())"` prints
every combination.) Two things stand out: at night thermal does all the
work, and in dense forest one drone clears well under 0.5 km² an hour at
any useful POD. That is why real teams combine drones with ground teams
under canopy, and why checking alerts from under the trees (section 4)
matters.

## 3. Real map layers

`scripts/real_site/` builds a site from public data (any US location):

- **Elevation and trees: USGS 3DEP lidar** (`lidar.py`, read straight from the
  public Entwine point tiles on AWS). Bare-earth elevation, crown height,
  and tree cover. This project (MD_Western_2_D21, 2021) was flown leaf-off,
  like most 3DEP lidar: the share of laser returns blocked by branches
  (70% at Catoctin) understates summer cover. The area under crowns (86%)
  is close to leaf-on cover, and is the default (`build_site.py --season`).
  The lidar does not label trees or buildings in this project (both
  "unclassified"), so buildings come from footprints.
- **Buildings: Microsoft US Building Footprints** (`buildings.py`), heights
  from the lidar.
- **Trails and roads: USGS National Transportation Dataset; lakes: National
  Hydrography Dataset** (`fetch_vectors.py`). Lost people tend to follow
  trails and roads. Streams are left to the simulator, which derives
  drainages from the elevation.
- `build_site.py` combines them into the simulator's world.

Two sites: `sites/catoctin` (Catoctin Mountain Park, 11.6 km, sized for a
lost hiker) and `sites/catoctin_west` (3.2 km around a hamlet at the forest
edge: houses, fields, forest and 150 m of relief; 50 m search cells).

## 4. Checking alerts from under the trees

From 40 m above dense forest a drone still cannot see through the leaves, so
a second look from above changes little.

**When a check starts.** A drone at its lowest search height reaches an
unresolved alert where tree cover is at least 50%.

**What the drone does** (field env mode `under`):

- descends through a gap in the canopy;
- flies under the crowns, about 3 m off the ground, to the alerted spot
  (alerts are located to a few metres in the image);
- looks with nothing between camera and person, then climbs back out.

**Using the 3D planner where it is available.** On real sites with 3D flight
limits (section 5), the simulator takes the check's time and its chance of
getting within sight of the spot from the planner's routes for that cell
(`flight_limits.npz`), and skips cells where no route exists. Elsewhere it
charges a default: descent, about 100 m under the crowns at 2 m/s, and the
climb.

**Up close.** The detection chance is 0.9 (trunks and undergrowth can still
hide someone), and false alarms (animals, warm stumps) are easy to dismiss.

**Metrics:** `under_checks`, `under_finds`, `under_blocked`.

**Fix (2026-11-26).** The check used to start only if the low look itself
re-detected the alert, because that look marked the alert as resolved first.
So checks almost never happened (0.2 per mission). It now starts from any
alert still open when the drone arrives.

## 5. Flying through real obstacles in 3D (`swarmsearch/flight3d.py`)

The search runs on a coarse grid; `flight3d` turns each move into the path a
drone would fly, through obstacles at 1 m.

### What blocks the drone

- **Terrain:** bare-earth lidar elevation.
- **Trees:** crown top and bottom per square metre, from the lidar. There are
  7,051 individual trees in the 1.2 km core, with trunks under crown peaks
  (trunk radius 0.3 m).
- **Undergrowth and low branches at flying height:** lidar returns between
  1 and 5 m above the ground.
- **Buildings:** footprints with lidar roof heights; 1 m extra is kept for
  eaves.
- **Wires and towers** (`fetch_hazards.py` → `hazards.json`), each a band of
  blocked height above the ground:
  - FAA-registered obstacles (Digital Obstacle File) with their heights.
    Guyed towers block the whole cone of their guy wires, out to 0.8 of
    their height.
  - High-voltage lines (HIFLD): a corridor 15 m each side, blocked from 8 m
    to 45 m.
  - **Assumed** local power lines along every road, at 5–13 m within 6 m of
    the road. Rural distribution lines mostly follow roads, but they are not
    in public data.
  - **Assumed** service wires from the nearest road to each house, at
    3.5–8 m.

The hamlet site has 1 registered tower (61 m), a 138 kV line, 107 road
pieces and 185 service wires. The park site has 9 registered obstacles, the
tallest 118 m.

### Drone size and season

- **Size.** Clearances are edge to edge. A SAR quad is about 1.0 m across
  with propellers and 0.4 m tall; a small under-canopy drone is 0.4 m
  across. On top of the drone's size, 1 m is kept from trunks, buildings,
  crowns and wires.
- **Season.** The lidar was flown leaf-off. For a summer search (leaf-on,
  the default) the planner assumes:
  - any lidar return at flying height in a 3 × 3 m patch blocks it (instead
    of three or more);
  - crowns reach 2 m lower;
  - openings close by 1 m.

### How the drones move

- **Cruise:** at the search height, following the terrain. The drone stays
  at least 5 m (from its underside) above any crown, roof or wire band
  within 3 m, climbing early for what is ahead. Over the 138 kV line it
  climbs to 50 m.
- **Under the canopy:** 3 m off the ground at 2 m/s, within the free space
  above. The drone enters and leaves through an opening its half-span plus
  2 m (3 m in summer) wide, with nothing above it. The opening is chosen to
  make the whole trip quickest. Where the spot is deep in undergrowth, the
  planner reports how close it could get; more than 15 m away counts as
  "could not get close".

### What this means for the search grid (`flight_limits.py`)

- **Safe height per cell.** For every search cell: the lowest search height
  that clears its tallest crown, roof, wire or tower by 5 m. The simulator
  will not let a drone enter or descend below it, and makes the drone climb
  first. The rule never targets below it.
- **Hamlet site:** the tallest obstacle per 50 m cell has a median of 28 m
  (90% of cells under 37 m). So 15% of cells need the 70 m height (tall
  trees, the high-voltage line); none are no-fly.
- **Park site:** trees are taller (median 33 m per 181 m cell), so 40% of
  cells need 70 m.
- **Under-canopy checks** in the hamlet's forest cells (263 cells, 3 spots
  each) get within sight of the spot 25% of the time and take 44 s on
  average.
- **On sampled spots under the trees:** 60% are reachable leaf-off and 35%
  in summer. The limit is undergrowth and low branches, not trunk spacing:
  a small drone does no better than the SAR quad.

### Demo

`fly_mission.py` and `render_flight3d.py` produce
results/figures/flight3d_demo.mp4: wild_mix seed 103 on the hamlet site at
09:00 (a lost hunter, 3 drones, the rule).

- **The mission.** Drone 1 checks an alert from under the trees 10 s in: it
  descends through a gap, flies 21 m under the crowns and gets within 0.2 m
  of the hunter. The planned trip takes 53 s; the simulator charged 45 s.
  The hunter is confirmed at step 19.
- **Planner test after the mission (labelled in the video).** A route under
  the canopy to a spot near houses. Edge to edge, it passes 5.9 m from a
  house, 2.1 m from trunks, 5.2 m below crowns and 1.8 m from a service
  wire's band.
- **In the video,** wires are drawn as black lines at the middle of their
  assumed height band.

A realistic-looking version (`results/figures/avoid_realistic.mp4`, `--style realistic`, the default):
the same flight and the same world, with each object drawn as what it is and fitted to the simulator's
1 m voxels. Trees have trunks, branches and leaf clusters that fill exactly their foliage voxels; houses
have gable roofs and windows on their footprints; there are poles with crossarms and sagging wires; and
saplings, dead branches and felled trees are drawn as stems and sticks. The ground is leaf litter in the
forest and grass or gravel in the open. Nothing is drawn where the simulator has nothing, and nothing it
has is left out. Under the trees the follow camera chases at the drone's height instead of cutting the
canopy away.

## What the changes do to the results

`scripts/eval_realism.py`: the rule, 100 missions per row, the same missions
in every row (wild_mix scenarios, including the season, low cloud, wind and
failure draws of section 9). On the real sites the terrain, trees, trails
and lakes are real, with leaf-on or leaf-off cover by season; the hamlet
site also has the 3D flight limits and the executor's under-canopy
outcomes. All rows have drones always in contact. ± is one standard error.

| World | Variant | Found | Mean time to first find (min) | Under-canopy checks / mission | Finds from them | False alarms / mission | Drones lost: crashed / emergency landing / bird, per 100 missions |
|---|---|---|---|---|---|---|---|
| generated wilderness | old sensing | 32% ± 5% | 20 | 0.0 | 0 | 20.7 | 6 / 0 / 2 |
| generated wilderness | new sensing | 30% ± 4% | 20 | 0.0 | 0 | 20.2 | 9 / 0 / 1 |
| generated wilderness | new sensing + under-canopy checks | 30% ± 4% | 20 | 2.5 | 1 | 19.8 | 6 / 0 / 1 |
| real site (Catoctin, lidar) | old sensing | 14% ± 3% | 26 | 0.0 | 0 | 3.4 | 31 / 0 / 4 |
| real site (Catoctin, lidar) | new sensing | 8% ± 3% | 16 | 0.0 | 0 | 3.4 | 24 / 1 / 2 |
| real site (Catoctin, lidar) | new sensing + under-canopy checks | 10% ± 3% | 23 | 0.6 | 0 | 3.5 | 21 / 1 / 1 |
| real site (hamlet, lidar + 3D flight limits) | old sensing | 34% ± 5% | 18 | 0.0 | 0 | 105.8 | 4 / 6 / 6 |
| real site (hamlet, lidar + 3D flight limits) | new sensing | 28% ± 4% | 19 | 0.0 | 0 | 100.0 | 2 / 10 / 4 |
| real site (hamlet, lidar + 3D flight limits) | new sensing + under-canopy checks | 27% ± 4% | 15 | 23.2 | 0 | 86.8 | 3 / 11 / 7 |

- **Dense real forest is much harder.** In the park (86% leaf-on cover) the
  calibrated sensing finds 8–10% of people within the 90-minute mission,
  against 14% with the old model.
- **Drones lost.** About 20–30 per 100 missions in the park, against 5–10
  elsewhere. In 60 park missions, 8 of the 12 losses were failures or bird
  strikes with no open spot within reach (the same events at the hamlet
  are mostly emergency landings). 4 were empty batteries within two cells
  of the base on the way home: the return reserve was too thin. It is now
  12% of a battery (was 8%), not yet re-measured; the cluster job will. The
  failure (0–3% per drone-hour) and bird (1% per hour) rates are
  assumptions, and they drive this.
- **Under-canopy checks now happen, but do not find more people.** With the
  trigger fixed, drones make 3.4 checks per mission in generated wilderness,
  0.5 in the park and 26 at the hamlet. The hamlet has about 100 alerts per
  mission, mostly false alarms near houses and roads. They cut false alarms
  a little (105 → 92 per mission at the hamlet) but leave the share found
  unchanged: 2 finds from them in 300 missions. Each check costs about 45 s
  for a low chance of a real person. A cheaper filter (operator review
  first, a check only when the image is ambiguous) would likely help more
  than more checks.
- **Earlier results no longer apply.** The learned policies were trained
  under the old sensing and radio, so the rule (which needs no retraining)
  is used here; the cluster job retrains.

## 6. Autopilot in the loop: ArduPilot SITL

`scripts/real_site/sitl_fly.py` flies the planned 3D paths with ArduPilot's
copter firmware in software-in-the-loop: the real flight-control code with
simulated physics, sensors, GPS and wind (`SIM_WIND_SPD`, with turbulence),
one copter process per drone, over MAVLink, as a ground station or companion
computer would. Setup per copter: GUIDED mode, arm, take off, then position
targets.

- **A flyable clock.** The search grid moves one cell per step, diagonals and
  sprints included, with corners at full speed. Before flying, each path gets
  a speed profile a real quad can fly: at most 20 m/s (about what a SAR quad
  like the M30T is rated for), 4 m/s up, 3 m/s down, 4 m/s² of acceleration,
  slowing for sharp turns.
- **Path following.** The target sent to ArduPilot is a short way ahead of
  the closest point on the path: 1.5 s ahead in cruise, 0.6 s under the
  canopy. A copter that falls behind catches up along the path instead of
  cutting corners.
- **Checking the flown track.** It is checked against the lidar obstacles
  afterwards (SITL itself has no trees). SITL's ground is flat, so its home
  is put at the lowest terrain of the site; heights are compared with the
  real terrain.
- **Firmware note.** ArduCopter 4.7 renamed its speed and angle parameters
  to SI units (`WP_SPD` in m/s, `ATC_ANGLE_MAX` in degrees). The script
  reads every parameter back after setting it.

Demo mission (seed 103 on the hamlet site) plus the planner test:

| | Wind 5 m/s | Wind 10 m/s |
|---|---|---|
| Off the path, mean (worst drone) | 0.1–0.5 m (max 2.0 m) | 0.1–3.3 m (max 22 m) |
| Under the canopy: off the path / height, worst | 0.38 m / 0.47 m | 0.49 m / 0.31 m (test drone) |
| Closest flown: trunk / building / crown above | 3.0 / 5.1 / 3.2 m | 3.1 / 5.1 / 3.1 m |
| Extra time: flyable plan vs grid clock; ArduPilot on top | +13–39%; +4–28 s per drone | same; +33–91 s |

What this shows:

- **ArduPilot follows the under-canopy routes to within half a metre.** In
  10 m/s wind the cruise legs drift and lag much more; that is near the
  operating limit of small quads anyway.
- **The search grid's clock is optimistic.** Flown at real speeds, slowing
  for corners, the same moves take 13–39% longer. A grid policy should pay
  for diagonals, sprints and turns as the aircraft does. This is the clearest
  "sim-to-real" gap found so far.
- **A first batch run found one close call.** On two missions it found a
  flight passing 0.6 m under a crown: the crown-bottom estimate from leaf-off
  lidar is noisier than the undergrowth test the planner uses. The cluster
  run measures how often.

### Poor GPS under the canopy

Under dense crowns, consumer GPS loses satellites and suffers multipath.
`--gps degraded` (the default) switches the simulated receiver, while the
drone is below the crowns, to:

- 3 m of noise;
- 6 satellites;
- a slowly wandering offset of up to ±6 m (`SIM_GPS1_NOISE`, `_NUMSATS`,
  `_GLTCH_X/Y`; the glitch offsets are in degrees).

The copter flies on its own estimate. Clearances are computed from the TRUE
track (`SIMSTATE`), which is what hits a tree. `--gps good` stands for
navigating by camera there (visual-inertial odometry, as real under-canopy
drones do).

Demo mission and planner test, 5 m/s wind, SAR quad, leaf-on:

| Under the canopy | GPS only | Camera-based navigation |
|---|---|---|
| True track off the route, worst | 5.9 m | 0.6 m |
| GPS error, worst | 6.9 m | 0.5 m |
| Closest to trunks / crown above / wire band (edge to edge) | 1.7 / 2.9 / −1.0 m (inside the band) | 2.5 / 5.2 / 1.8 m |

On a second mission (seed 0), GPS only came within 0.2 m of a trunk and
went 1.8 m into a crown. With camera navigation the closest was 3.7 m.
**GPS-only flight under the canopy is not safe; it needs camera-based
navigation.** The cluster batch measures this over 100 missions.

## 7. Running at scale on Zaratan

Three independent jobs (scripts/cluster/realism_*.sbatch, settings in
realism.env):

| Job | What | Time on one 128-core node |
|---|---|---|
| realism_eval | the comparison table above with 500 missions per row | about 1–2 h |
| realism_sitl | 100 hamlet missions × winds 0, 5, 10 m/s × GPS-only and camera navigation under the canopy, in ArduPilot, each with a random under-canopy check | about 2–4 h |
| realism_surprises | map vs real world: 16 real-world draws × 100 under-canopy checks × 8 variants (sensing, navigation, wind, drone, snow) | about 1–2 h |
| realism_targets | retrain the target-choosing policy under the new defaults (400 iterations), then evaluate it against the rule on 5 conditions incl. both real sites | about 8–12 h |

On a login node, once (after `setup.sh`):

    bash scripts/cluster/setup_realism.sh           # pymavlink, laspy, scipy; ArduPilot SITL; full-density lidar
    bash scripts/cluster/submit_realism.sh -A msml642-class

Results: `runs/realism/eval/results.md`, `runs/realism/sitl/summary.md`,
`runs/realism/targets/results/results_targets.md`. Re-submitting a job skips
or resumes finished work.

## 8. The map is not the world: surprises and onboard sensing

So far the drones knew the map exactly, and everything real was on the
map. Real flights meet what the map lacks. `swarmsearch/world3d.py` builds
two 3D worlds at 1 m.

**The map** (what the planner knows):

- **Trees:** foliage from the lidar points themselves, layered rather than
  filled solid. A 1 m slice is occupied where the laser hit within
  3 × 3 m; gaps under 4 m inside a column are closed; in summer the
  foliage is grown out 1 m.
- **Tree shapes:** trees found by watershed segmentation of the crown
  surface, each with a trunk sized from its height (DBH ≈ 2 × (height −
  1.3 m) cm, a generic hardwood fit) up to its crown bottom.
- **Buildings:** with their real roof surface from the lidar, so pitched
  roofs, not boxes.
- **Power lines, pole by pole:** 10 m poles every 45 m on one side of each
  road. Three conductors at 9.5, 8 and 6 m (the lowest is telephone/cable),
  sagging 1 m mid-span. A service wire from the nearest pole to each house.
- **High-voltage lines:** 30 m pylons every 300 m, conductors at 24 m
  sagging 6 m, plus an earth wire.
- **Registered towers:** a mast with guy wires to three anchors.

**The real world** (`make_truth`) adds what the map does not know. Rates
are assumptions where no data exists:

- **Growth:** five years since the 2021 lidar, about 0.3 m a year at crown
  tops and edges.
- **Misregistration:** each footprint off by about 1 m; each trunk 0.7 m
  from the crown peak it was placed under.
- **Wires:** local lines on the other side of the road on half the roads,
  unmapped spans across fields, and wires to sheds.
- **Small structures:** sheds and carports at 35% of houses, flagpoles at 5%.
- **Forest clutter at flying height:** dead branches (25 per ha) and
  saplings (40 per ha).
- **Storm damage:** felled trees leaning on their neighbours (0.3 per ha).
- **New buildings** since the footprints were made.
- **Winter snow:** branches weighed down by 1 m.

`swarmsearch/fly_exec.py` plans each under-canopy check on the map and flies
it in the real world. Every 0.1 s:

- **Navigation.** The drone flies its own estimate: GPS (degraded under the
  crowns, as in section 6) or camera-based navigation (about 1% drift).
  Wind adds gusty drift from the wind field (section 9).
- **Sensing.** A forward depth camera (90° wide), or all-round sensing.
  Trunks, buildings, poles and structures are seen to 15 m in the open and
  8 m in the dark under the crowns. Foliage and branches are seen to 6 m
  with a 0.6 chance per frame. Wires only within 4 m (2.5 m under the
  crowns) with a 0.25 chance per frame, since depth cameras barely see thin
  wires.
- **Avoiding.**
  - If what it has seen blocks the route within stopping distance plus 3 m,
    it stops and re-plans: around the obstacle under the crowns, through
    another gap, or it gives up and retraces its own track out.
  - A local safety layer, relative to the drone and so unaffected by GPS
    jumps, never lets it move towards something it has seen; stuck for
    15 s, it turns back.
- **Collisions.** If its body touches anything real, it has collided.
- **Also:** vehicles where a low route crosses a road, and birds of prey
  above the trees (rates assumed).

Results (`scripts/real_site/surprise_eval.py`): 2 real-world draws × 30
spots under the trees on the hamlet site, the same spots for every variant,
5 m/s wind, SAR quad, summer unless noted.

| Variant | Checks | Collided | With what | Turned back | Reached the spot | Extra time (s) | Re-plans / check | Seen: solid / foliage / wire |
|---|---|---|---|---|---|---|---|---|
| no sensing, camera nav | 60 | 8% ± 4% | vehicle 3, foliage 2 | 0% | 27% | +8 | 0.0 | 0 / 0 / 0.0 |
| forward sensing, camera nav | 60 | 0% ± 0% |  | 3% | 28% | +8 | 0.1 | 15 / 116 / 2.1 |
| all-round sensing, camera nav | 60 | 0% ± 0% |  | 2% | 28% | +12 | 2.9 | 20 / 266 / 2.9 |
| forward sensing, GPS only | 60 | 18% ± 5% | foliage 11 | 13% | 18% | +8 | 3.4 | 17 / 144 / 2.3 |
| all-round sensing, GPS only | 60 | 8% ± 4% | foliage 5 | 33% | 20% | +31 | 66.8 | 67 / 362 / 3.1 |
| forward sensing, camera nav, 10 m/s wind | 60 | 0% ± 0% |  | 3% | 27% | +9 | 0.1 | 18 / 141 / 2.2 |
| forward sensing, camera nav, small drone | 60 | 0% ± 0% |  | 5% | 32% | +20 | 5.8 | 43 / 148 / 2.3 |
| forward sensing, camera nav, winter snow | 60 | 0% ± 0% |  | 5% | 37% | +9 | 0.2 | 26 / 161 / 0.1 |

- **Without onboard sensing, 8% of checks collide.** The causes are
  vehicles at road crossings and foliage the map did not have.
- **With a forward depth camera and camera navigation: no collisions in 60
  checks** (under about 5% at 95% confidence). About 3% turn back. Wind,
  drone size and winter snow do not change this.
- **GPS-only navigation under the crowns is not safe even with sensing:**
  18% collide with a forward camera, 8% with all-round sensing (which
  turns back a third of the time instead). The position error moves the
  drone sideways into foliage it is not looking at. This repeats the
  ArduPilot result in section 6.
- **Wires are the hardest to see:** about 2 wire detections per check, at
  most 4 m away.
- `results/figures/surprise_example.png` shows one case. The planned
  descent gap is crossed by a real service wire, because the line is on
  the other side of the road from the map's. The drone sees it 3.8 m away
  on the way down, stops, climbs, and goes through another gap to reach
  the spot.

- **Video:** `results/figures/avoid_demo.mp4` (`render_avoid.py --check 114`)
  follows one check close up. Descending through the planned gap, the drone
  sees an unmapped power line 13 m up, stops, climbs back to cruise height,
  goes down through another gap, flies 3 m up between the trunks to the
  spot, and retraces its track out: 67 s against 40 s planned. Left, a
  camera behind the drone with the canopy above it cut away; right, the
  drone's forward camera and the routes from above.
- **Fixed (November 2026):** a re-plan made above 8 m (a new route over the
  trees to another gap) was flown one waypoint per 0.1 s step, so the drone
  jumped to cruise height and flew the new route far too fast, sensing only
  at the waypoints. It now climbs to the new route and flies it at the
  executor's step. In the table above this changed only the small drone's
  and the winter extra time (+17 to +20 s, +8 to +9 s); cluster results
  from `realism_surprises` made before the fix should be re-run.

**Fed back.** The default variant (forward camera, camera navigation) sets,
in `exec_stats.json`, each under-canopy check's chance of colliding or
turning back and its extra time in the field simulator. On the cluster,
`realism_surprises` runs 16 world draws × 100 spots.

## 9. Weather, season and the unexpected

- **Wind shaped by the terrain** (`swarmsearch/windfield.py`):
  - over hills: speed-up at crests and on upwind slopes, slower and gustier
    in the lee (from the ground's height above the upwind terrain within
    500 m, the usual hill speed-up rule of thumb);
  - with height: a log profile over each surface, all matching at a 100 m
    blending height (over forest: displaced and rougher), decaying under
    the canopy to about 1 m/s;
  - gusts: turbulence intensity 0.2, 0.35 in the lee.
  - In the field simulator the wind at each search cell (a multiplier per
    cell for 8 directions, in `flight_limits.npz`) drives battery use and
    drift. The return-home reserve uses the wind measured where the drone
    is, with a 25% margin, and keeps 12% of a battery spare.
  - Hamlet site: 0.7–1.3 × the open-ground wind at search height; park:
    0.6–1.5 ×.
- **Season.** A third of missions are in the leaf-off months
  (`season="winter"`). Real sites then use the leaf-off lidar cover (park
  70% instead of 86%) and generated worlds half their cover, so people are
  easier to see from above.
- **Low cloud or fog.** 15% of missions have a cloud base 60–150 m up; no
  search height within 10 m of it, and cells needing more become no-fly.
- **Birds of prey:** 0.01 drone losses per flight hour (assumed: about
  0.02 attacks per hour, half evaded).
- **Emergency landing.** An in-flight failure (not an empty battery) leaves
  about 150 m of controlled descent. With an open spot in reach (open
  ground, under 15°, dry; `flight_limits.npz`), it is an emergency landing;
  otherwise the drone comes down in the trees. They are counted
  separately. On the hamlet site 34% of search cells have an open spot and
  the farthest point is 780 m from one; on the park site, 36% and 2 km.
- **Other aircraft.** A helicopter working the search closes airspace for
  a while: the simulator's temporary no-fly zones (`p_tfr`, D8) cover it.

## 10. Generated worlds: obstacles, landing spots, wind and season (`swarmsearch/field/hazards.py`)

Sections 3-9 apply to the real sites. Until 2026-11-27 the generated worlds
(every wilderness, urban and flood mission used for training and most
evaluation) had no obstacles above the ground except urban buildings, no
landing spots, uniform wind, and under-canopy checks that always worked.
Now each generated world gets the same per-cell layers the real sites get
from `flight_limits.npz`, drawn from the world's own layers. The rates and
sizes below are assumptions, not data (ASSUMPTIONS E5).

- **Obstacles, by family:**
  - *Wilderness:* an access road from the trailhead to the nearest edge
    with a distribution line on 10 m poles (80% of maps); a high-voltage
    line across the map on 30 m pylons in a ~40 m cleared corridor (35%);
    a guyed mast of 40-110 m on high ground (30%), guy wires out to 0.6 of
    its height. Trees 15-30 m.
  - *Urban:* distribution lines along half the long street runs (wires up
    to 9.5 m); a construction crane of 40-70 m with a 30-60 m jib (30%);
    masts on a fifth of the tall roofs. Street and park trees 8-18 m.
  - *Flood:* a road along each valley side above the water with a
    distribution line; a high-voltage line across the valley (40%).
    Riparian trees 10-25 m.
- **Flight limits.** Each cell's lowest search height clears its highest
  obstacle by 5 m (as on the real sites); none does: a no-fly cell. On
  average 10% of urban cells need the middle height or more and 1.6% are
  no-fly (cranes); 25% of flood cells need the middle height (tall
  riparian trees above the 20 m low height); wilderness is limited only
  near masts.
- **Emergency landing spots:** open (tree cover under 0.3), no building,
  dry, under 15°, no line overhead. Distance to the nearest one per cell;
  a failure within 150 m of one is an emergency landing, else a crash.
- **Wind** at the middle search height per cell and direction, from the
  terrain and tree heights (`windfield.py`): 0.6-1.5 times open ground in
  generated wilderness, close to 1 in urban and flood.
- **Season:** winter halves urban and flood tree cover seen from above, as
  in generated wilderness (growing-area missions now get it too; they
  missed it before).
- **Under-canopy checks** (`scripts/family_exec.py`, `exec_family.json`):
  for each family, 3D patches (1 m voxels) are built around dense-forest
  cells of 12 generated worlds (crowns and trunks from the cover and tree
  heights, undergrowth, buildings, the drawn power lines pole by pole with
  service wires), the real-world draw of section 8 is added, and 8 checks
  per world are planned on the map and flown in the real world (forward
  depth camera, camera navigation, 5 m/s wind):

  | Family | Planner within sight (3D) | Collided | Turned back | Extra time | Reach used |
  |---|---|---|---|---|---|
  | wilderness | 72% | 3% (foliage) | 5% | +9 s | 25% |
  | urban (parks) | 80% | 1% (foliage) | 3% | +10 s | 28% |
  | flood | 97% | 0% | 1% | +16 s | 34% |

  Synthetic forest is easier to get into than the lidar forest even with
  85% undergrowth (the planner reaches 72% of spots, against 25% on the
  hamlet site), so the reach the simulator uses is the real site's,
  scaled by each family's 3D reach relative to generated wilderness. The
  collisions, turn-backs and extra time come from the 3D runs.
- `hazards=False` in a scenario gives the earlier obstacle-free worlds;
  the worlds' other layers are identical either way.

**Effect on the search** (the rule, 100 missions per condition, each flown with and without the
obstacles; same missions):

| Condition | Found, obstacle-free | With obstacles | Paired difference | Crashes (free / with) |
|---|---|---|---|---|
| wild_mix | 30.0% | 26.3% | −3.7 ± 3.0 | 7 / 2 |
| urban_mix | 75.5% | 72.0% | −3.5 ± 1.9 | 2 / 1 |
| flood_mix_heldout | 51.3% | 51.4% | +0.2 ± 2.1 | 10 / 0 |
| wild_long_expand | 29.2% | 23.3% | −5.8 ± 3.3 | 17 / 18 |

Finds drop a few points where drones must search higher over tall trees,
masts and cranes, and where under-canopy checks now fail or take longer.
Crashes fall: failures near an open spot become emergency landings, and the
wind-aware return reserve now sees the local wind (probably the larger
part; not separated here). Results from before this change are not directly
comparable with results after it.

## 11. A learned flight controller under the trees (`swarmsearch/learned_flight.py`)

Under the crowns, the current drone follows a route planned on the map and
stops to re-plan when its depth camera sees something in the way (section
8). That planner keeps 1 m of clearance on a 2 m grid, so it often stops
short of an alert spot in undergrowth. Here a neural network replaces the
path following. Every 0.1 s it chooses a velocity (forward, sideways, up and
down) and a turn rate, which the autopilot flies; ArduPilot and PX4 take
exactly this command in guided mode over MAVLink.

**What it sees** (only what a drone can measure):

- its forward depth camera: 33 rays over 90° × 50°, plus one up, to 8 m;
  each real voxel is seen with the same chance per frame as in section 8;
- what it has seen so far, 11 × 11 m around it, kept in its odometry frame
  (IMU and camera), so GPS errors do not move it;
- its velocity and height above the ground;
- the map route 5 m ahead, and the goal, from its position estimate.

**The autopilot and safety layer** (the same for the baseline):

- velocity tracking with a 3 m/s² limit;
- height held between 1.2 and 6 m above the ground;
- no velocity towards anything seen within 1.5 m, backing away from
  anything closer than 1.3 m;
- at most 0.5 m/s in directions the camera does not see.

**The task.** Start in the map's open space under the crowns, 10–80 m
from an alert spot in the forest, and get within 5 m of the spot for a
close look. The real world has what the map lacks (section 8), gusts of
0.3 m/s, and either camera navigation (about 1% drift) or GPS (wandering
up to 6 m). Training uses the west half of the hamlet site; validation
uses the east half and real-world draws the controller never trained on.

**Baselines on the same flights:** the current method (map route, stop
and re-plan), and the same method with the learned controller's tighter
clearances, so that a gain is not just a choice of margins.

**First local result** (4 cores, 50–100 PPO iterations of 4,096 steps,
48 held-out flights, half with GPS):

| Method | Within 5 m | Within 15 m | Collided | Time to the close look |
|---|---|---|---|---|
| Current method | 21% | 63% | 0% | 31 s |
| Same, tighter clearances | 33% | 71% | 0% | 42 s |
| Learned, iteration 50 | 85% | 90% | 0% | 19 s |
| Learned, iteration 100 | 85% | 88% | 4% | 16 s |

With GPS only, the learned controller got within 5 m on 83% of flights;
both baselines managed 12.5%. The baselines re-plan on positions that GPS
moves by metres. The learned controller steers by what it sees around it.
Collisions are not yet reliably zero; with 48 flights, one collision is
2%.

**Cluster result** (`scripts/cluster/flight_train.sbatch`: 500 iterations
of 2,048 steps per worker, about 2.6 h; 200 held-out flights on the east
half with other forest seeds, half with GPS; best.pt is from iteration 280):

| Method | Within 5 m | Within 15 m | Collided | Gave up | Time to the close look |
|---|---|---|---|---|---|
| Current method | 19% | 55% | 0.5% | 76% | 29 s |
| Same, tighter clearances | 33.5% | 61% | 1% | 49% | 36 s |
| **Learned** | **95%** | 95.5% | 1% | 0% | 21 s |

| Navigation | Current method | Tighter clearances | Learned |
|---|---|---|---|
| Visual odometry | 27% | 47% | 93% |
| GPS only | 11% | 20% | 97% |

- **The learned controller reaches the spot about five times as often as
  the current method, and faster.** The current method gives up when its
  re-planned route is blocked by what the drone sees; the learned one
  keeps edging through the gaps.
- **Collisions are about 1%, the same as the baselines,** not zero. All
  three share the same safety layer. The learned controller's two hits
  in 200 flights: foliage (visual odometry) and a structure (GPS).
- **Validation was flat after about iteration 100** (92–95% close,
  1–3% collided over 200 flights); more training would not change much.
- Still in simulation: the obstacles, sensing and wind are this
  simulator's. A software-in-the-loop flight (ArduPilot) is the next check.

Two fixes on the way, both matching how real drones fly:

- **Height floor and safety layer.** The first version collided on about
  30% of flights. It dived to the ground to get under branches, and hit
  foliage it had already seen.
- **Obstacle memory in the odometry frame.** With the memory in GPS
  coordinates, remembered obstacles drifted by metres relative to the
  drone, and a quarter of the GPS flights collided.

### With ArduPilot in the loop (`scripts/real_site/sitl_learned.py`)

The same 200 held-out flights, flown with ArduPilot SITL (official ArduCopter
build) instead of the training model of the autopilot. Every 0.1 s of sim time
the controller reads the copter's true position, velocity and heading from SITL
(SIMSTATE, LOCAL_POSITION_NED), senses the real world from there and sends a
velocity and yaw-rate target in GUIDED mode (SET_POSITION_TARGET_LOCAL_NED),
50 ms after the state it read. SITL's flat ground is the terrain the drone
follows; navigation errors use this simulator's models; collisions and arrival
are judged on the flown track. Wind with turbulence 1.0; 4x speed-up, 3 copters
at once. The route planner hovers while it re-plans and is charged that time.

| Method | Flown with | Within 5 m | Within 15 m | Collided | Gave up | Timed out | Time |
|---|---|---|---|---|---|---|---|
| planner | ArduPilot, 50 ms, wind 0.5 | 20% | 52% | 1% | 77% | 2% | 35 s |
| tight | ArduPilot, 50 ms, wind 0.5 | 19.5% | 45% | 1% | 50% | 29.5% | 27 s |
| learned | training model | 94.5% | 94.5% | 1% | 0% | 4.5% | 21 s |
| learned | ArduPilot, 50 ms, wind 0.5 | 87.5% | 88% | 9.5% | 0% | 3% | 22 s |
| learned | ArduPilot, 50 ms, wind 2 | 85.5% | 85.5% | 9% | 0% | 5.5% | 22 s |
| learned | ArduPilot, no delay, wind 0.5 | 88.5% | 90% | 5.5% | 0% | 6% | 22 s |

Collided by navigation (learned): vio 1 / 6 / 6 / 3%, gps 1 / 13 / 12 / 8%
(training model / ArduPilot 0.5 / 2 / no delay).

- Reach carries over: 87.5% against 94.5%, still four times the planner's.
- Collisions do not: 9.5% against 1%, mostly foliage, mostly GPS flights.
- Removing the 50 ms delay brings collisions to 5.5%, so the delay accounts
  for about half the gap (±3 points with 200 flights).
- The rest is ArduPilot's response: velocity error 0.7 m/s on average, and the
  learned controller, which flies low, goes below its 1.2 m floor 16% of the
  time (down to 0.76 m). The training model never does.
- Measured latency, state read to command sent: median 60 ms, 95th percentile
  80 ms. Control period 0.102 s on average.

### ArduPilot's response, fitted (`scripts/real_site/fit_autopilot.py`)

30 SITL flights of the first controller logged every control step (command,
send time, flown velocity, heading; `sitl_learned.py --log-steps`). Each
flight's commands are replayed through a model of the autopilot from its first
state; the fit minimises the velocity and yaw-rate error at every tick
(24 flights fitted, 6 held out). Result in `swarmsearch/autopilot_fit.json`,
used as `learned_flight.AP_FIT`:

| | Delay after the command arrives | Horizontal | Vertical | Yaw rate |
|---|---|---|---|---|
| First training model | 0 | tau 0.25 s, 3 m/s² | tau 0.25 s | instant |
| Fit to ArduPilot | 0.22 s | tau 0.18 s, 3.8 m/s² | tau 0.20 s, 2.4 m/s² | tau 0.05 s |

| Velocity error on the held-out flights | Horizontal (RMS) | Vertical (RMS) | Yaw rate (RMS) |
|---|---|---|---|
| First training model | 0.45 m/s | 0.25 m/s | 10°/s |
| Fit | 0.22 m/s | 0.07 m/s | 5°/s |

With the 60 ms send time, a command takes effect about 0.28 s after the state
it was computed from. The first controller trained with none.

The fit is a fair stand-in for SITL. The first controller on the 200 held-out
flights:

| Autopilot | Within 5 m | Collided |
|---|---|---|
| First training model | 94.5% | 1% |
| Fit, 60 ms send | 84% | 12% |
| Fit, no send delay | 87.5% | 9% |
| ArduPilot SITL, 50 ms (measured 60 ms) | 87.5% | 9.5% |
| ArduPilot SITL, no delay | 88.5% | 5.5% |

### Retraining against it (`scripts/cluster/flight_ap.sbatch`)

- Each training flight draws an autopilot around the fit: every constant times
  U(0.6, 1.4), send delay U(0, 100 ms); 10% of flights use the first model.
- The controller also sees its three earlier commands (`--hist 3`), the ones
  still on their way to the autopilot.
- Collisions cost 40 instead of 20. best.pt is chosen by
  within 5 m − 5 × collided on the 200 held-out flights, flown on the fit with
  a 60 ms send delay.
- Two runs: fine-tuning the first controller (300 iterations; new inputs start
  at zero weight, action spread reset to at least 0.25) and from scratch
  (500 iterations).
- Then the SITL test again, on the same 200 flights.

On the fit with 60 ms send (selection flights, so slightly optimistic): fine-tuned
85.5% within 5 m / 3.5% collided (iteration 120), from scratch 87.5% / 2.5%
(iteration 280).

### ArduPilot again, with the retrained controllers

Same 200 flights, same SITL setup (50 ms send delay, turbulence 1.0):

| Controller | Wind | Within 5 m | Within 15 m | Collided | Timed out | Time |
|---|---|---|---|---|---|---|
| First | 0.5 | 87.5% | 88% | 9.5% | 3% | 22 s |
| First | 2 | 85.5% | 85.5% | 9% | 5.5% | 22 s |
| Retrained from scratch | 0.5 | 87% | 90% | 3% | 10% | 23 s |
| Retrained from scratch | 2 | 86.5% | 89% | 2% | 11.5% | 23 s |
| Fine-tuned | 0.5 | 88.5% | 90% | 2.5% | 9% | 24 s |
| Fine-tuned | 2 | 86.5% | 88.5% | 4.5% | 9% | 23 s |

Collided by navigation, wind 0.5 / 2: from scratch vio 4 / 2%, gps 2 / 2%;
fine-tuned vio 3 / 4%, gps 2 / 5% (first controller: vio 6 / 6%, gps 13 / 12%).

- Collisions drop from 9–9.5% to 2–4.5%, in line with the fit's prediction,
  so the fitted model carried over to ArduPilot.
- Reach is unchanged (86.5–88.5%). The flights that used to crash now mostly
  time out: timeouts rise from 3–5.5% to 9–11.5%, and the close look takes
  1–2 s longer.
- The from-scratch controller holds up better in the stronger wind
  (2% against 4.5%); with 200 flights the two are within noise of each other
  (±3 points).

### The two learned parts together (`scripts/cluster/joint.sbatch`)

Full searches on the two real sites, 300 missions each, the same missions for
every method, 2 drones, 90 minutes. The search method (the rule, or tuning
member 4) picks where to look. Every close look under the crowns is one of the
recorded ArduPilot SITL flights of a controller, drawn at random
(`swarmsearch/close_looks.json`, `FieldScenario.close_look`): its outcome
(reached, gave up, timed out, collided: the drone is lost) and its time, flown
there and back, plus the descent and climb. "Fixed" is the earlier model: a
fixed time, and the look always gets there.

Share found, and each controller against the current method flying the looks
(paired, ± one standard error, percentage points):

| Site | Search | Fixed | Current method | First learned | Retrained, scratch | Retrained, fine-tuned |
|---|---|---|---|---|---|---|
| Hamlet | rule | 24.7% (−2.2 ± 1.7) | 26.9% | 24.6% (−2.3 ± 1.7) | 25.3% (−1.6 ± 1.7) | 26.1% (−0.8 ± 1.7) |
| Hamlet | member 4 | 27.7% (−0.6 ± 1.9) | 28.2% | 25.2% (−3.1 ± 1.9) | 28.0% (−0.2 ± 1.8) | 25.5% (−2.7 ± 1.7) |
| Catoctin | rule | 9.1% (−1.2 ± 0.7) | 10.3% | 10.3% (0.0 ± 0.9) | 10.2% (−0.1 ± 1.0) | 9.8% (−0.6 ± 0.7) |
| Catoctin | member 4 | 10.7% (+0.6 ± 0.5) | 10.2% | 10.1% (−0.1 ± 0.7) | 9.7% (−0.4 ± 0.6) | 9.7% (−0.4 ± 0.6) |

Close looks per mission (hamlet, rule): checks, gave up or timed out, drones lost.

| | Fixed | Current method | First learned | Retrained, scratch | Retrained, fine-tuned |
|---|---|---|---|---|---|
| Checks | 25.2 | 21.8 | 15.8 | 20.8 | 20.0 |
| Short of the spot | 2.0 | 16.1 | 0.6 | 1.9 | 1.6 |
| Drones lost | 0 | 0.20 | 1.39 | 0.50 | 0.62 |

- Which controller flies the close looks barely changes the share found: no
  difference reaches two standard errors. Close looks almost never find the
  person (about one find per 100 missions): at these sites the alerts under
  dense crowns are nearly all false alarms, and the person is mostly found
  from above.
- The cost shows in drones: the first learned controller loses 1.4 of the 2
  drones per hamlet mission, the retrained ones 0.4 to 0.7, the current method
  0.2. The current method gives up on three looks in four, but quickly.
- Member 4's lead over the rule shrinks with flown close looks: hamlet +3.0
  ± 1.9 with the fixed model, −0.6 to +2.7 with the four controllers;
  Catoctin +1.6 ± 1.1 fixed, −0.5 to −0.2 flown. None of these is beyond two
  standard errors.
- The close-look flights are drawn from the 200 held-out flights, not flown
  at each mission's own alert spot.

## Limits

- The lidar is from 2021 and leaf-off; summer cover is estimated from crown
  area.
- Trees are modelled as crowns on single trunks; small stems and saplings
  appear only as clutter at flying height.
- Under-canopy flight assumes the drone senses and avoids what the map
  misses (thin branches, wires not along roads). Small drones that do this
  exist, but this simulator does not model it.
- Local power lines and service wires are assumed (along roads, to each
  house), not mapped; real ones also cross fields and run along property
  lines. Wire heights are typical values.
- The search grid still charges one step per cell, diagonals and sprints
  included; flown at real speeds the same moves take 13–39% longer
  (section 6).
- ArduPilot SITL has no obstacles; flown tracks are checked against them
  afterwards. Its ground is flat, so terrain following is not tested there. There is no onboard detect-and-avoid, and wind under the
  crowns is not reduced.
- The person's detection under trees is calibrated to published bounds, not
  to measured trials of this camera at these heights.
