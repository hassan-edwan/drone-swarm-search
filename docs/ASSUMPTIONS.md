# Assumptions register

Every simulation assumes things about the world. Each assumption below is a
place where the simulation could flatter a search method that would then
fail in the field. For each one this register records what we assume, the
evidence, whether a search strategy may rely on it, and how the field
environment (M8, `swarmsearch/field/`) models it.

**Guiding rule: assume as little as possible about the person, and where we
must assume, sample the whole realistic range, worst case included.**
A strategy must still work when every optional cue is absent; cues such as a
survivor waving or a phone ping may only ever help.

Columns:
- **Rely?** *No*: the strategy must work without it (randomised, including
  its absence). *Hint*: it may inform the map, but the world sometimes
  contradicts it. *Yes*: a safe fact a real team would have.
- **M8 model**: what the field environment does. The grid environments
  (M1–M7) keep their simpler models so earlier results reproduce.
- **Status**: **done** = modelled as targeted; **calibrate** = modelled,
  but the numbers are illustrative and need the cited data or field
  measurements; **kept** = a known simplification we keep on purpose;
  **open** = not yet done.
- **Code**: where it lives (`f/` = `swarmsearch/field/`).

Sources are numbered [1]–[17] at the end. The **hard test cases** and the
**field checks** for a production test follow the tables.

---

## P. The missing person

| ID | Assumption | Evidence | Rely? | M8 model | Status | Code |
|---|---|---|---|---|---|---|
| P1 | They want to be found and will signal when a drone is near | Only 1% of dementia subjects respond to shouts [18]; children 7–12 often hide [13]; hikers and hunters are mostly communicative [18]; some subjects are evasive, unconscious or dead | No | Each person is *unresponsive*, *signals* (when a drone is within ~150 m and low: stands, waves, moves into the open) or *evasive* (moves under cover, hides). Shares by category from the data in `f/lpb.py` (dementia 99% unresponsive; hikers 70% respond; children 35% evasive); dead people are unresponsive | done (some shares assumed, marked in lpb.py) | `f/people.py`, `f/lpb.py` |
| P2 | They carry a working phone or radio | Often no coverage, a dead battery or no device | No | 10% of missions give a rough phone-ping area (300–1000 m radius, around the position at launch, with error); it only reweights the prior | done | `f/people.py` prior |
| P3 | They move in one of a few known patterns | Behaviour is statistical over many cases [1][2]; trail and drainage following, view enhancing, direction travel, backtracking, staying put [1][13]; terrain drives movement [4] | Hint | Terrain-driven behaviours (trail, downhill along drainages, uphill to high points, straight line, backtrack, shelter, drift in water, stay, wander) mixed by category; 5–30% of people follow *none* (a persistent random walk); the map's hypotheses use the same behaviours on its own (imperfect) map | done (mixes: calibrate) | `f/people.py` |
| P4 | Their behaviour stays the same | People tire, stop at night, change their minds; children move for 1/3/5/11 h (25/50/75/95%) [19]; 90% of hikers are mobile for under 24 h [18] | Hint | Each person keeps moving for a time drawn from their category's mobility data, then stops for good; speed halves every 3–12 h; mostly stopped in the dark; rests; behaviour changes about hourly; injuries; Tobler walking speed on slopes [17] | done (hiker/hunter shape assumed) | `f/people.py`, `f/lpb.py` |
| P5 | They are within a known distance of where they were last seen | ISRID distance quartiles by category: hiker (temperate mountain) 1.1/3.1/5.8/11.3 km [20]; children 0.3/0.9/2.4/11.3 km [19]; dementia 0.3/0.8/1.9/8.3 km [21]; hunter and despondent fitted to published points [18]; hikers' dispersion around the direction of travel 2/23/64/132° [20]; terrain multipliers: trails 5× (7× injured), roads 3×, streams 2× (3.5×), low points 2× (5×), ridges 2× [22] | Hint | Prior: the category's quantile ring model around the reported point × terrain multipliers × dispersion angle when the direction of travel is known (50% of missions). Truth: a distance from the same data (spread ×0.7–1.4), scaled by the share of the person's moving time already passed, in a direction from the dispersion data, favouring the same terrain features | done (published where available; see lpb.py) | `f/lpb.py`, `f/people.py` |
| P6 | We know how many people are missing | Wilderness: usually one subject; disasters: unknown counts | No | Wilderness: 1 person (15%: a group of 2–3), count known; urban and flood: 3–15 people in groups of 1–3, the team gets an estimate with log-sd 0.4. The M7 leak (true count in the evidence feature) is fixed | done | `f/params.py`, `env.py` n_est |
| P7 | Every person is equally visible | Posture, clothing contrast and partial cover change detection [10][11][16] | No | Clothing contrast (log-normal, ordinary camera), posture (standing 1.0, sitting 0.8, lying 0.65, from activity and injury), cover from the ground they are on | done (factors: calibrate) | `f/env.py` sn_posture, `f/people.py` |
| P8 | The person is alive and warm | Survival curves by category: hikers 75/50/25/5% found alive at 2/5/10/24 days, children 2/3/5/11.4 days [19]; despondent mortality over 55% [18]; hypothermic and dead people show little thermal contrast | No | Share dead at launch from the category's survival curve and hours lost; 0–30% hypothermic (thermal ×0.5); dead people: thermal ×0.15, immobile, unresponsive | done | `f/people.py`, `f/lpb.py` |

## K. What the team knows

| ID | Assumption | Evidence | Rely? | M8 model | Status | Code |
|---|---|---|---|---|---|---|
| K1 | The last-seen point is accurate | Often inferred | Hint | Reported point off by 30–500 m; 10% plainly wrong (0.6–1.5 km) | done | `f/people.py` prior |
| K2 | The person is inside the search area | Planners keep a "rest of world" share [6][7] | No | Map edges are open: people can walk off and stay off; some start outside (prior tail plus 0–15%); the map tracks the mass outside per movement hypothesis and the policy sees the chance the person is outside. The area can grow (`expand`): the world is built twice as wide, the drones start on its centre, and once the map says the person is more likely outside (or at a set operational-period time) the area doubles in width; the new ring gets the share of the outside mass the distance data put there, and people whose true spot is now inside come back in (55% of those outside at launch). Long operations (`mission_s`) give the growth time to matter | done | `f/env.py` p_outside, _expand; `f/people.py`; `f/terrain.py` crop_world |
| K3 | The search starts when the person goes missing | Drones launch hours later | No | 0.5–12 h since lost (wilderness): sets fatigue, time of day, survival; the prior is the found-distance ring for that elapsed time | done | `f/params.py` hours_lost |
| K4 | The prior map is right | It is a planner's guess | Hint | True distance spread, behaviour mix and last-seen point all differ from the map's | done | `f/people.py` |
| K5 | The terrain or building map is right | Disasters change ground; open data has gaps | Hint | Wilderness map misses 0–40% of trail stretches and has a noisy canopy map; urban collapses unknown until seen (aftershocks add more) | done | `f/terrain.py` |
| K6 | The operator's movement profile is the truth | It is a guess | Hint | 30% of missions an operator names a behaviour: right 70% of the time, and it only shifts the map's hypothesis weights | done | `f/people.py` hypothesis_bank |
| K7 | The map learns only from the drones | Searches feed on clues (packs, clothing, tracks), ground-team coverage and new reports, but often none of these exist | No | Often there is none of this (shares assumed): ground teams search in half the missions (otherwise they wait at the base and only go to finds); clues in 40% of missions, where moving people leave 0.05–0.5 per hour along their way before and during the mission; drones (colour camera, half a person's visibility) and ground teams find them; a confirmed clue re-weights the map and the hypotheses by distance from it (person passed there at an unknown time). Ground teams' searched trails lower the base's map. In 40% of missions a new report (late ping, witness) may arrive (0–20% chance); it narrows the area, or says the person is far away | done (rates: calibrate) | `f/evidence.py`, `f/env.py` _team_looks, _new_report |

## S. Sensing and finding

| ID | Assumption | Evidence | Rely? | M8 model | Status | Code |
|---|---|---|---|---|---|---|
| S1 | We know the sensor's detection rate | Detection varies with terrain and visibility [8][9]; trials are small [10][11]; believed and true detection differ [14]. No published drone curve of detection against height exists [25]. Checks of the nominal rates: colour detection 70 m → 40/120 m matches the fitted height effect in [23] (0.88/0.39 against 0.90/0.35); at 50 m, SAR reviewers found 66–72% of people and a detector 90% [24] | No | True detection is the modelled one ×0.4–1.1; false alarms ×0.5–3. Optional adaptive map estimates the real rate from finds against expectations (M3) | calibrate (nominal rates: sweep-width trials with your drone [8][9]) | `f/env.py` _search |
| S2 | Each look is an independent chance | Single thermal frames under canopy show people as fragments that change with viewpoint; combining views works far better [11] | No | Per person and viewing direction (8 sides + straight down, per height) the person is hidden or not, drawn once (5% in the open to ~60% under dense canopy); moving to a new spot redraws it. The map counts looks per direction and updates with the same correlated model | done | `f/sensing.py`, `f/env.py` _search |
| S3 | Canopy and thermal factors are fixed | 86–90% in dense forest needs special processing [10]. Fitted canopy effects for colour and thermal [23]: colour under full canopy keeps 5.5% of its open-ground rate (model 6%); thermal 31% (model now 32%, was 18%: recalibrated 2026-11-16); single thermal frames under dense forest find about half the people [11] | No | Continuous canopy density; dual camera (better of ordinary and thermal); thermal contrast from air temperature, weaker under midday sun and rain; ordinary camera needs light (clock-driven) | done (factors: calibrate) | `f/sensing.py` conditions |
| S4 | False alarms come at a known rate | Animals, hot rocks, debris; manual screening gives many false positives [15] | No | Rate per visible cell rises with canopy (animals), midday sun on open wilderness ground (hot rocks) and rubble | done (rates: calibrate) | `f/sensing.py` false_alarm_rate |
| S5 | A detection is a find | A person reviews the video; screening is slow and error-prone [15][16]; the human side was the bottleneck in field trials [5] | No | Detections stream to 1–2 reviewers (8–40 s each) only while the drone is in radio contact (otherwise they wait onboard); misses rise with hours on task and backlog; high-altitude images are often not clear enough (closer look needed); 85% of false alarms dismissed; repeat sightings at the same spot are grouped; a find counts when confirmed | done (rates: calibrate) | `f/sensing.py` OperatorQueue, `f/env.py` _review |
| S6 | Only buildings block the view | Ridges hide valleys | Yes | Line of sight over elevation plus buildings, drone at its height above the ground beneath it | done | `f/sensing.py` geo_table |
| S7 | Detection is a probability | Real drones find people with a vision model on video, which has its own misses (small, partly hidden, unusual postures) and false hits [24][26] | No | Detection is a modelled probability per look (height, canopy, light, clothing, heat, motion). The image pipeline itself is not simulated (scripts/render_drone_view.py only illustrates it) | calibrate: fit height and occlusion curves for the detector you fly on NOMAD (10–90 m, 10 visibility levels) [26] and HIT-UAV thermal (60–130 m) [27]; canopy and day/night splits on WiSARD [28] | `f/sensing.py` |
| S8 | False alarms come from nowhere in particular | Cameras flag other walkers, campers, animals and the searchers themselves; they cluster on trails and near the command post, where lost people are also likely | Yes | Besides the background rate (S4): other walkers (on trails, mostly by day, fewer at night), animals, and the ground teams move through the area and raise alerts when seen; an operator dismisses most animals and tracked searchers at once but often wants a closer look at a walker (rates assumed) | done (rates: calibrate) | `f/evidence.py` Others |
| S9 | Cameras are the only sensors | Phone-signal detectors and loudspeaker-microphone payloads are flown on SAR drones; in collapses most survivors cannot be seen from the air | — | Not modelled: phone pings arrive only as reports (P2, K7) | open (Phase 2 option) | — |

## D. Drones and flight

| ID | Assumption | Evidence | Rely? | M8 model | Status | Code |
|---|---|---|---|---|---|---|
| D1 | Battery is a clock and missions are short | Search quadcopters fly about 40–55 min per battery; searches last hours with swaps | Yes | 35–55 min per battery; drain grows with sprinting, climbing, wind, cold and rain; the autopilot returns a drone when the energy home (with margin) runs short; 1.5–4 min swap; an empty battery is a crash | done | `f/env.py` _update_modes |
| D2 | Altitude changes are instant | Climb rates 3–5 m/s | Yes | Climb 4 m/s, descent 3 m/s while moving; heights above the ground beneath (terrain following); ≤ 120 m | done | `f/env.py` step |
| D3 | One speed | Blur lowers detection at speed | Yes | Hover (full detection), cruise one cell per step (×0.7), sprint two cells (×0.15, more battery) | done | `f/env.py` |
| D4 | Drones are where they think they are | Wind, GPS error near tall structures | No | Wind pushes drones a cell (more in small cells); GPS fixes off a cell, three times as often next to anything taller than the drone; sensing where the drone is, map updates where it thinks it is | done | `f/env.py` _fly |
| D5 | Drones never collide | Onboard sensing and height separation | Yes | Shield on reported cells; detect-and-avoid on true positions, horizontally and vertically (10 m); collisions and near misses reported | done (idealised sensing: kept) | `f/env.py` _fly |
| D6 | Drones are reliable | Link loss, weather, failures | No | Return on link loss after 30 s (half of missions); gust spells ground everyone; 2% launch failures; 0–3% per flight hour in-flight failures | done | `f/env.py` _update_modes |
| D7 | The camera points straight down | Gimbals tilt forward | Yes | 30% of missions: forward-tilted camera looks a cell ahead at mid and high, slant ×0.85 | done (approximation) | `f/env.py` _search |
| D8 | Anywhere can be flown | Ceilings, no-fly zones | Yes | 0–2 static no-fly zones and a pop-up zone (e.g. a helicopter) in 0–40% of missions for 10–20 min; drones caught inside are flown out | done | `f/env.py` |
| D9 | Search runs on a grid with synchronous steps | Real drones fly continuous paths; decisions and messages are not simultaneous | Yes | Wilderness cells are sized per mission (50–200 m) and steps are the time to cross one at cruise speed; all drones decide and share at once. The policy's waypoints need a path follower and a flight controller (Phase 2, with learned flight control) | open (with flight control) | `f/params.py` |

## C. Communication

| ID | Assumption | Evidence | Rely? | M8 model | Status | Code |
|---|---|---|---|---|---|---|
| C1 | The team shares one map instantly | Drone video links are rated for km in line of sight; terrain and buildings cut them | No | Links over terrain and buildings: 2–10 km in the open, 0.2–1 km in cities, a quarter when blocked, random drops; a tethered relay drone over the base in half the missions; planners stay inside radio coverage (at top height) when drones return on link loss | done | `f/env.py` _sync, _link_mask |
| C2 | Discoveries reach everyone instantly | Messages travel over radio | No | Each radio group has its own copy of the ground map; collapse discoveries spread when groups merge | done | `f/env.py` _merge, _reveal_in |
| C3 | Merging two maps is exact | Searches from two groups compound | — | Merge keeps the lower value per cell and the higher look count: slightly underconfident where both groups searched. An exact merge needs per-group search logs replayed through movement; kept until it is shown to matter | kept | `f/env.py` _merge |

## E. Environment

| ID | Assumption | Evidence | Rely? | M8 model | Status | Code |
|---|---|---|---|---|---|---|
| E1 | The area is small and the mission short | Wilderness areas span km [1][20]; planners size the area to the category's distance rings; missions last hours | Yes | Wilderness: 64 × 64 cells, the cell size (50–200 m) set per mission so the map reaches the category's 75% ISRID distance (3.8 km across for dementia, 11.6 km for a hiker); 90 min (about two batteries); camera footprint from height and an 84° lens, covering part of a cell when narrower than it. Urban 200 m, 30 min; flood 800 m, 30 min | done | `f/params.py` |
| E2 | The ground is flat | Terrain drives movement [4] and sight lines | Yes | Generated ridges and valleys, drainages (D8 flow routing), trails along gentle slopes, forest with a treeline, cliffs; or a real site from elevation, canopy, trail and water layers | done | `f/terrain.py`, `scripts/import_site.py` |
| E3 | The world does not change | Smoke, water, aftershocks | No | Urban smoke plumes downwind of fires; aftershocks collapse more buildings mid-mission; flood water rises up to 2 m | done | `f/env.py` |
| E4 | Weather and daylight are constant | Searches cross dusk and weather | Yes | Clock-driven light and thermal contrast; rain spells; gust spells | done | `f/sensing.py`, `f/env.py` |
| E5 | Generated worlds have no obstacles above the ground but buildings | Search areas have power lines, masts, cranes and trees of real heights; failing drones need somewhere to land; wind follows the terrain | Yes | Drawn per generated world from its own layers (rates and sizes assumed): wilderness access road with a distribution line (80%), high-voltage corridor on 30 m pylons (35%), guyed mast 40-110 m (30%); urban lines along half the long streets, crane 40-70 m (30%), rooftop masts; flood roads with lines along both valley sides, high-voltage line across (40%); tree heights by family. Per cell: lowest search height clearing the highest obstacle by 5 m (else no-fly), distance to an open landing spot, terrain-shaped wind; winter halves urban and flood tree cover. Under-canopy checks: collisions, turn-backs and extra time from 3D patches of generated worlds flown by the executor; reach from the real site (25%), scaled per family | done (rates: assumed) | `f/hazards.py`, `scripts/family_exec.py` |

## O. Operations and the goal

| ID | Assumption | Evidence | Rely? | M8 model | Status | Code |
|---|---|---|---|---|---|---|
| O1 | After a find, the drone carries on | Drones often stay over the person | Yes | 30–100% of finds: the nearest drone holds over the person until a ground team arrives (≤ 15 min) | done | `f/env.py` _dispatch |
| O2 | There are no ground teams | Drones work with ground teams [5] | — | 1–3 teams walk from the base (1 m/s, Tobler on slopes) to confirmed finds; idle teams search trails and streets in half the missions (otherwise they wait at the base), and what they search lowers the base's map (K7); they also find clues; a team at the person's cell rescues them | done (simple tactics) | `f/env.py` _teams_step |
| O3 | The goal is the mean time to find | What matters is a live rescue [3]; search theory maximises success over time [6][7] | — | Reported: mean find time, found by half time, found inside the area, rescued share and rescue time | done | `f/env.py` metrics |
| O4 | Any number of drones can fly anywhere at once | Beyond-visual-line-of-sight flights need a waiver; pilots per drone are limited; teams drive to the scene and may move the launch point | — | Not modelled: one launch point at the base, no travel time, no pilot limit (team sizes 2–8 stand in for staffing) | open (field operations) | — |

## M. Method and evaluation

| ID | Assumption | Risk | M8 model | Status |
|---|---|---|---|---|
| M1 | Our scenario distribution covers reality | A policy tuned to our generator may fail elsewhere | Three families; train on wilderness and urban, test on flood (held out); test on real site maps | done (held-out run pending) |
| M2 | The critic may see the truth | Fine: training only | Critic sees pooled true maps and hidden parameters; the policy never does | kept |
| M3 | Baselines get the same information as the policy | Unfair comparisons otherwise | Rule and sweep plan on each drone's own map and radio group, within radio coverage; adaptive-map option for an adaptive rule | done |
| M4 | One training seed per model | Seed-to-seed variance unknown | `--seed` supported; several seeds for headline results when compute allows | open (compute) |
| M5 | Generated terrain is like real terrain | Real elevation, forest and trail patterns differ from generated noise | Training on generated wilderness; real sites (USGS 3DEP elevation, NLCD tree cover, OpenStreetMap trails via scripts/import_site.py) only for testing | open (Phase 2: train on many real sites) |

---

## Hard test cases

Evaluated separately (`scripts/evaluate.py --field`, wilderness missions):

1. **Unresponsive person** (`wild_hard_unresponsive`)
2. **Evasive person** (`wild_hard_evasive`)
3. **Wrong last-seen point** (`wild_hard_wrong_ipp`)
4. **Person outside the area** (`wild_hard_outside`): nobody can find them; what matters is that the team does not waste the mission and the map's chance "outside" rises
5. **Sensor much worse than assumed** (`wild_hard_weak_sensor`, ×0.4)
6. **Late start** (`wild_hard_late_start`, 12 h)
7. **Radio dead zones** (`wild_hard_radio`, 300 m links)
8. **Behaviour that matches no hypothesis** (`wild_hard_off_model`)

Plus `wild_mix`, `urban_mix`, `flood_mix_heldout` and `wild_mix_adaptive_map`.

## Hard reality

In the conditions above, the truth is drawn from the same statistics the
drones' map is built from, with small errors. That favours a search that
follows the map. Real searches often break it in the ways below. Each is an
option, off by default; the rates are assumptions (`swarmsearch/evaluate.py`,
`HARD`). Conditions: `wild_hard_reality`, `urban_hard_reality` and
`real_catoctin_hard_reality` (all six together), and `wild_hr_<effect>` (one
at a time).

| # | What happens | Option | In the hard-reality conditions |
|---|---|---|---|
| 1 | The person is not who the map assumes: another category, or a distance far from the statistics | `true_category`, `d50_scale`, `p_off_model` | Another category in 35% of wilderness missions; distance log-sd 0.8 (normally 0.35), clipped ×0.25–4; 20–50% follow no known behaviour (normally 5–30%) |
| 2 | Places no camera from the air can see: buildings, cars, culverts, overhangs, thick brush | `air_hidden` | 15% of people (urban 30%); ground teams can still find them, and a close look under the trees sees them at 0.3× |
| 3 | Misses that repeat: camouflage, curled up, in shade | `stealth` | 25% of people seen at 0.3× in colour and thermal, on every look |
| 4 | Manned aircraft working the area | `heli_per_h` | 0.5 holds an hour, each closing a disc of 25–45% of the area's width for 10–30 min |
| 5 | The person is outside the search area | `p_outside` | 10–25% extra (normally 0–5%) |
| 6 | Reports that are wrong | `p_report`, `report_wrong` | A report in 60% of missions, 40% of them wrong (a wrong place, or "far away") |

### Detection rates that are wrong, and calibration (S1b)

`pod_mismatch` makes the true detection chance differ from the assumed
curves by a separate factor at each height and canopy band (open, partial,
dense). With `pod_team`, that error belongs to the team's drones and
detector, the same on every mission (plus a per-mission part, log-sd 0.15).
Conditions `wild_pod_wrong`, `urban_pod_wrong`, `flood_pod_wrong` and
`real_catoctin_pod_wrong` use 20 teams and log-sd 0.6.

What the map can do about it:

- `pod_calib_n`: the team calibrated its detector on earlier flights, with
  this many passes over a known target per height and band, on days of
  varying conditions. The map starts from that estimate.
- `learn_pod`: during the mission, every pass over one of the team's own
  tracked searchers is a detection test with a known answer. Finds are not
  used: too few finds can mean a weak sensor or a person who is not where
  the map says, and the two cannot be told apart. Within one mission this
  evidence is thin (passes over a searcher in about a third of missions).
- `pod_oracle`: the map knows the true rates (an upper bound, not
  realistic).

### Results (cluster, `realism_hard.sbatch`; 300 missions per condition, same missions for every method)

Wrong detection rates; each method's difference from the rule (assumed
curves), in points of share found:

| Condition | Rule | Calibrated | Calibrated + learning | True rates known | Member 4 | Member 4, calibrated |
|---|---|---|---|---|---|---|
| Wilderness | 29.6% | −1.2 ± 1.8 | −1.5 ± 1.8 | −0.9 ± 1.7 | +0.8 ± 2.0 | +2.1 ± 2.1 |
| Urban | 70.3% | +1.7 ± 1.1 | +1.3 ± 1.1 | +0.6 ± 1.2 | +2.4 ± 1.1 | +1.1 ± 1.2 |
| Flood | 47.2% | **+4.4 ± 1.3** | +3.6 ± 1.3 | +3.7 ± 1.2 | +1.1 ± 1.2 | +3.3 ± 1.3 |
| Catoctin | 9.4% | +0.2 ± 1.1 | +0.2 ± 1.1 | +1.1 ± 1.4 | +1.7 ± 1.2 | +1.8 ± 1.3 |

A calibration gets what knowing the true rates is worth. That is a lot in
flood (+4.4, 3.4 standard errors) and little elsewhere. Learning during
the mission adds nothing. Calibrating is cheap and never clearly hurts, so
it should be the default for a fielded team.

Hard reality: the rule against member 4.

| Condition | Rule | Member 4 |
|---|---|---|
| All six, wilderness | 21.2% (normally 30.6%) | −0.1 ± 1.8 |
| All six, urban | 45.9% (normally 71.9%) | +1.0 ± 1.0 |
| All six, Catoctin | 9.4% | −1.3 ± 1.3 |
| 1 wrong category / distance | 31.8% | −0.7 ± 2.1 |
| 2 hidden from the air | 27.9% | +3.1 ± 1.9 |
| 3 hard to see | 28.6% | −0.9 ± 2.3 |
| 4 aircraft holds | 30.2% | +2.6 ± 2.1 |
| 5 outside the area | 23.4% | +2.4 ± 1.9 |
| 6 wrong reports | 32.1% | −0.1 ± 2.1 |

- **Together, the six effects cut the rule's share found by about a third
  in wilderness and urban.**
- **The person outside the area and people hidden from the air hurt most.**
- **A wrong category or distance, and wrong reports, barely hurt.** The
  map's mix of hypotheses absorbs them.
- **Member 4, trained on missions without these effects, keeps no
  advantage when all six act together.**
- **Training on them did not help either** (`realism_hardtrain.sbatch`,
  240 iterations from member 4 with half the missions hard and a third
  with wrong detection rates). With the usual hold toward the rule, every
  validation fell 2 points below the start; with a hold three times
  tighter and half the learning rate, it stayed level (−1 to +2 points,
  each ±1.3). Neither beat member 4, so best.pt stayed member 4. On 300
  hard missions per condition the final model was −1.6 ± 0.9 points
  (urban) to +0.1 (wilderness) against the rule. The rule's advantage
  here is that it updates the map from what is actually seen; a learned
  correction trained on one world does not transfer to a harder one.

## Field checks for a production test

What a real test can measure to calibrate the rows marked *calibrate* (with
volunteers as subjects, never real emergencies):

- **Detection** (S1, S3, P7): for your drone, camera and terrain, run
  sweep-width style trials [8][9]: volunteers in known spots (standing,
  sitting, lying, under canopy, in the open), detections against distance,
  height, time of day and air temperature.
- **Repeated looks** (S2): the same hidden volunteer seen from the same and
  from different directions.
- **Operator review** (S5): time from detection to confirmation, and how
  many planted subjects operators miss over a long session.
- **False alarms** (S4, S8): alerts per flight hour over your terrain, split
  into background (rocks, shadows) and things that move (walkers, animals,
  your own searchers), and how often operators dismiss each from the image.
- **Detector curves** (S7): before field time, fit your detector's recall
  against height and occlusion on public data (NOMAD for colour, HIT-UAV for
  thermal, WiSARD for canopy and day/night [26][27][28]); then check a few
  points in the field.
- **Clues** (K7): plant items (pack, jacket) along volunteers' routes; record
  how often drones and ground teams find them and how far from the person.
- **Battery** (D1): flight time with your payload in your conditions; swap time.
- **Radio** (C1): link range from the base across your terrain.
- **GPS** (D4): position error near cliffs, in valleys and under trees.
- **Behaviour** (P1–P5) cannot be tested on real lost people. Use scripted
  volunteers, including the unresponsive and evasive cases, and replace the
  illustrative category numbers with ISRID statistics [1][2].
- **Your site** (E2): `scripts/import_site.py` turns elevation, tree canopy,
  trail and water layers into a wilderness world, so the policy can be flown
  in simulation on the test area first.

Field tests need the usual permits and safety measures (in the US, Part 107
and a waiver for flight beyond visual line of sight), and a human operator
who can take over at any time.

---

## Sources

1. Koester, R. J. *Lost Person Behavior* (dbS Productions, 2008) and the ISRID database. Overview: https://www.dbs-sar.com/LPB/2ISRID.pdf
2. Koester, ISRID Iceland seminar (2023): https://liu.se/dfsmedia/dd35e243dfb7406993c1815aaf88a675/67768-source/options/download/carer-semnarium-robert-koester-isridiceland-2023-01-19
3. Koester, "The Lost Alzheimer's and Related Disorders Search Subject": https://www.dbs-sar.com/SAR_Research/ALZ.pdf
4. Lin, L. & Goodrich, M. A. (2010). A Bayesian approach to modeling lost person behaviors based on terrain features in wilderness search and rescue. *Computational and Mathematical Organization Theory* 16(3). https://ideas.repec.org/a/spr/comaot/v16y2010i3d10.1007_s10588-010-9066-2.html
5. Goodrich, M. A. et al. (2008). Supporting wilderness search and rescue using a camera-equipped mini UAV. *Journal of Field Robotics*. Technical report: https://faculty.cs.byu.edu/~mike/mikeg/papers/WiSARTechnicalReport2007-1.pdf
6. Land search methods review (DTIC): https://apps.dtic.mil/sti/pdfs/ADA511658.pdf
7. SAROPS, the US Coast Guard's Bayesian search planning system (Metron): https://www.metsci.com/wp-content/uploads/2019/08/Search-and-Rescue-Optimal-Planning-System.pdf
8. Chiacchia, K. B. et al. (2014). Use of the visual range of detection to estimate effective sweep width for land search and rescue based on 10 detection experiments in North America. *Wilderness & Environmental Medicine*. https://plaudit.pub/endorsements/doi:10.1016/J.WEM.2013.09.016
9. Robe, R. Q. & Frost, J. R., sweep width estimation for ground search (DTIC): https://apps.dtic.mil/sti/pdfs/ADA513088.pdf
10. Johannes Kepler University Linz, drone that sees through forest canopy (AAAS summary): https://www.aaas.org/news/rescue-drone-sees-through-thick-forest-track-people
11. Thermal multi-view person detection under canopy (arXiv 2009.08835): https://pdf.arxiv.org/pdf/2009.08835
12. Lost dementia patients study, *BMC Geriatrics*: https://pmc.ncbi.nlm.nih.gov/articles/PMC3141319
13. Predicting lost person behavior (IKAR): https://www.alpine-rescue.org/system/production/article/documents/file/004/113/90ecc0736c02b837fa37891a4ffd75669b3133ee41c347273bb4b0af950d5326/18-Predicting-Lost-Person-Behavior.pdf
14. True versus subjective detection probability of a uniformly optimal search plan (arXiv): https://arxiv.org/html/2601.00350v1
15. Thesis on manual aerial screening for SAR: https://core.ac.uk/download/428350237.pdf
16. Psych-Occlusion: visual psychophysics for aerial detection of occluded persons (WACV 2025): https://arxiv.org/html/2412.05553v1
17. Tobler, W. (1993). Three presentations on geographical analysis and modeling (Tobler's hiking function). NCGIA Technical Report 93-1.
18. Koester, R. J. (2006). Missing Person Behaviour (handout, BSAR): https://www.bsar.org/wp-content/uploads/2008/04/Missing%20Person%20Behaviour%20v1.0.pdf
19. Koester, R. J. et al. (2020). ASD and typically developing children (ISRID). *Journal of Search & Rescue* 4(1): https://journalofsar.com/wp-content/uploads/2020/04/v4-8-Koester-ASD-vTD.pdf.pdf
20. A Pragmatic Approach to Applied Search Theory (2020), Table 1: ISRID hiker, mountain temperate. *Journal of Search & Rescue* 4(1): https://wasspu.org/wp-content/uploads/2021/09/A-Pragmatic-Approach-to-Applied-Search-Theory.pdf
21. New Zealand SAR, Lost Person Behaviour course (ISRID dementia): https://www.nzsar.govt.nz/assets/Downloadable-Files/5.SAR-92-Lost-Person-Behaviour-v5.pdf
22. Jacobs, M. (2016). Terrain Based Probability Models for SAR, Table 1: https://mra.org/wp-content/uploads/2016/05/TerrainProbabilityModelsReport.pdf
23. Hambrecht, L. et al. (2019). Detecting 'poachers' with drones: factors influencing the probability of detection with TIR and RGB imaging in miombo woodlands, Tanzania. *Biological Conservation* 233: 109–117. Logistic fits per unit canopy: RGB −4.48, thermal −2.51; RGB 100 m vs 70 m −0.92
24. Gotovac, S. et al. (2020). *Remote Sensing* 12: 3295 (people in HERIDAL drone images at 50 m: SAR members' recall 66% unaided and 72% with detector cues; detector recall 90%). Dataset: http://ipsar.fesb.unist.hr/HERIDAL%20database.html
25. Koester, R. J., interview on drone sweep width (no published drone sweep-width study as of 2026); ground sweep width day about 64 m vs night about 22 m (correction 0.34)
26. NOMAD: natural occluded multi-scale aerial dataset (2023), 100 actors at 10–90 m with 10 visibility levels, CC BY 4.0: https://github.com/ArtRuss/NOMAD
27. HIT-UAV: high-altitude infrared thermal dataset (2023), 60–130 m, altitude and day/night per image. *Scientific Data*: https://github.com/suojiashun/HIT-UAV-Infrared-Thermal-Dataset
28. Broyles, D. et al. (2022). WiSARD: a labeled visual and thermal image dataset for wilderness search and rescue. IROS 2022; canopy and light tags; thermal recall 0.96 vs visual 0.85 (YOLOv5): https://sites.google.com/uw.edu/wisard/
29. Schedl, D. C., Kurmi, I. & Bimber, O. (2020). Search and rescue with airborne optical sectioning. *Nature Machine Intelligence* 2: 783–790; single thermal frame AP 24.8% under dense forest vs 92.2% integrated. Data: https://doi.org/10.5281/zenodo.3894774
