"""Collect the recorded ArduPilot SITL close-look flights of each controller into swarmsearch/close_looks.json,
which search missions draw from (FieldScenario.close_look; scripts/joint_eval.py).

    python scripts/real_site/close_look_stats.py

Each entry is (outcome, seconds from the start under the crowns to arrival, giving up, collision or timeout),
for the 200 held-out flights flown with ArduPilot SITL (scripts/real_site/sitl_learned.py).
"""

import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = {  # name: (flights file, method, winds)
    "planner": ("runs/realism/sitl_flight/flights.jsonl", "planner", (0.5,)),
    "learned_first": ("runs/realism/sitl_flight/flights.jsonl", "learned", (0.5, 2.0)),
    "learned_scratch": ("runs/realism/sitl_flight_ap0/flights.jsonl", "learned", (0.5, 2.0)),
    "learned_tuned": ("runs/realism/sitl_flight_ap/flights.jsonl", "learned", (0.5, 2.0)),
}


def main():
    out = {}
    for name, (path, method, winds) in SRC.items():
        F = [json.loads(l) for l in open(ROOT / path)]
        F = [r for r in F if r["method"] == method and float(r["wind"]) in winds]
        out[name] = [[r["outcome"], round(float(r["time_s"]), 1)] for r in F]
        c = Counter(o for o, _ in out[name])
        print(f"{name}: {len(F)} flights, " + ", ".join(f"{k} {v / len(F):.1%}" for k, v in sorted(c.items())),
              file=sys.stderr)
    json.dump(dict(source="ArduPilot SITL, 200 held-out close-look flights per wind", flights=out),
              open(ROOT / "swarmsearch/close_looks.json", "w"))


if __name__ == "__main__":
    main()
