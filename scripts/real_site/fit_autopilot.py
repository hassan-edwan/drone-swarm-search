"""Fit the flight controller's model of the autopilot to ArduPilot SITL flights logged with
scripts/real_site/sitl_learned.py --log-steps.

    python scripts/real_site/fit_autopilot.py --flights runs/realism/sitl_fit/flights.jsonl \\
        --out swarmsearch/autopilot_fit.json

The model (swarmsearch/learned_flight.py, Autopilot): a command reaches the autopilot after a delay;
the autopilot's target velocity moves toward it with time constant tau1 and at most a_max of
acceleration; the copter's velocity follows that target with time constant tau2. Horizontal and
vertical have their own constants; yaw rate follows its command with time constant tau_yaw. The fit
replays each logged flight's commands open-loop through the model, from the flight's first state, and
minimises the squared velocity (and yaw-rate) error at every control tick. The delay here is what
ArduPilot adds after the command was sent: the logs carry the send time of every command.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

H = 0.01  # simulation step (s)
TRAIN = dict(delay=0.0, tau1=0.25, tau2=0.0, a_max=3.0, tau1_z=0.25, tau2_z=0.0, a_max_z=3.0, tau_yaw=0.0)


def load(path, min_steps=30):
    F = []
    for line in open(path):
        r = json.loads(line)
        S = np.array(r.get("steps", []), float)
        if len(S) >= min_steps:
            F.append(S)
    return F


def simulate(S, p):
    """Replay one flight's commands; -> velocities (n, 3) and yaw rates (n) predicted at its ticks, and the
    measured yaw rates."""
    t = S[:, 0].tolist()
    cmd = S[:, 6:9].tolist()
    yr = S[:, 9].tolist()
    ts = (S[:, 10] + p["delay"]).tolist()
    n = len(t)
    vx, vy, vz = S[0, 1:4].tolist()
    sx, sy, sz = vx, vy, vz
    r = 0.0
    t1, t1z = max(p["tau1"], H), max(p["tau1_z"], H)
    t2, t2z, ty = p["tau2"], p["tau2_z"], p["tau_yaw"]
    am, amz = p["a_max"], p["a_max_z"]
    out_v = np.zeros((n, 3))
    out_r = np.zeros(n)
    out_v[0] = (vx, vy, vz)
    k = -1
    cx = cy = cz = cr = 0.0
    tt = t[0]
    for i in range(1, n):
        acc = 0.0
        while tt < t[i] - 1e-9:
            while k + 1 < n and ts[k + 1] <= tt:
                k += 1
                cx, cy, cz = cmd[k]
                cr = yr[k]
            ax, ay, az = (cx - sx) / t1, (cy - sy) / t1, (cz - sz) / t1z
            nh = math.hypot(ax, ay)
            if nh > am:
                ax, ay = ax * am / nh, ay * am / nh
            if az > amz:
                az = amz
            elif az < -amz:
                az = -amz
            sx += ax * H
            sy += ay * H
            sz += az * H
            if t2 <= H:
                vx, vy = sx, sy
            else:
                vx += (sx - vx) * H / t2
                vy += (sy - vy) * H / t2
            vz = sz if t2z <= H else vz + (sz - vz) * H / t2z
            r = cr if ty <= H else r + (cr - r) * H / ty
            acc += r * H
            tt += H
        out_v[i] = (vx, vy, vz)
        out_r[i] = acc / max(t[i] - t[i - 1], 1e-3)
    yaw = S[:, 5]
    dy = (np.diff(yaw) + math.pi) % (2 * math.pi) - math.pi
    meas_r = np.concatenate([[0.0], dy / np.maximum(np.diff(S[:, 0]), 1e-3)])
    return out_v, out_r, meas_r


def errors(F, p):
    eh, ez, ey = [], [], []
    for S in F:
        v, r, mr = simulate(S, p)
        d = v - S[:, 1:4]
        eh.append(np.hypot(d[:, 0], d[:, 1])[1:])
        ez.append(np.abs(d[:, 2])[1:])
        ey.append(np.abs(r - mr)[1:])
    eh, ez, ey = map(np.concatenate, (eh, ez, ey))
    return dict(h_rmse=float(np.sqrt(np.mean(eh ** 2))), h_mean=float(np.mean(eh)),
                z_rmse=float(np.sqrt(np.mean(ez ** 2))), z_mean=float(np.mean(ez)),
                yaw_rmse_deg=float(np.degrees(np.sqrt(np.mean(ey ** 2)))))


KEYS = ["delay", "tau1", "tau2", "a_max", "tau1_z", "tau2_z", "a_max_z", "tau_yaw"]
LO = dict(delay=0.0, tau1=0.01, tau2=0.0, a_max=0.5, tau1_z=0.01, tau2_z=0.0, a_max_z=0.3, tau_yaw=0.0)
HI = dict(delay=0.3, tau1=1.5, tau2=1.5, a_max=10.0, tau1_z=2.0, tau2_z=2.0, a_max_z=10.0, tau_yaw=1.5)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--flights", default="runs/realism/sitl_fit/flights.jsonl")
    ap.add_argument("--holdout", type=int, default=6, help="flights kept out of the fit, to check it")
    ap.add_argument("--out", default="swarmsearch/autopilot_fit.json")
    a = ap.parse_args()
    from scipy.optimize import minimize
    F = load(a.flights)
    fit, test = F[:-a.holdout], F[-a.holdout:]
    print(f"{len(F)} flights, {sum(len(S) for S in F)} control ticks; fitting on {len(fit)}, checking on {len(test)}")

    def unpack(x):
        return {k: float(np.clip(x[i], LO[k], HI[k])) for i, k in enumerate(KEYS)}

    def loss(x):
        e = errors(fit, unpack(x))
        return e["h_rmse"] ** 2 + e["z_rmse"] ** 2 + 0.25 * math.radians(e["yaw_rmse_deg"]) ** 2

    x0 = np.array([0.05, 0.3, 0.2, 3.0, 0.5, 0.2, 2.0, 0.2])
    best = None
    for start in (x0, np.array([0.0, 0.25, 0.0, 3.0, 0.25, 0.0, 3.0, 0.0]), np.array([0.1, 0.6, 0.4, 2.0, 1.0, 0.4, 1.0, 0.4])):
        res = minimize(loss, start, method="Nelder-Mead", options=dict(maxiter=600, xatol=1e-3, fatol=1e-6))
        print(f"  start {np.round(start, 2)} -> loss {res.fun:.4f}", flush=True)
        if best is None or res.fun < best.fun:
            best = res
    p = unpack(best.x)
    out = dict(params={k: round(v, 3) for k, v in p.items()},
               fit=errors(fit, p), check=errors(test, p),
               training_model=dict(params=TRAIN, fit=errors(fit, TRAIN), check=errors(test, TRAIN)),
               flights=len(F), source=a.flights)
    print(json.dumps(out, indent=1))
    Path(a.out).write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
