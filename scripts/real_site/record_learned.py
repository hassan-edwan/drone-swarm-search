"""Record one under-canopy flight of the learned controller or the route planner for render_avoid.py.

    python scripts/real_site/record_learned.py --policy runs/realism/flight/best.pt --scan 40      # find flights
    python scripts/real_site/record_learned.py --policy runs/realism/flight/best.pt --flight 7 --method learned \\
        --out /tmp/learned_7.pkl
    python scripts/real_site/render_avoid.py --rec /tmp/learned_7.pkl --world 11 --title "Learned flight controller" \\
        --out results/figures/learned_flight.mp4

The flights are scripts/train_flight.py's held-out validation flights (east half of the site, real-world
draws 11 and 12; even numbers with camera navigation, odd with GPS). Methods: learned (the trained
controller), planner (the current method: map route, stop and re-plan), tight (the same, tighter
clearances). The record has what render_avoid.py draws: the true track and heading, the map route,
re-planned routes and their stops, and every point the depth camera detected.
"""

from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from swarmsearch import learned_flight as lf  # noqa: E402


def record(W, flight, method, policy):
    ep, truth, nav, seed = flight
    task = lf.UnderTask(W, truth, ep, seed=seed, nav=nav)
    T = task.T
    planner = lf.RoutePlanner(task, tight=method == "tight") if method != "learned" else None
    trace, yaw, local, nlocal, events, plans = [], [], [], [], [], []

    def snap():
        z = float(T.ground(task.p[0], task.p[1]) + task.p[2])
        trace.append((task.t, float(task.p[0]), float(task.p[1]), z, "under"))
        yaw.append(float(task.yaw))

    def new_points(before):
        mi, mj, mk = np.nonzero(task.mem & ~before)
        x = task.cx - lf.MEM / 2 + mj + 0.5 - task.odom[0]
        y = task.cy + lf.MEM / 2 - mi - 0.5 - task.odom[1]
        local.extend(zip(x.tolist(), y.tolist(), (mk + 0.5).tolist()))

    snap()
    new_points(np.zeros_like(task.mem))
    nlocal.append(len(local))
    o = task.obs()
    route0 = planner.route.copy() if planner is not None else ep.route
    while True:
        if planner is not None:
            n0 = planner.replans
            a = planner.act()
            if planner.replans > n0:
                events.append(("stop and re-plan", task.t - 1.0))
                plans.append((len(nlocal) - 1, [(float(x), float(y), float(T.ground(x, y) + lf.f3.LOW_M), "under")
                                                for x, y in planner.route]))
            if a is None:
                task.res.outcome = "aborted"
                break
        else:
            a = policy(o)
        before = task.mem.copy()
        o, _, done = task.step(a)
        snap()
        new_points(before)
        nlocal.append(len(local))
        if done:
            break
    r = task.res
    plan0 = [(float(x), float(y), float(T.ground(x, y) + lf.f3.LOW_M), "under") for x, y in route0]
    return dict(trace=trace, yaw=yaw, events=events, outcome=r.outcome, reached=r.outcome == "reached",
                replans=planner.replans if planner else 0, planned_s=ep.length / lf.f3.LOW_MPS, time_s=r.time_s,
                detected=len(local), plan0=plan0, plans=plans, local=np.array(local, float).reshape(-1, 3),
                nlocal=nlocal, target=tuple(ep.goal), start=tuple(ep.start), check=-1, world=truth, nav=nav,
                hit=r.hit, method=method)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy", default="runs/realism/flight/best.pt")
    ap.add_argument("--flights", type=int, default=200)
    ap.add_argument("--val-truths", type=int, nargs="+", default=[11, 12])
    ap.add_argument("--flight", type=int, default=0)
    ap.add_argument("--method", default="learned", choices=["learned", "planner", "tight"])
    ap.add_argument("--scan", type=int, default=0, help="fly the first N flights with all three; print outcomes")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    import torch
    import train_flight as tf
    W = lf.Worlds(truth_seeds=tuple(a.val_truths))
    tf._W = W
    vf = tf.val_flights(a.flights, a.val_truths)
    net = tf.make_net()
    net.load_state_dict(torch.load(a.policy, weights_only=False, map_location="cpu")["net"])
    net.eval()

    def policy(o):
        with torch.no_grad():
            return net.pi(torch.as_tensor(o)[None])[0].numpy()
    if a.scan:
        for k in range(a.scan):
            out = []
            for m in ("planner", "tight", "learned"):
                r = record(W, vf[k], m, policy)
                out.append(f"{m} {r['outcome']:9s} {r['time_s']:5.1f}s re-plans {r['replans']:2d}")
            print(f"flight {k:3d} ({vf[k][2]}, world {vf[k][1]}, route {vf[k][0].length:4.0f} m): " + " | ".join(out),
                  flush=True)
        return
    rec = record(W, vf[a.flight], a.method, policy)
    pickle.dump(rec, open(a.out, "wb"))
    print(f"flight {a.flight} {a.method}: {rec['outcome']} in {rec['time_s']:.1f} s, {rec['replans']} re-plans, "
          f"{rec['detected']} points detected -> {a.out}")


if __name__ == "__main__":
    main()
