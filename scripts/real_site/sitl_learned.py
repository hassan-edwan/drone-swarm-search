"""Fly the learned under-canopy flight controller (swarmsearch/learned_flight.py) with ArduPilot in the loop.

    python scripts/real_site/sitl_learned.py --policy runs/realism/flight/best.pt --ardupilot ~/ardupilot \\
        --flights 200 --winds 0.5 2.0 --slots 60 --out runs/realism/sitl_flight
    python scripts/real_site/sitl_learned.py --backend mock --flights 4 --slots 2      # check without ArduPilot

In training and in scripts/train_flight.py the autopilot is a model: the drone reaches the commanded
velocity with a 0.25 s time constant and at most 3 m/s^2, plus gusts. Here that model is replaced by
ArduPilot's copter firmware in software-in-the-loop (SITL): its real position, velocity and attitude
controllers, a simulated quadcopter's physics, sensors and EKF, and wind with turbulence. Everything
else stays as in training, on the same 200 held-out flights (east half of the site, real-world draws 11
and 12, half with camera navigation and half with GPS):

- each 0.1 s of simulated time the controller reads the copter's TRUE position, velocity and heading
  from SITL, senses the real world from there (depth rays, its memory), and decides;
- the command goes through the same safety layer and height band, then to ArduPilot as a GUIDED-mode
  velocity and yaw-rate target over MAVLink (SET_POSITION_TARGET_LOCAL_NED), as a companion computer
  would send it, --delay (50 ms) after the state it was computed from (training had no delay);
- collisions, arrival and time-outs are judged on the true track against the real world.

SITL's ground is flat; its height above home is taken as the height above the terrain below (the
copter holds height with a rangefinder, as assumed in training). Navigation errors (camera drift, GPS
under the crowns) use the simulator's models on top of the true track, as in training, so a difference
from train_flight.py's results comes from the flight control alone. The route planner (current
method) and the same with tighter clearances fly the same flights the same way.

Writes one JSON line per flight to <out>/flights.jsonl (re-running skips flights already done) and
the summary to <out>/summary.md.
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from swarmsearch import learned_flight as lf  # noqa: E402

M_PER_DEG_LAT = 110_540.0
HOME = (39.62, -77.47)  # any point: SITL's world is flat and only offsets from home are used
MASK_VEL_YAWRATE = 1 | 2 | 4 | 64 | 128 | 256 | 1024  # use velocity and yaw rate; ignore position, accel, yaw

_W = None
_SLOT = None


# ---------------------------------------------------------------------------------------------- backends
class SitlCopter:
    """One ArduCopter SITL process, driven over MAVLink with velocity and yaw-rate targets."""

    def __init__(self, slot, a, wind, wind_dir):
        from real_site.sitl_fly import PARAMS, Copter
        self.kx = 111_320.0 * math.cos(math.radians(HOME[0]))
        wd = Path(a.workdir or (Path(a.out) / "sitl_work")) / f"slot_{slot}"
        c = Copter(slot, Path(a.ardupilot).expanduser() / "arducopter", Path(a.ardupilot).expanduser() / "copter.parm",
                   (HOME[0], HOME[1], 100.0), wd, a.speedup, wind, wind_dir)
        # the training model's limits for the autopilot: 3 m/s^2; turbulence under the crowns
        c.params = {**PARAMS, "WP_ACC": lf.A_MAX, "SIM_WIND_SPD": wind, "SIM_WIND_DIR": wind_dir,
                    "SIM_WIND_TURB": a.turb}
        self.c, self.mav = c, c.mavutil.mavlink
        c.cmd(self.mav.MAV_CMD_SET_MESSAGE_INTERVAL, self.mav.MAVLINK_MSG_ID_SIMSTATE, 1e6 / 50)
        c.cmd(self.mav.MAV_CMD_SET_MESSAGE_INTERVAL, self.mav.MAVLINK_MSG_ID_LOCAL_POSITION_NED, 1e6 / 50)
        self.yaw_ned = None
        self.truth = None

    def poll(self):
        c = self.c
        while True:
            msg = c.m.recv_match(blocking=False)
            if msg is None:
                return
            tp = msg.get_type()
            if tp == "LOCAL_POSITION_NED":
                c.pos = (msg.x, msg.y, msg.z, msg.vx, msg.vy, msg.vz)
                c.t_boot = max(c.t_boot, msg.time_boot_ms / 1000.0)
            elif tp == "SIMSTATE":
                self.truth = (msg.lat * 1e-7, msg.lng * 1e-7)
                self.yaw_ned = msg.yaw
            elif hasattr(msg, "time_boot_ms"):
                c.t_boot = max(c.t_boot, msg.time_boot_ms / 1000.0)

    def _wait(self, cond, timeout_sim, step=0.01):
        c = self.c
        t0, wall = c.t_boot, time.time()
        while True:
            self.poll()
            if cond():
                return True
            if c.t_boot - t0 > timeout_sim or time.time() - wall > timeout_sim + 60:
                return False
            time.sleep(step)

    def takeoff(self, h, yaw_math):
        c, mav = self.c, self.mav
        if not self._wait(lambda: c.pos is not None and self.truth is not None, 120):
            return "no position from SITL"
        missing = c.set_params()
        if missing:
            print(f"warning: parameters not accepted by this firmware: {missing}", flush=True)
        self._wait(lambda: False, 15)  # let the EKF settle
        for _ in range(12):
            c.set_mode("GUIDED")
            self._wait(lambda: c.m.flightmode == "GUIDED", 3)
            if not c.m.motors_armed():
                c.cmd(mav.MAV_CMD_COMPONENT_ARM_DISARM, 1, 21196)
                self._wait(lambda: c.m.motors_armed(), 3)
            c.cmd(mav.MAV_CMD_NAV_TAKEOFF, 0, 0, 0, 0, 0, 0, h)
            if self._wait(lambda: c.pos is not None and -c.pos[2] > 0.5 * h, 20):
                break
        else:
            return "did not take off"
        if not self._wait(lambda: -c.pos[2] > h - 0.3, 60):
            return "did not reach the start height"
        # face along the route (training starts that way), then hold still
        yaw_deg = math.degrees(math.pi / 2 - yaw_math) % 360
        c.cmd(mav.MAV_CMD_CONDITION_YAW, yaw_deg, 60, 0, 0)
        self._wait(lambda: self.yaw_ned is not None and
                   abs((self.yaw_ned - math.radians(yaw_deg) + math.pi) % (2 * math.pi) - math.pi) < 0.05, 20)
        self.send(0.0, 0.0, 0.0, 0.0)
        self._wait(lambda: False, 2)
        return ""

    def state(self):
        """(sim time, east, north from home (true), height above home, velocity east, north, up, yaw)."""
        self.poll()
        c = self.c
        lat, lon = self.truth
        x, y, z, vx, vy, vz = c.pos
        return (c.t_boot, (lon - HOME[1]) * self.kx, (lat - HOME[0]) * M_PER_DEG_LAT, -z, vy, vx, -vz,
                math.pi / 2 - self.yaw_ned)

    def wait_until(self, t_sim):
        self._wait(lambda: self.c.t_boot >= t_sim, 30, step=0.001)

    def send(self, ve, vn, vu, yaw_rate_math):
        c = self.c
        c.m.mav.set_position_target_local_ned_send(
            int(c.t_boot * 1000) & 0xFFFFFFFF, c.m.target_system, c.m.target_component,
            self.mav.MAV_FRAME_LOCAL_NED, MASK_VEL_YAWRATE, 0, 0, 0, vn, ve, -vu, 0, 0, 0, 0, -yaw_rate_math)

    def close(self):
        self.c.close()


class MockCopter:
    """Stands in for SITL to check this script without ArduPilot: a second-order velocity response
    (slower than the training model's), a 50 ms command delay and turbulence."""

    def __init__(self, slot, a, wind, wind_dir):
        self.rng = np.random.default_rng(slot)
        self.t, self.p, self.v, self.yaw, self.yr = 0.0, np.zeros(3), np.zeros(3), 0.0, 0.0
        self.q = []  # delayed commands (time, v, yaw rate)
        self.acc = np.zeros(3)
        self.turb = a.turb * wind

    def takeoff(self, h, yaw_math):
        self.t, self.p[2], self.yaw = 30.0, h, yaw_math
        return ""

    def _advance(self, t_end, dt=0.01):
        cmd, yr = np.zeros(3), 0.0
        while self.t < t_end - 1e-9:
            while self.q and self.q[0][0] <= self.t:
                _, cmd_, yr_ = self.q.pop(0)
                self.cmd_now = (cmd_, yr_)
            cmd, yr = getattr(self, "cmd_now", (np.zeros(3), 0.0))
            a_des = np.clip((cmd - self.v) / 0.35, -lf.A_MAX, lf.A_MAX)
            self.acc += (a_des - self.acc) * dt / 0.15  # attitude lag
            gust = self.rng.normal(0, self.turb * 0.3, 3) * np.array([1, 1, 0.3])
            self.v = self.v + self.acc * dt + gust * dt
            self.p = self.p + self.v * dt
            self.yaw += yr * dt
            self.t += dt

    def state(self):
        return (self.t, self.p[0], self.p[1], self.p[2], self.v[0], self.v[1], self.v[2], self.yaw)

    def wait_until(self, t_sim):
        self._advance(t_sim)

    def send(self, ve, vn, vu, yaw_rate_math):
        self.q.append((self.t + 0.05, np.array([ve, vn, vu]), yaw_rate_math))
        self._advance(self.t + 0.003)  # the controller's own compute time

    def close(self):
        pass


# --------------------------------------------------------------------------------------------- one flight
def _init(counter, lock):
    global _SLOT
    with lock:
        _SLOT = counter.value
        counter.value += 1


def fly_one(job):
    import torch
    torch.set_num_threads(1)
    a, method, wind, k, (ep, truth, nav, seed), state = job
    task = lf.UnderTask(_W, truth, ep, seed=seed, nav=nav,
                        autopilot=dict(lf.AP_FIT, send=a.delay) if a.backend == "model" and a.model_ap == "fit" else None)
    row = dict(method=method, wind=wind, k=k, nav=nav, truth=truth)
    if method == "learned":
        from train_flight import make_net
        net = make_net()
        net.load_state_dict(state)
        net.eval()

        def policy(o):
            with torch.no_grad():
                return net.pi(torch.as_tensor(o)[None])[0].numpy()
        planner = None
    else:
        planner = lf.RoutePlanner(task, tight=method == "tight")
        policy = None
    if a.backend == "model":  # the training model of the autopilot, for reference
        r = lf.fly(task, policy if planner is None else ("tight" if method == "tight" else None))
        d = float(np.hypot(*(task.p[:2] - np.array(ep.goal))))
        row.update(outcome=r.outcome, hit=r.hit, time_s=r.time_s, path_m=r.path_m, final_d=d,
                   min_clear=float(r.min_clear), within15=bool(d <= 15.0 and r.outcome != "collided"))
        return row
    Copter = SitlCopter if a.backend == "sitl" else MockCopter
    cop = None
    w0 = time.time()
    try:
        cop = Copter(_SLOT, a, wind, a.wind_dir)
        err = cop.takeoff(float(task.p[2]), task.yaw)
        if err:
            row.update(error=err)
            return row
        if planner is not None:
            # "stop and re-plan": hover while re-planning. The copter hovers for as long as the computation
            # takes here (CPU and --speedup dependent); the flight clock is charged the planner's own 1 s
            # stop instead, as in training, so its times do not depend on this machine.
            def wrap(f):
                def g():
                    cop.send(0.0, 0.0, 0.0, 0.0)
                    t_a = cop.state()[0]
                    ok = f()
                    cop.wait_until(t_a + 1.0)
                    hold[0] += max(0.0, cop.state()[0] - t_a - 1.0)
                    return ok
                return g
            for nm in ("_replan", "_tight_replan"):
                setattr(planner, nm, wrap(getattr(planner, nm)))
        hold = [0.0]  # sim time spent re-planning beyond the 1 s stop (not charged)
        t0, x0, y0, h0, *_ = cop.state()
        # the SITL home is placed so the copter starts at the flight's start point
        off = np.array(ep.start, float) - np.array([x0, y0])
        task.p = np.array([ep.start[0], ep.start[1], h0])
        o = task.obs()
        t_next = t0
        prev = task.p.copy()
        lat, verr, dts, track, steps = [], [], [], [], []
        last_cmd = np.zeros(3)
        t_prev = t0
        while True:
            t_next += lf.DT
            cop.wait_until(t_next)
            t, x, y, h, ve, vn, vu, yaw = cop.state()
            t_next = max(t_next, t)  # after a late tick, the next one is a full period later
            task.p = np.array([x + off[0], y + off[1], h])
            task.v = np.array([ve, vn, vu])
            task.yaw = (yaw + math.pi) % (2 * math.pi) - math.pi
            dt = max(t - t_prev - hold[0], 1e-3)
            hold[0] = 0.0
            dts.append(dt)
            verr.append(float(np.linalg.norm(task.v - last_cmd)))
            step = float(np.hypot(*(task.p[:2] - prev[:2])))
            prev, t_prev = task.p.copy(), t
            o, _, done = task.after_move(task.last, step, dt=dt)
            if len(track) == 0 or t - track[-1][0] >= 0.5 or done:
                track.append([round(t - t0, 2), round(float(task.p[0]), 2), round(float(task.p[1]), 2),
                              round(float(task.p[2]), 2), round(float(task.yaw), 3)])
            if done:
                break
            if planner is not None:
                n_re = planner.replans
                act = planner.act()
                if planner.replans > n_re:  # the 1 s act() adds is now flown (hovering): do not count it twice
                    dt_stop = 1.0 * (planner.replans - n_re)
                    task.t -= dt_stop
                if act is None:
                    task.res.outcome = "aborted"
                    cop.send(0.0, 0.0, 0.0, 0.0)
                    break
            else:
                act = policy(o)
            act, cmd, yr = task.command(act)
            task.last = act
            if a.delay > 0:  # sensing, inference and the link to the autopilot take time
                cop.wait_until(t + a.delay)
            cop.send(float(cmd[0]), float(cmd[1]), float(cmd[2]), yr)
            last_cmd = cmd
            t_sent = cop.state()[0]
            lat.append(t_sent - t)
            if a.log_steps:  # state at the tick, then the command and when it was sent (for fit_autopilot.py)
                steps.append([round(t - t0, 3), round(ve, 3), round(vn, 3), round(vu, 3), round(h, 3),
                              round(float(task.yaw), 4), round(float(cmd[0]), 3), round(float(cmd[1]), 3),
                              round(float(cmd[2]), 3), round(yr, 4), round(t_sent - t0, 3)])
        r = task.res
        d = float(np.hypot(*(task.p[:2] - np.array(ep.goal))))
        row.update(outcome=r.outcome, hit=r.hit, time_s=r.time_s, path_m=r.path_m, final_d=d,
                   min_clear=float(r.min_clear), within15=bool(d <= 15.0 and r.outcome != "collided"),
                   ctrl_dt=float(np.mean(dts)), ctrl_dt_max=float(np.max(dts)),
                   latency_ms=1000 * float(np.mean(lat)) if lat else 0.0,
                   latency_med_ms=1000 * float(np.median(lat)) if lat else 0.0,
                   latency_p95_ms=1000 * float(np.percentile(lat, 95)) if lat else 0.0,
                   ctrl_dt_med=float(np.median(dts)),
                   vel_err=float(np.mean(verr)), replans=planner.replans if planner else 0,
                   wall_s=round(time.time() - w0, 1), track=track)
        if a.log_steps:
            row["steps"] = steps
        return row
    except Exception as e:  # noqa: BLE001
        row.update(error=repr(e))
        return row
    finally:
        if cop is not None:
            cop.close()


# ------------------------------------------------------------------------------------------------ summary
def summarise(rows):
    out = {}
    for r in rows:
        out.setdefault((r["method"], r["wind"]), []).append(r)
    lines = ["| Method | Wind under the crowns (m/s) | Navigation | Flights | Within 5 m | Within 15 m | Collided | "
             "Gave up | Timeout | Time to the close look | Velocity error (m/s) | Control period (s) |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    order = {"planner": 0, "tight": 1, "learned": 2}
    for (m, w), R in sorted(out.items(), key=lambda z: (z[0][1], order.get(z[0][0], 9))):
        for nav in ("all", "vio", "gps"):
            S = [r for r in R if "outcome" in r and (nav == "all" or r["nav"] == nav)]
            if not S:
                continue
            f = lambda o: 100 * np.mean([r["outcome"] == o for r in S])  # noqa: E731
            tc = [r["time_s"] for r in S if r["outcome"] == "reached"]
            ve = [r["vel_err"] for r in S if "vel_err" in r]
            cp = [r["ctrl_dt"] for r in S if "ctrl_dt" in r]
            lines.append(f"| {m} | {w:g} | {nav} | {len(S)} | {f('reached'):.1f}% | "
                         f"{100 * np.mean([r['within15'] for r in S]):.1f}% | {f('collided'):.1f}% | "
                         f"{f('aborted'):.1f}% | {f('timeout'):.1f}% | "
                         f"{np.mean(tc) if tc else float('nan'):.1f} s | "
                         f"{np.mean(ve) if ve else float('nan'):.2f} | {np.mean(cp) if cp else float('nan'):.3f} |")
    errs = [r for r in rows if "error" in r]
    hits = {}
    for r in rows:
        if r.get("outcome") == "collided":
            hits.setdefault(r["method"], []).append(f"{r['hit']} ({r['nav']}, wind {r['wind']:g})")
    txt = "\n".join(lines)
    if hits:
        txt += "\n\nCollisions: " + "; ".join(f"{m}: {', '.join(v)}" for m, v in hits.items())
    if errs:
        txt += f"\n\n{len(errs)} flights did not start: " + ", ".join(sorted({r['error'][:60] for r in errs}))
    return txt


def main():
    global _W
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy", default="runs/realism/flight/best.pt")
    ap.add_argument("--methods", nargs="+", default=["learned", "planner", "tight"])
    ap.add_argument("--flights", type=int, default=200)
    ap.add_argument("--val-truths", type=int, nargs="+", default=[11, 12])
    ap.add_argument("--winds", type=float, nargs="+", default=[0.5, 2.0],
                    help="mean wind under the crowns, m/s (about a tenth of the wind above them)")
    ap.add_argument("--wind-dir", type=float, default=270.0)
    ap.add_argument("--turb", type=float, default=1.0, help="SIM_WIND_TURB")
    ap.add_argument("--delay", type=float, default=0.05,
                    help="seconds from the state the controller reads to its command reaching ArduPilot")
    ap.add_argument("--backend", default="sitl", choices=["sitl", "mock", "model"])
    ap.add_argument("--ardupilot", default="~/ardupilot")
    ap.add_argument("--speedup", type=float, default=4.0)
    ap.add_argument("--slots", type=int, default=4)
    ap.add_argument("--workdir", default="")
    ap.add_argument("--model-ap", default="old", choices=["old", "fit"],
                    help="backend model: the first training model of the autopilot, or the fit to ArduPilot "
                         "(with --delay as the send delay)")
    ap.add_argument("--log-steps", action="store_true",
                    help="record every control step (state, command, send time) for fit_autopilot.py")
    ap.add_argument("--only", type=int, nargs="*", default=None, help="fly only these flight numbers")
    ap.add_argument("--out", default="runs/realism/sitl_flight")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    import torch
    import train_flight as tf
    _W = lf.Worlds(truth_seeds=tuple(a.val_truths))
    tf._W = _W
    vf = tf.val_flights(a.flights, a.val_truths)
    state = None
    if "learned" in a.methods:
        ck = torch.load(a.policy, weights_only=False, map_location="cpu")
        state = ck["net"]
        lf.set_hist(ck.get("hist", 0))  # before the workers fork
    tag = a.backend + ("_fit" if a.backend == "model" and a.model_ap == "fit" else "")
    path = out / ("flights.jsonl" if a.backend == "sitl" else f"flights_{tag}.jsonl")
    done = set()
    rows = []
    if path.exists():
        for line in open(path):
            r = json.loads(line)
            if "error" not in r:
                rows.append(r)
                done.add((r["method"], r["wind"], r["k"]))
    jobs = [(a, m, w, k, f, state if m == "learned" else None)
            for w in a.winds for k, f in enumerate(vf) for m in a.methods
            if (m, w, k) not in done and (a.only is None or k in a.only)]
    if a.backend == "model":
        jobs = [j for j in jobs if j[2] == a.winds[0]]
    print(f"{len(jobs)} flights to fly ({len(done)} done), {a.slots} at once, backend {a.backend}", flush=True)
    ctx = mp.get_context("fork")
    counter, lock = ctx.Value("i", 0), ctx.Lock()
    t0 = time.time()
    with ctx.Pool(a.slots, initializer=_init, initargs=(counter, lock), maxtasksperchild=None) as pool, \
            open(path, "a") as fh:
        for i, r in enumerate(pool.imap_unordered(fly_one, jobs)):
            fh.write(json.dumps(r) + "\n")
            fh.flush()
            if "error" not in r:
                rows.append(r)
            if (i + 1) % 20 == 0 or i + 1 == len(jobs):
                print(f"  {i + 1}/{len(jobs)} flights ({time.time() - t0:.0f} s); last: {r['method']} "
                      f"wind {r['wind']:g} -> {r.get('outcome', r.get('error'))}", flush=True)
    txt = summarise(rows)
    print(txt)
    (out / ("summary.md" if a.backend == "sitl" else f"summary_{tag}.md")).write_text(txt + "\n")


if __name__ == "__main__":
    main()
