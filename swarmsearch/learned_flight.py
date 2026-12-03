"""A learned flight controller for under-canopy flight: velocity commands from what the drone sees.

Under the crowns, today's drone follows a route planned on the MAP (flight3d.VoxPlanner) with a
path-following controller and stops to re-plan when its depth camera sees something in the way
(fly_exec). Here a neural network replaces that path following: every 0.1 s it chooses a velocity
(forward, sideways, up/down, in the drone's own frame) and a turn rate, which an autopilot (ArduPilot /
PX4 in guided mode take exactly this over MAVLink) then flies.

What the network sees (nothing from the real world that the drone could not measure):
- its depth camera: 33 rays over the forward 90 x 50 degrees plus one up, to 8 m (dark under the
  crowns); each real voxel a ray meets is seen with the same chance per frame as in fly_exec (trunks and
  solid things 0.9, foliage 0.6 within 4 m, wires 0.25 within 2.5 m), otherwise the ray passes it;
- what it has seen so far: an 11 x 11 m grid around it, in its own frame, at its flying height;
- its velocity and height above the ground (a rangefinder);
- the map route's next point 5 m ahead and the goal, both from its own position estimate (which drifts:
  camera-based navigation, about 1% of the distance flown).

The task (UnderTask): from the map's open space under the crowns, fly 20-80 m to an alert spot
(a random point in the forest, often in undergrowth the map planner will not enter) and get within
CLOSE m of it for a close look, in a real world (world3d.make_truth) that has what the map lacks:
saplings, dead branches, wires, sheds, fallen trees. Wind gusts push the drone; its position estimate
drifts (camera navigation) or wanders by metres (GPS under the crowns). Training uses the west half of
the site and some real-world draws; testing the east half and other draws.

Baseline (RoutePlanner): the current method in the same world with the same sensing: follow the map
route at 2 m/s, never move towards a seen obstacle, and stop and re-plan around what has been seen
(VoxPlanner with the detections added) when it lies on the route ahead.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage

from . import flight3d as f3
from . import world3d as w3

DT = 0.1
DRONE = "sar"
R_D = f3.DRONES[DRONE]["span"] / 2
H_DRONE = f3.DRONES[DRONE]["height"]
V_MAX, VZ_MAX, YAW_MAX = 3.0, 1.0, math.radians(60)  # command limits (m/s, m/s, rad/s)
A_MAX, TAU = 3.0, 0.25  # the autopilot's acceleration limit and velocity time constant
H_MIN, H_MAX = 1.2, 6.0  # the autopilot holds the height above ground (rangefinder) within these
SHIELD_R = R_D + 1.0  # safety layer: no velocity towards a seen voxel centre closer than this (m)
KEEP_R, KEEP_V = R_D + 0.8, 0.3  # ... and back away at KEEP_V from anything seen closer than KEEP_R
BLIND_V = 0.5  # ... and at most this speed in directions the forward camera does not see
COLLIDE_PEN = 20.0  # per task: UnderTask.collide_pen
GUST_SD = 0.3  # m/s, gusts under the crowns in a 5 m/s wind (fly_exec: 0.06 x wind)
VIO_DRIFT = 0.01  # navigation drift per metre flown
RANGE = 8.0
AZ = np.radians(np.linspace(-45, 45, 11))
EL = np.radians([-25.0, 0.0, 25.0])
STEPS = np.arange(0.25, RANGE + 1e-9, 0.25)
DETECT = {"solid": (8.0, 0.9), "foliage": (4.0, 0.6), "wire": (2.5, 0.25)}  # under the crowns (fly_exec)
SOLID = w3.TRUNK | w3.BLDG | w3.POLE | w3.STRUCT
EGO = 5  # ego grid half-width (m): 11 x 11
MEM = 240  # memory window (m) around the task
WIN = 220  # shaping field window (m) around the spot
MEM_H = 12
CARROT = 5.0
CLOSE = 5.0  # a close look: within this of the spot (the field simulator's under-canopy look)
# open space for the learned controller's guide field and the tight baseline: no map voxel centre within
# this (the drone's radius, half a voxel, and 0.3 m)
LOOSE = R_D + 0.5 + 0.3
N_RAYS = len(AZ) * len(EL) + 1
OBS_BASE = 3 + 3 + 3 + 1 + 4 + N_RAYS + (2 * EGO + 1) ** 2
ACT_DIM = 4
HIST = 0  # earlier commands in the observation (set_hist); 0 is the first controller's observation
OBS_DIM = OBS_BASE


def set_hist(n):
    """Observe the n commands before the last one too (commands still on their way to the autopilot)."""
    global HIST, OBS_DIM
    HIST, OBS_DIM = int(n), OBS_BASE + ACT_DIM * int(n)


# ------------------------------------------------------------------------------------- autopilot model
# ArduPilot's response to velocity and yaw-rate targets in GUIDED mode, fitted to SITL flights of the first
# controller (scripts/real_site/fit_autopilot.py; swarmsearch/autopilot_fit.json): a command takes effect
# `delay` s after it reaches the autopilot; the target velocity moves toward it (time constant tau1, at most
# a_max), the copter's velocity follows the target (tau2); vertical likewise; yaw rate with tau_yaw. `send`
# is the time from the state the controller read to the command reaching the autopilot (sensing, inference,
# the link). None: the first training model (TAU, A_MAX, no delay).
AP_FIT = dict(delay=0.22, tau1=0.011, tau2=0.184, a_max=3.803, tau1_z=0.01, tau2_z=0.203, a_max_z=2.356,
              tau_yaw=0.053, send=0.06)


def sample_autopilot(rng, spread=0.4, send_max=0.1, p_old=0.1):
    """A random autopilot around the fit, for training: each constant times U(1 - spread, 1 + spread),
    send delay U(0, send_max); with probability p_old the first training model."""
    if rng.random() < p_old:
        return None
    ap = {k: v * float(rng.uniform(1 - spread, 1 + spread)) for k, v in AP_FIT.items() if k != "send"}
    ap["send"] = float(rng.uniform(0.0, send_max))
    return ap


def _rays_body():
    d = [(math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)) for e in EL for a in AZ]
    d.append((0.0, 0.0, 1.0))
    return np.array(d)


RAYS = _rays_body()


@dataclass
class Episode:
    start: tuple
    goal: tuple
    route: np.ndarray  # (m, 2) the map planner's route, start to the open space nearest the spot, 2 m apart
    D: np.ndarray  # (WIN, WIN) distance (m) to the spot through the map's loosely open space, 1 m cells
    x0: float  # west edge of D's window
    y0: float  # north edge
    length: float  # route length (m)


@dataclass
class Outcome:
    outcome: str = "timeout"  # reached / collided / aborted / timeout
    hit: str = ""
    time_s: float = 0.0
    path_m: float = 0.0
    min_clear: float = np.inf
    replans: int = 0
    route_m: float = 0.0
    trace: list = field(default_factory=list)


class Worlds:
    """The map, real-world draws and the planner, loaded once (shared by forked workers)."""

    def __init__(self, site="sites/catoctin_west", truth_seeds=(1,), cache_dir=None,
                 fine_from="sites/catoctin/fine1.npz", shift=(2000.0, 0.0)):
        import json
        import os
        from pathlib import Path
        S = Path(site)
        H, B = json.load(open(S / "hazards.json")), json.load(open(S / "buildings.json"))
        pm = S / "world_map.npz"
        if pm.exists():
            self.M = w3.load(pm)
        else:  # build the map from the full-density lidar (scripts/cluster/setup_realism.sh fetches it; not in git)
            fine = Path(fine_from)
            cands = [fine.with_name("fine_points.npz"),
                     Path(os.path.expanduser("~/drone-swarm-search")) / fine.parent / "fine_points.npz"]
            pts = next((c for c in cands if c.exists()), None)
            if pts is None:
                raise FileNotFoundError(f"no {pm} and no lidar points to build it from (looked for {cands}); "
                                        "run scripts/cluster/setup_realism.sh on a login node")
            self.M = w3.build_map(fine, pts, S / "buildings.json", S / "hazards.json", shift=tuple(shift))
            try:
                w3.save(self.M, pm)
            except OSError:
                pass
        self.T = {}
        cache = Path(cache_dir) if cache_dir else S
        for s in truth_seeds:
            p = cache / f"world_truth_{s}.npz"
            if p.exists():
                self.T[s] = w3.load(p)
            else:
                self.T[s] = w3.make_truth(self.M, H, B, seed=s)
                try:
                    w3.save(self.T[s], p)
                except OSError:
                    pass
        self.P = f3.VoxPlanner(self.M, None, drone=DRONE)
        self._forest = np.argwhere(self.M.top() > 10)
        lo = max(0, int(math.floor(f3.LOW_M - H_DRONE / 2 - 0.2)))
        hi = int(math.ceil(f3.LOW_M + H_DRONE / 2 + 0.2))
        self._band = self.M.occ[:, :, lo:hi + 1].any(axis=2)  # map obstacles at flying height

    def sample(self, rng, half: str, tries=300) -> Episode | None:
        """An alert spot in the forest in one half of the site, and a start in the map's open space under
        the crowns 20-80 m from it (along the planner's route)."""
        from skimage.graph import MCP_Geometric
        P, M = self.P, self.M
        for _ in range(tries):
            gx, gy = M.xy(*self._forest[rng.integers(len(self._forest))])
            if (gx < 60) if half == "east" else (gx > -60):
                continue
            if not M.inside(gx, gy, MEM / 2 + 10):
                continue
            D2, _ = P.low_field((gx, gy), max_m=100.0)
            ok = np.argwhere((D2 >= 10) & (D2 <= 80))
            if not len(ok):
                continue
            si, sj = ok[rng.integers(len(ok))]
            path = P._descend_path(D2, (si, sj))
            route = np.array([P._xy2(i, j) for i, j in path])
            sx, sy = P._xy2(si, sj)
            # shaping field for the learned controller: travel distance (1 m cells) to within CLOSE of the spot
            # through cells with no map obstacle within LOOSE at flying height; elsewhere the distance to the
            # nearest such cell, 3 x, plus its value. Only spots that such a path reaches are used.
            gi, gj = M.ij(gx, gy)
            h = WIN // 2
            i0, j0 = gi - h, gj - h
            if i0 < 0 or j0 < 0 or i0 + WIN > M.n or j0 + WIN > M.n:
                continue
            band = self._band[i0:i0 + WIN, j0:j0 + WIN]
            free = ndimage.distance_transform_edt(~band) > LOOSE
            yy, xx = np.mgrid[0:WIN, 0:WIN]
            near = free & (np.hypot(yy - h, xx - h) <= CLOSE - 1.0)
            if not near.any():
                continue
            Dl, _ = MCP_Geometric(np.where(free, 1.0, np.inf)).find_costs(list(zip(*np.nonzero(near))))
            ssi, ssj = int(si * f3.STEP + f3.STEP // 2) - i0, int(sj * f3.STEP + f3.STEP // 2) - j0
            if not (0 <= ssi < WIN and 0 <= ssj < WIN) or not np.isfinite(Dl[ssi, ssj]) or Dl[ssi, ssj] > 120:
                continue
            fin = np.isfinite(Dl)
            dist, (ii, jj) = ndimage.distance_transform_edt(~fin, return_indices=True)
            Dl = np.where(fin, Dl, Dl[ii, jj] + 3.0 * dist)
            x0, y0 = M.xy(i0, j0)
            return Episode((sx, sy), (gx, gy), route, Dl.astype(np.float32), x0 - 0.5, y0 + 0.5,
                           float(D2[si, sj]))
        return None


class UnderTask:
    """One under-canopy flight in a real world; step() takes the normalised command in [-1, 1]^4."""

    def __init__(self, worlds: Worlds, truth_seed: int, ep: Episode, seed: int, gust=GUST_SD, nav="vio",
                 shield=True, autopilot=None):
        self.W, self.T, self.M, self.ep = worlds, worlds.T[truth_seed], worlds.M, ep
        self.rng = np.random.default_rng(seed)
        self.gust_sd = gust
        self.nav_mode = nav
        self.shield = shield
        self.n_shield = 0
        self.p = np.array([ep.start[0], ep.start[1], f3.LOW_M])  # true x, y, height above ground
        d0 = ep.route[min(2, len(ep.route) - 1)] - ep.route[0]
        self.yaw = math.atan2(d0[1], d0[0]) if np.hypot(*d0) > 0 else 0.0
        self.v = np.zeros(3)
        self.gust = np.zeros(3)
        self.nav = np.zeros(2)  # position estimate error (camera navigation or GPS): route and goal
        self.odom = np.zeros(2)  # odometry drift (IMU + camera): the frame of the local obstacle memory
        self.t = 0.0
        self.last = np.zeros(ACT_DIM)
        self.past = np.zeros((HIST, ACT_DIM))  # the commands before the last, newest first
        self.ap = autopilot
        self.collide_pen = COLLIDE_PEN
        self.vs = np.zeros(3)  # the autopilot's target velocity
        self.cur = (np.zeros(3), 0.0)  # the command in force at the autopilot
        self.queue = []  # commands on their way: (time they take effect, velocity, yaw rate)
        self.yaw_rate = 0.0
        self.cx, self.cy = ep.start[0] + ep.goal[0], ep.start[1] + ep.goal[1]
        self.cx, self.cy = self.cx / 2, self.cy / 2
        self.mem = np.zeros((MEM, MEM, MEM_H), dtype=bool)  # seen, in the odometry frame (the safety layer)
        self.mem_est = np.zeros((MEM, MEM, MEM_H), dtype=bool)  # seen, where the position estimate put it
        self.t_max = 3.0 * (ep.length + 20.0) / f3.LOW_MPS + 30.0
        self.res = Outcome(route_m=ep.length)
        self.rays = np.full(N_RAYS, RANGE)
        self.d_prev = self._route_dist()
        self._sense()

    # ------------------------------------------------------------- geometry
    def est(self):
        return self.p[:2] + self.nav

    def _route_dist(self):
        e = self.est()
        i = int(np.clip(math.floor(self.ep.y0 - e[1]), 0, WIN - 1))
        j = int(np.clip(math.floor(e[0] - self.ep.x0), 0, WIN - 1))
        return float(self.ep.D[i, j])

    def _mem_idx(self, x, y):
        return (np.floor(self.cy + MEM / 2 - y).astype(int), np.floor(x - (self.cx - MEM / 2)).astype(int))

    def _clearance(self, r=2.0):
        hits = self.T.kinds_near(self.p[0], self.p[1], self.p[2], r)
        if not hits:
            return r, ""
        k, d = min(hits, key=lambda z: z[1])
        k = int(k)
        return float(d) - R_D, w3.KIND_NAMES.get(k & -k, "obstacle")

    # -------------------------------------------------------------- sensing
    def _sense(self):
        """Depth rays in the real world, seen with each kind's chance; detections go into the memory."""
        T = self.T
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        D = RAYS @ R.T  # (n_rays, 3) world directions
        g0 = T.ground(self.p[0], self.p[1])
        z0 = g0 + self.p[2]
        P = self.p[None, None, :2] + STEPS[None, :, None] * D[:, None, :2]  # (n, s, 2)
        Z = z0 + STEPS[None, :] * D[:, None, 2]
        n = T.n
        ii = np.clip(np.floor(T.north0 + n / 2 - P[..., 1]).astype(int), 0, n - 1)
        jj = np.clip(np.floor(P[..., 0] - (T.east0 - n / 2)).astype(int), 0, n - 1)
        hk = Z - T.dtm[ii, jj]
        kk = np.floor(hk).astype(int)
        below = kk < 0
        kind = np.where((kk >= 0) & (kk < w3.NZ), T.occ[ii, jj, np.clip(kk, 0, w3.NZ - 1)], 0)
        p = np.zeros(kind.shape)
        rr = STEPS[None, :]
        for cls, (rng_, pr) in DETECT.items():
            m = (kind & (w3.WIRE if cls == "wire" else SOLID if cls == "solid" else w3.VEG)) > 0
            p = np.where(m & (rr <= rng_), np.maximum(p, pr), p)
        seen = (self.rng.random(kind.shape) < p) | below
        hit = seen.any(1)
        first = np.argmax(seen, 1)
        self.rays = np.where(hit, STEPS[first], RANGE)
        # memory: the local layer relative to the drone (odometry frame, which GPS errors do not move), and
        # where its position estimate puts the points (for re-planning the route; fly_exec does both)
        rows = np.flatnonzero(hit & ~below[np.arange(len(first)), first])
        if len(rows):
            h = hk[rows, first[rows]]
            for M_, off in ((self.mem, self.odom), (self.mem_est, self.nav)):
                q = P[rows, first[rows]] + off
                mi, mj = self._mem_idx(q[:, 0], q[:, 1])
                ok = (mi >= 0) & (mi < MEM) & (mj >= 0) & (mj < MEM) & (h >= 0) & (h < MEM_H)
                M_[mi[ok], mj[ok], np.floor(h[ok]).astype(int)] = True

    def ego(self):
        """What it has seen, 11 x 11 m around it in its own frame, at its height (-1 m to +1.5 m)."""
        u = np.arange(-EGO, EGO + 1, dtype=float)
        fx, fy = np.meshgrid(u, u, indexing="ij")  # forward, left
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        e = self.p[:2] + self.odom
        X = e[0] + c * fx - s * fy
        Y = e[1] + s * fx + c * fy
        mi, mj = self._mem_idx(X, Y)
        ok = (mi >= 0) & (mi < MEM) & (mj >= 0) & (mj < MEM)
        k0 = int(np.clip(math.floor(self.p[2] - 1.0), 0, MEM_H - 1))
        k1 = int(np.clip(math.ceil(self.p[2] + 1.5), 1, MEM_H))
        out = np.zeros(fx.shape)
        out[ok] = self.mem[mi[ok], mj[ok], k0:k1].any(-1)
        return out

    def carrot(self):
        """The map route's point CARROT m ahead of the closest one, from the drone's estimate."""
        r = self.ep.route
        e = self.est()
        k = int(np.argmin(np.hypot(r[:, 0] - e[0], r[:, 1] - e[1])))
        acc, j = 0.0, k
        while j + 1 < len(r) and acc < CARROT:
            acc += float(np.hypot(*(r[j + 1] - r[j])))
            j += 1
        return r[j]

    def obs(self):
        c, s = math.cos(self.yaw), math.sin(self.yaw)

        def body(dx, dy):
            return c * dx + s * dy, -s * dx + c * dy
        e = self.est()
        gx, gy = body(self.ep.goal[0] - e[0], self.ep.goal[1] - e[1])
        dg = math.hypot(gx, gy)
        cx, cy = body(*(self.carrot() - e))
        vx, vy = body(self.v[0], self.v[1])
        o = np.concatenate([
            [gx / max(dg, 1e-6), gy / max(dg, 1e-6), min(dg, 100.0) / 50.0],
            [cx / CARROT, cy / CARROT, (f3.LOW_M - self.p[2]) / 3.0],
            [vx / V_MAX, vy / V_MAX, self.v[2] / VZ_MAX],
            [self.p[2] / 5.0], self.last, self.rays / RANGE, self.ego().ravel(), self.past.ravel()])
        return o.astype(np.float32)

    def _shielded(self, vb):
        """The safety layer (as in fly_exec and the baseline): remove the part of the commanded velocity
        that points at anything seen within SHIELD_R, in the drone's own frame (so navigation errors do
        not move it)."""
        out = vb.copy()
        sp = float(np.hypot(*out))
        if sp > BLIND_V and abs(math.atan2(out[1], out[0])) > AZ.max():  # not where the camera looks
            out *= BLIND_V / sp
        ego = self.ego()
        near = np.argwhere(ego > 0) - EGO
        if not len(near):
            return out
        dd = np.hypot(near[:, 0], near[:, 1])
        close = near[(dd < KEEP_R) & (dd > 0)]
        if len(close):  # back away from what is too close (gusts push the drone around)
            away = -np.mean(close / np.hypot(close[:, 0], close[:, 1])[:, None], axis=0)
            na = float(np.hypot(*away))
            if na > 1e-6:
                out = out + KEEP_V * away / na
        for off, d in zip(near[dd < SHIELD_R], dd[dd < SHIELD_R]):
            if d <= 0:
                continue
            u = off / d
            comp = float(np.dot(out, u))
            if comp > 0:
                out = out - comp * u
                self.n_shield += 1
        return out

    # ----------------------------------------------------------------- step
    def command(self, a):
        """The velocity the autopilot is asked for: a (forward, left, up, turn) in [-1, 1] -> (clipped a,
        world velocity east, north, up after the safety layer and the height band, yaw rate in rad/s)."""
        a = np.clip(np.asarray(a, float), -1, 1)
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        vb = np.array([a[0], a[1]]) * V_MAX
        sp = np.hypot(*vb)
        if sp > V_MAX:
            vb *= V_MAX / sp
        if self.shield:
            vb = self._shielded(vb)
        vz = a[2] * VZ_MAX
        if self.p[2] <= H_MIN:
            vz = max(vz, 0.5 * (H_MIN - self.p[2]) / DT if self.p[2] < H_MIN else 0.0)
        elif self.p[2] >= H_MAX:
            vz = min(vz, 0.0)
        cmd = np.array([c * vb[0] - s * vb[1], s * vb[0] + c * vb[1], vz])
        return a, cmd, float(a[3] * YAW_MAX)

    def step(self, a):
        """a: (forward, left, up, turn) in [-1, 1]. Returns (obs, reward, done). The autopilot is modelled
        here (velocity tracking with TAU and A_MAX, gusts); scripts/real_site/sitl_learned.py flies the
        same commands with ArduPilot instead and calls after_move()."""
        a, cmd, yaw_rate = self.command(a)
        if self.ap is not None:
            return self._step_ap(a, cmd, yaw_rate)
        dv = (cmd - self.v) * min(1.0, DT / TAU)
        n_ = np.linalg.norm(dv)
        if n_ > A_MAX * DT:
            dv *= A_MAX * DT / n_
        self.v = self.v + dv
        self.gust = self.gust * math.exp(-DT / 2.0) + self.rng.normal(0, self.gust_sd * math.sqrt(1 - math.exp(-DT)), 3)
        self.gust[2] *= 0.5
        mv = (self.v + self.gust) * DT
        g_old = self.T.ground(self.p[0], self.p[1])
        self.p = self.p + mv
        self.p[2] += g_old - self.T.ground(self.p[0], self.p[1])  # height is kept above the ground below
        self.yaw = (self.yaw + yaw_rate * DT + math.pi) % (2 * math.pi) - math.pi
        return self.after_move(a, float(np.hypot(mv[0], mv[1])))

    def _step_ap(self, a, cmd, yaw_rate, h=0.01):
        """step() with the fitted autopilot model (self.ap): delayed commands, two time constants."""
        ap = self.ap
        self.queue.append((self.t + ap["send"] + ap["delay"], cmd, yaw_rate))
        t1, t1z = max(ap["tau1"], h), max(ap["tau1_z"], h)
        vs, v = self.vs, self.v.copy()
        r, yaw_d = self.yaw_rate, 0.0
        mv = np.zeros(3)
        tt = self.t
        for _ in range(int(round(DT / h))):
            while self.queue and self.queue[0][0] <= tt + 1e-9:
                _, c, cr = self.queue.pop(0)
                self.cur = (c, cr)
            c, cr = self.cur
            acc = np.array([(c[0] - vs[0]) / t1, (c[1] - vs[1]) / t1, (c[2] - vs[2]) / t1z])
            nh = math.hypot(acc[0], acc[1])
            if nh > ap["a_max"]:
                acc[:2] *= ap["a_max"] / nh
            acc[2] = float(np.clip(acc[2], -ap["a_max_z"], ap["a_max_z"]))
            vs = vs + acc * h
            v[:2] += (vs[:2] - v[:2]) * min(1.0, h / max(ap["tau2"], 1e-6))
            v[2] += (vs[2] - v[2]) * min(1.0, h / max(ap["tau2_z"], 1e-6))
            r += (cr - r) * min(1.0, h / max(ap["tau_yaw"], 1e-6))
            mv += v * h
            yaw_d += r * h
            tt += h
        self.vs, self.v, self.yaw_rate = vs, v, r
        self.gust = self.gust * math.exp(-DT / 2.0) + self.rng.normal(0, self.gust_sd * math.sqrt(1 - math.exp(-DT)), 3)
        self.gust[2] *= 0.5
        mv = mv + self.gust * DT
        g_old = self.T.ground(self.p[0], self.p[1])
        self.p = self.p + mv
        self.p[2] += g_old - self.T.ground(self.p[0], self.p[1])
        self.yaw = (self.yaw + yaw_d + math.pi) % (2 * math.pi) - math.pi
        return self.after_move(a, float(np.hypot(mv[0], mv[1])))

    def after_move(self, a, step, dt=DT):
        """After the drone has moved (self.p, self.v, self.yaw set) by `step` metres over the ground in dt:
        navigation drift, outcome, reward and sensing. Returns (obs, reward, done)."""
        self.odom = self.odom + self.rng.normal(0, VIO_DRIFT * step + 0.002, 2)  # about 1% of the distance
        if self.nav_mode == "gps":  # 6 satellites and multipath under the crowns: wanders up to 6 m (fly_exec)
            self.nav = np.clip(self.nav + self.rng.normal(0, 1.0 * math.sqrt(dt / 2.0), 2), -6, 6)
        else:  # camera-based navigation: the estimate is the odometry
            self.nav = self.odom.copy()
        self.t += dt
        self.res.path_m += step
        self.res.time_s = self.t
        # outcome
        clr, kind = self._clearance()
        self.res.min_clear = min(self.res.min_clear, clr)
        rew = 0.0
        done = False
        if clr <= 0 or self.p[2] - H_DRONE / 2 <= 0:
            self.res.outcome, self.res.hit = "collided", (kind if clr <= 0 else "ground")
            rew, done = -self.collide_pen, True
        elif math.hypot(self.p[0] - self.ep.goal[0], self.p[1] - self.ep.goal[1]) <= CLOSE:
            self.res.outcome = "reached"
            rew, done = 3.0, True
        elif self.t >= self.t_max:
            self.res.outcome, done = "timeout", True
        d = self._route_dist()
        rew += 0.1 * float(np.clip(self.d_prev - d, -2.0, 2.0)) - 0.005
        rew -= 0.3 * max(0.0, 1.0 - clr) + 0.01 * float(np.sum((a - self.last) ** 2))
        rew -= 0.02 * max(0.0, self.p[2] - 6.0)  # stay under the crowns, not over them
        self.d_prev = d
        if HIST:
            self.past = np.vstack([self.last[None], self.past[:-1]])
        self.last = a
        if not done:
            self._sense()
        return self.obs(), rew, done


# ------------------------------------------------------------------ baseline: route + stop and re-plan
class RoutePlanner:
    """The current method: follow the map route at LOW_MPS; never move towards a seen obstacle; when
    something seen lies on the route ahead, stop (1 s) and re-plan on the map plus the detections.
    tight=True: the same method with the learned controller's clearances (1 m cells, LOOSE from map
    voxels, routed to within CLOSE of the spot), so that a difference is not just a choice of margins."""

    def __init__(self, task: UnderTask, tight: bool = False):
        self.task = task
        self.tight = tight
        self.replans = 0
        self.blocked_s = 0.0
        self.route = self._tight_route(task.ep.D) if tight else task.ep.route.copy()

    def _tight_route(self, D):
        """Steepest descent on a 1 m field from the drone's estimate (None if it cannot get anywhere)."""
        t = self.task
        e = t.est()
        i = int(np.clip(math.floor(t.ep.y0 - e[1]), 0, WIN - 1))
        j = int(np.clip(math.floor(e[0] - t.ep.x0), 0, WIN - 1))
        pts = [e]
        for _ in range(4 * WIN):
            if D[i, j] <= 0:
                break
            sub = D[max(0, i - 1):i + 2, max(0, j - 1):j + 2]
            a, b = np.unravel_index(int(np.argmin(sub)), sub.shape)
            ni, nj = max(0, i - 1) + a, max(0, j - 1) + b
            if D[ni, nj] >= D[i, j]:
                break
            i, j = ni, nj
            pts.append((t.ep.x0 + j + 0.5, t.ep.y0 - i - 0.5))
        return np.array(pts)

    def _tight_replan(self):
        from skimage.graph import MCP_Geometric
        t, W = self.task, self.task.W
        M = t.M
        i0, j0 = M.ij(t.ep.x0 + 0.5, t.ep.y0 - 0.5)
        band = W._band[i0:i0 + WIN, j0:j0 + WIN].copy()
        k0 = max(0, int(math.floor(f3.LOW_M - H_DRONE / 2 - 0.2)))
        k1 = int(math.ceil(f3.LOW_M + H_DRONE / 2 + 0.2)) + 1
        mi, mj, mk = np.nonzero(t.mem_est[:, :, k0:k1])
        x = t.cx - MEM / 2 + mj + 0.5
        y = t.cy + MEM / 2 - mi - 0.5
        bi = np.floor(t.ep.y0 - y).astype(int)
        bj = np.floor(x - t.ep.x0).astype(int)
        ok = (bi >= 0) & (bi < WIN) & (bj >= 0) & (bj < WIN)
        band[bi[ok], bj[ok]] = True
        free = ndimage.distance_transform_edt(~band) > LOOSE
        h = WIN // 2
        yy, xx = np.mgrid[0:WIN, 0:WIN]
        near = free & (np.hypot(yy - h, xx - h) <= CLOSE - 1.0)
        if not near.any():
            return False
        D, _ = MCP_Geometric(np.where(free, 1.0, np.inf)).find_costs(list(zip(*np.nonzero(near))))
        e = t.est()
        ci = int(np.clip(math.floor(t.ep.y0 - e[1]), 0, WIN - 1))
        cj = int(np.clip(math.floor(e[0] - t.ep.x0), 0, WIN - 1))
        sub = D[max(0, ci - 1):ci + 2, max(0, cj - 1):cj + 2]
        if not np.isfinite(sub).any():
            return False
        self.route = self._tight_route(np.where(np.isfinite(D), D, 1e9))
        return len(self.route) > 1

    def _known_extra(self):
        t, M = self.task, self.task.M
        extra = np.zeros_like(M.occ)
        mi, mj, mk = np.nonzero(t.mem_est)
        x = t.cx - MEM / 2 + mj + 0.5
        y = t.cy + MEM / 2 - mi - 0.5
        n = M.n
        i = np.floor(M.north0 + n / 2 - y).astype(int)
        j = np.floor(x - (M.east0 - n / 2)).astype(int)
        ok = (i >= 0) & (i < n) & (j >= 0) & (j < n) & (mk < w3.NZ)
        extra[i[ok], j[ok], mk[ok]] = w3.VEG
        return extra

    def _blocked_ahead(self):
        t = self.task
        e = t.est()
        r = self.route
        k = int(np.argmin(np.hypot(r[:, 0] - e[0], r[:, 1] - e[1])))
        look = f3.LOW_MPS ** 2 / (2 * 4.0) + f3.LOW_MPS * 0.3 + 3.0
        pts, acc = [e], 0.0
        for q in r[k + 1:]:
            acc += float(np.hypot(*(q - pts[-1])))
            pts.append(q)
            if acc > look:
                break
        pts = np.array(pts)
        if len(pts) > 1:  # densify to 0.5 m
            seg = [pts[0]]
            for a_, b_ in zip(pts[:-1], pts[1:]):
                m = max(1, int(np.hypot(*(b_ - a_)) / 0.5))
                seg += [a_ + (b_ - a_) * u for u in np.linspace(0, 1, m + 1)[1:]]
            pts = np.array(seg)
        mi, mj = t._mem_idx(pts[:, 0], pts[:, 1])
        k0 = int(np.clip(math.floor(t.p[2] - 1.0), 0, MEM_H - 1))
        k1 = int(np.clip(math.ceil(t.p[2] + 1.5), 1, MEM_H))
        if self.tight:  # a seen voxel centre closer than LOOSE to the route ahead
            for (px, py), a_, b_ in zip(pts, mi, mj):
                blk = t.mem_est[max(0, a_ - 2):a_ + 3, max(0, b_ - 2):b_ + 3, k0:k1].any(-1)
                for u, v in np.argwhere(blk):
                    cx_ = t.cx - MEM / 2 + max(0, b_ - 2) + v + 0.5
                    cy_ = t.cy + MEM / 2 - (max(0, a_ - 2) + u) - 0.5
                    if math.hypot(cx_ - px, cy_ - py) < LOOSE:
                        return True
            return False
        rr = int(math.ceil(R_D + 0.3))
        for a_, b_ in zip(mi, mj):
            if t.mem_est[max(0, a_ - rr):a_ + rr + 1, max(0, b_ - rr):b_ + rr + 1, k0:k1].any():
                return True
        return False

    def _replan(self):
        t = self.task
        P = f3.VoxPlanner(t.M, None, drone=DRONE, known_extra=self._known_extra())
        D, _ = P.low_field(t.ep.goal, max_m=150.0)
        ci, cj = P._c2(*t.est())
        if not np.isfinite(D[ci, cj]):
            fi = np.argwhere(np.isfinite(D))
            if not len(fi):
                return False
            k = int(np.argmin((fi[:, 0] - ci) ** 2 + (fi[:, 1] - cj) ** 2))
            if (fi[k, 0] - ci) ** 2 + (fi[k, 1] - cj) ** 2 > 2:
                return False
            ci, cj = fi[k]
        path = P._descend_path(D, (ci, cj))
        self.route = np.array([t.est()] + [P._xy2(i, j) for i, j in path])
        return True

    def act(self):
        t = self.task
        if self.blocked_s > 0:
            self.blocked_s -= DT
            return np.array([0.0, 0.0, 0.0, 0.0])
        if int(round(t.t / DT)) % 5 == 0 and self._blocked_ahead():
            self.replans += 1
            t.t += 1.0  # stopping and re-planning
            if not (self._tight_replan() if self.tight else self._replan()):
                return None  # gave up
        e = t.est()
        r = self.route
        k = int(np.argmin(np.hypot(r[:, 0] - e[0], r[:, 1] - e[1])))
        j, acc = k, 0.0
        while j + 1 < len(r) and acc < 2.0:
            acc += float(np.hypot(*(r[j + 1] - r[j])))
            j += 1
        d = r[j] - e
        if j == len(r) - 1 and float(np.hypot(*d)) < 0.5:
            self.done_s = getattr(self, "done_s", 0.0) + DT
            if self.done_s > 8.0:  # at the end of its route, looked for 8 s: as close as it can get
                return None
        dist = float(np.hypot(*d))
        sp = min(f3.LOW_MPS, 1.0 * dist)
        vw = d / max(dist, 1e-6) * sp
        # local safety: do not move towards a seen obstacle closer than R_D + 0.3 m
        ego = t.ego()
        c, s = math.cos(t.yaw), math.sin(t.yaw)
        vb = np.array([c * vw[0] + s * vw[1], -s * vw[0] + c * vw[1]])
        near = np.argwhere(ego > 0)
        for fi, li in near:
            off = np.array([fi - EGO, li - EGO], float)
            dd = float(np.hypot(*off))
            if 0 < dd < (1.05 if self.tight else R_D + 1.3) and np.dot(off, vb) > 0:
                vb = vb - off / dd * np.dot(off / dd, vb)  # remove the component towards it
        want_yaw = math.atan2(vw[1], vw[0]) if sp > 0.2 else t.yaw
        dyaw = (want_yaw - t.yaw + math.pi) % (2 * math.pi) - math.pi
        return np.array([vb[0] / V_MAX, vb[1] / V_MAX, (f3.LOW_M - t.p[2]) / VZ_MAX,
                         np.clip(dyaw / (YAW_MAX * 0.5), -1, 1)])


def fly(task: UnderTask, policy=None, max_steps=100000) -> Outcome:
    """Fly a task with a policy (obs -> action), or with the route planner when policy is None or
    "tight" (the planner with the learned controller's clearances)."""
    planner = RoutePlanner(task, tight=policy == "tight") if policy is None or policy == "tight" else None
    o = task.obs()
    for _ in range(max_steps):
        if planner is not None:
            a = planner.act()
            if a is None:
                task.res.outcome = "aborted"
                break
        else:
            a = policy(o)
        o, _, done = task.step(a)
        if done:
            break
    if planner is not None:
        task.res.replans = planner.replans
    return task.res
