"""Video of a drone team searching for a missing person in the detailed 3D forest, one view per drone.

    python scripts/real_site/record_learned.py --flight 2 --method learned --out /tmp/learned_2.pkl
    ~/venv3d/bin/python scripts/real_site/render_team3d.py --rec /tmp/learned_2.pkl --out /tmp/team_search.mp4

The world is the one render_avoid.py draws (lidar trees, trunks, buildings and wires of the hamlet site, and
the objects the drones' map lacks in real world 11): in full detail round the close look, and coarser (2 m)
over the rest of the search area.

The search: three drones take off from a clearing and share one probability map of where the person is
(a prior round the last-seen point, on 40 m cells). Each picks the cell the rule picks (the highest chance of
the person per metre flown, among cells no teammate is heading for), flies there 45 m above the ground and
looks; an empty look lowers that cell's chance by the chance a look there would have seen the person (lower
under thick canopy). A look at the person's cell sees them with that same chance (seeded draw). When a camera
flags the person, that drone flies to the gap in the canopy nearest the spot and descends; the close look
itself is the learned flight controller's recorded flight (render_avoid.py --rec ... --person X Y).

This search is simulated for the video, with the same rule and detection model as the field simulator, but
on a small area; it is not one of the evaluated missions. The person is drawn where they are; the drones do
not know it.
"""

import argparse
import math
import multiprocessing
import os
import pickle
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "real_site"))

import render_avoid as ra  # noqa: E402
from swarmsearch import world3d as w3  # noqa: E402

W, H = 1920, 1080
TOP, BOT = 64, 56
PW, PH = 952, (H - TOP - BOT - 8) // 2  # panel size (2 x 2)
FPS = 24
CRUISE = 45.0  # m above the ground
SPEED = 10.0  # m/s
CLIMB = 4.0  # m/s
LOOK_S = 4.0  # hover per look
CELL = 40.0
NCELL = 9
COLS = [(255, 196, 0), (0, 200, 255), (255, 90, 200)]
NAMES = ["D1", "D2", "D3"]


# ------------------------------------------------------------------ the search
def canopy_frac(T, x, y, half):
    i0, j0 = T.ij(x - half, y + half)
    i1, j1 = T.ij(x + half, y - half)
    occ = T.occ[max(0, i0):i1 + 1, max(0, j0):j1 + 1, 4:]
    return float(((occ & w3.VEG) > 0).any(axis=2).mean()) if occ.size else 0.0


def find_pad(T, person, lo=160.0, hi=260.0):
    """A clearing for take-off: no foliage or buildings within 12 m, lo to hi metres from the person."""
    best = None
    for r in np.arange(lo, hi, 10.0):
        for a in np.linspace(0, 2 * np.pi, 72, endpoint=False):
            x, y = person[0] + r * math.cos(a), person[1] + r * math.sin(a)
            i, j = T.ij(x, y)
            if not (40 <= i < T.n - 40 and 40 <= j < T.n - 40):
                continue
            blk = T.occ[i - 12:i + 13, j - 12:j + 13]
            if (blk > 0).any():
                continue
            slope = np.ptp(T.dtm[i - 12:i + 13, j - 12:j + 13])
            if best is None or slope < best[0]:
                best = (slope, (x, y))
    return best[1]


def simulate(T, person, gap, pad, lkp, seed):
    rng = np.random.default_rng(seed)
    c0 = np.array(lkp) - CELL * NCELL / 2 + CELL / 2  # centre of cell (0, 0) (x east, y north)
    cx = c0[0] + CELL * np.arange(NCELL)
    cy = c0[1] + CELL * np.arange(NCELL)
    X, Y = np.meshgrid(cx, cy, indexing="ij")
    prior = np.exp(-((X - lkp[0]) ** 2 + (Y - lkp[1]) ** 2) / (2 * 95.0 ** 2)) + 0.08
    b = prior / prior.sum()
    pod = np.array([[0.85 - 0.55 * canopy_frac(T, x, y, CELL / 2) for y in cy] for x in cx])
    pi = int(np.argmin(np.abs(cx - person[0])))
    pj = int(np.argmin(np.abs(cy - person[1])))
    dt = 0.1
    n = 3
    pos = [np.array([pad[0] + 5.0 * (k - 1), pad[1], T.ground(*pad)]) for k in range(n)]
    st = [dict(mode="takeoff", goal=None, wait=1.5 * k, look=0.0, yaw=0.0) for k in range(n)]
    log = []  # per step: t, positions, yaws, modes, goal cells
    snaps = [(0.0, b.copy(), np.zeros_like(b, int))]
    looks = np.zeros_like(b, int)
    events = []
    t = 0.0
    alert = None
    while t < 900:
        for k in range(n):
            s = st[k]
            p = pos[k]
            g = T.ground(p[0], p[1])
            if s["wait"] > 0:
                s["wait"] -= dt
                continue
            if s["mode"] == "takeoff":
                p[2] = min(p[2] + CLIMB * dt, g + CRUISE)
                if p[2] >= g + CRUISE - 0.05:
                    s["mode"] = "choose"
            if s["mode"] == "choose":
                taken = {tuple(o["goal"]) for o in st if o is not s and o["goal"] is not None}
                best, sc = None, -1
                for i in range(NCELL):
                    for j in range(NCELL):
                        if (i, j) in taken:
                            continue
                        d = math.hypot(cx[i] - p[0], cy[j] - p[1])
                        v = b[i, j] * pod[i, j] / (d + 80.0)
                        if v > sc:
                            best, sc = (i, j), v
                s["goal"] = best
                s["mode"] = "fly"
            if s["mode"] == "fly":
                tgt = np.array([cx[s["goal"][0]], cy[s["goal"][1]]])
                d = tgt - p[:2]
                L = float(np.linalg.norm(d))
                if L > 0.5:
                    s["yaw"] = math.atan2(d[1], d[0])
                    step = min(L, SPEED * dt)
                    p[:2] += d / L * step
                    p[2] += (T.ground(p[0], p[1]) + CRUISE - p[2]) * 0.2
                else:
                    s["mode"], s["look"] = "look", LOOK_S
            elif s["mode"] == "look":
                s["look"] -= dt
                s["yaw"] += 0.35 * dt
                if s["look"] <= 0:
                    i, j = s["goal"]
                    looks[i, j] += 1
                    if (i, j) == (pi, pj) and rng.random() < pod[i, j]:
                        alert = (t, k)
                        events.append((t, k, "alert"))
                        s["mode"] = "to_gap"
                    else:
                        b[i, j] *= 1 - pod[i, j]
                        b /= b.sum()
                        events.append((t, k, "empty"))
                        s["goal"] = None
                        s["mode"] = "choose"
                    snaps.append((t, b.copy(), looks.copy()))
            elif s["mode"] == "to_gap":
                d = np.array(gap[:2]) - p[:2]
                L = float(np.linalg.norm(d))
                if L > 0.3:
                    s["yaw"] = math.atan2(d[1], d[0])
                    p[:2] += d / L * min(L, SPEED * dt)
                    p[2] += (T.ground(p[0], p[1]) + CRUISE - p[2]) * 0.2
                else:
                    s["mode"] = "descend"
            elif s["mode"] == "descend":
                p[2] = max(p[2] - 4.0 * dt, gap[2])
                if p[2] <= gap[2] + 0.01:
                    s["mode"] = "done"
        log.append((t, [q.copy() for q in pos], [s["yaw"] for s in st], [s["mode"] for s in st],
                    [s["goal"] for s in st]))
        t += dt
        if alert is not None and st[alert[1]]["mode"] == "done":
            break
    return dict(log=log, snaps=snaps, events=events, alert=alert, cx=cx, cy=cy, pod=pod, person_cell=(pi, pj),
                prior=prior / prior.sum())


# ------------------------------------------------------------------ scene and frames
_S: dict = {}


def make_drone(p):
    parts = [(p.GEOM_BOX, dict(halfExtents=[0.17, 0.12, 0.07]), [0, 0, 0], [0.22, 0.23, 0.25, 1])]
    for ang in (45, 135, 225, 315):
        c, s_ = math.cos(math.radians(ang)), math.sin(math.radians(ang))
        parts.append((p.GEOM_BOX, dict(halfExtents=[0.2, 0.022, 0.018]), [0.2 * c, 0.2 * s_, 0.02], [0.12, 0.12, 0.13, 1]))
        parts.append((p.GEOM_CYLINDER, dict(radius=0.15, length=0.004), [0.38 * c, 0.38 * s_, 0.085], [0.55, 0.57, 0.6, 1]))
    shapes = [p.createVisualShape(kind, rgbaColor=rgba, visualFramePosition=pos, **kw) for kind, kw, pos, rgba in parts]
    nl = len(shapes) - 1
    return p.createMultiBody(baseMass=0, baseVisualShapeIndex=shapes[0], linkMasses=[0] * nl,
                             linkCollisionShapeIndices=[-1] * nl, linkVisualShapeIndices=shapes[1:],
                             linkPositions=[[0, 0, 0]] * nl, linkOrientations=[[0, 0, 0, 1]] * nl,
                             linkInertialFramePositions=[[0, 0, 0]] * nl,
                             linkInertialFrameOrientations=[[0, 0, 0, 1]] * nl, linkParentIndices=[0] * nl,
                             linkJointTypes=[p.JOINT_FIXED] * nl, linkJointAxis=[[0, 0, 1]] * nl)


def _init(site_dir, job_path):
    import fcntl
    import gc
    J = pickle.load(open(job_path, "rb"))
    # one worker builds its scene at a time: building needs several GB more than rendering
    with open(Path(job_path).with_suffix(".lock"), "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        M = w3.load(Path(site_dir) / "world_map.npz")
        T = w3.load(Path(site_dir) / f"world_truth_{J['world']}.npz")
        ra._W["style"] = "realistic"
        ra._W["rec"] = dict(far=J["far"], local_abs=np.zeros((0, 3)), nlocal=[0], person=J["person_local"])
        p, d0, slabs = ra.build_scene(site_dir, M, T, J["box"], J["z0"], "realistic")
        drones = [d0] + [make_drone(p) for _ in range(2)]
        outer_ring(p, T, J["far"], J["z0"])
        del M, slabs
        gc.collect()
    _S.update(J=J, T=T, p=p, drones=drones)


def outer_ring(p, T, hole, z0, step=8):
    """The rest of the site out to its edge, as coarse ground coloured by the lidar's tree cover (no download)."""
    n = T.n // step
    dem = T.dtm[:n * step, :n * step].reshape(n, step, n, step).mean((1, 3)) - z0 - 0.4
    jj, ii = np.meshgrid(np.arange(n + 1), np.arange(n + 1))
    dp = np.pad(dem, ((0, 1), (0, 1)), mode="edge")
    xw, yn = T.east0 - T.n / 2, T.north0 + T.n / 2
    verts = np.stack([xw + jj * step, yn - ii * step, dp], -1).reshape(-1, 3)
    uv = np.stack([jj / n, 1 - ii / n], -1).reshape(-1, 2)
    ci, cj = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    a0, a1, b0, b1 = hole
    keep = ~((ci * step >= a0 + step) & ((ci + 1) * step <= a1 - step) & (cj * step >= b0 + step)
             & ((cj + 1) * step <= b1 - step))
    W_ = n + 1
    a_ = (ci * W_ + cj)[keep]
    idx = np.stack([a_, a_ + W_, a_ + 1, a_ + 1, a_ + W_, a_ + W_ + 1], 1).ravel().tolist()
    vs = p.createVisualShape(p.GEOM_MESH, vertices=verts.tolist(), indices=idx, uvs=uv.tolist(),
                             normals=[[0, 0, 1]] * len(verts))
    body = p.createMultiBody(baseMass=0, baseVisualShapeIndex=vs)
    veg = ((T.occ[:, :, 4:] & w3.VEG) > 0).any(axis=2)
    rng = np.random.default_rng(1)
    img = np.where(veg[..., None], np.array([52, 84, 40]), np.array([128, 140, 78])).astype(float)
    img += rng.normal(0, 8, img.shape[:2])[..., None]
    from scipy import ndimage
    img = ndimage.uniform_filter(img, size=(3, 3, 1))
    tex = Path("/tmp") / f"team_outer_{os.getpid()}.png"
    Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).resize((1200, 1200)).save(tex)
    p.changeVisualShape(body, -1, textureUniqueId=p.loadTexture(str(tex)), rgbaColor=[1, 1, 1, 1])


def view(k, pos, yaw, mode):
    """Chase camera behind and above drone k, looking ahead and down at the canopy."""
    hd = np.array([math.cos(yaw), math.sin(yaw), 0.0])
    if mode == "descend":
        return pos - 9.0 * hd + np.array([0, 0, 16.0]), pos + np.array([0, 0, -6.0])
    if mode in ("takeoff",) and pos[2] < 20:
        return pos - 16.0 * hd + np.array([0, 0, 9.0]), pos + 4.0 * hd
    return pos - 26.0 * hd + np.array([0, 0, 17.0]), pos + 22.0 * hd + np.array([0, 0, -22.0])


MODE_TXT = {"takeoff": "taking off", "choose": "choosing", "fly": "flying to the next cell", "look": "looking",
            "to_gap": "flying to a gap in the canopy", "descend": "descending through the gap", "done": "under the canopy"}


def frame(job):
    fi, li, cap1, cap2, speed = job
    J, T, p, drones = _S["J"], _S["T"], _S["p"], _S["drones"]
    z0 = J["z0"]
    t, P, Y, modes, goals = J["log"][li]
    Ploc = [np.array([q[0], q[1], q[2] - z0]) for q in P]
    for d, q, yw in zip(drones, Ploc, Y):
        p.resetBasePositionAndOrientation(d, q.tolist(), p.getQuaternionFromEuler([0, 0, yw]))
    canvas = Image.new("RGB", (W, H), (14, 15, 18))
    dc = ImageDraw.Draw(canvas)
    f_b, f_s, f_m = ra.font(26, True), ra.font(18), ra.font(20, True)
    for k in range(3):
        eye, look = view(k, Ploc[k], Y[k], modes[k])
        rgb, depth, Mx = ra.render(p, eye, look, PW, PH, 62)
        img = Image.fromarray(rgb)
        dr = ImageDraw.Draw(img)
        # what this drone is looking at: its cell, outlined at canopy height
        if goals[k] is not None and modes[k] in ("fly", "look"):
            gx, gy = J["cx"][goals[k][0]], J["cy"][goals[k][1]]
            h = T.ground(gx, gy) - z0 + 22.0
            sq = [(gx - 20, gy - 20, h), (gx + 20, gy - 20, h), (gx + 20, gy + 20, h), (gx - 20, gy + 20, h),
                  (gx - 20, gy - 20, h)]
            col = (255, 255, 255) if modes[k] == "look" else (200, 200, 200)
            ra.draw_path(dr, Mx, depth, np.array(sq), PW, PH, col, 3 if modes[k] == "look" else 1,
                         dash=modes[k] != "look", occl=False)
        # every drone: a coloured ring and its name
        for j_, q in enumerate(Ploc):
            sc, ok = ra.project(Mx, [q], PW, PH)
            if ok[0] and -50 < sc[0, 0] < PW + 50 and -50 < sc[0, 1] < PH + 50:
                x_, y_ = sc[0, 0], sc[0, 1]
                r_ = 13 if j_ == k else 8
                dr.ellipse((x_ - r_, y_ - r_, x_ + r_, y_ + r_), outline=COLS[j_], width=3)
                dr.text((x_ + r_ + 4, y_ - 12), NAMES[j_], fill=COLS[j_], font=f_m)
        # head-up line
        agl = P[k][2] - T.ground(P[k][0], P[k][1])
        dr.rectangle((0, 0, PW, 34), fill=(0, 0, 0))
        dr.text((10, 5), f"{NAMES[k]}", fill=COLS[k], font=f_b)
        dr.text((60, 8), f"{agl:4.0f} m up   ·   {MODE_TXT.get(modes[k], modes[k])}", fill=(220, 230, 225), font=f_s)
        if J["alert"] and k == J["alert"][1] and t >= J["alert"][0]:
            dr.rectangle((0, PH - 40, PW, PH), fill=(170, 20, 20))
            dr.text((12, PH - 34), "CAMERA ALERT: possible person under the trees", fill=(255, 255, 255), font=f_m)
        ox, oy = (k % 2) * (PW + 8), TOP + (k // 2) * (PH + 8)
        canvas.paste(img, (ox, oy))
        dc.rectangle((ox, oy, ox + PW - 1, oy + PH - 1), outline=COLS[k], width=3)
    # team map
    mp = team_map(J, T, t, P, li)
    canvas.paste(mp, (PW + 8, TOP + PH + 8))
    # header and footer
    dc.text((16, 10), cap1, fill=(244, 243, 238), font=ra.font(28, True))
    dc.text((16, 40), f"mission time {int(t // 60)}:{int(t % 60):02d}   ·   {speed}", fill=(224, 122, 46), font=ra.font(18, True))
    dc.text((W - 16 - dc.textlength(cap2, font=f_s), 22), cap2, fill=(185, 204, 195), font=f_s)
    dc.text((16, H - 50), "Real: terrain, trees and buildings from USGS 3DEP lidar; aerial photo USDA NAIP (Catoctin, Maryland). "
            "Orange: objects the drones' map lacks.", fill=(150, 170, 160), font=ra.font(16))
    dc.text((16, H - 28), "Simulated: drones, the missing person, detections. The search uses the rule on a shared "
            "probability map; the drones do not see the person marker.", fill=(224, 170, 110), font=ra.font(16))
    return fi, canvas


def team_map(J, T, t, P, li):
    base = _S.get("mapbase")
    if base is None:
        base = Image.open(J["map_png"]).convert("RGB").resize((PH, PH))
        _S["mapbase"] = base
    snap = [s for s in J["snaps"] if s[0] <= t][-1]
    b, looks = snap[1], snap[2]
    im = base.copy()
    ov = Image.new("RGBA", im.size, (0, 0, 0, 0))
    od = ImageDraw.Draw(ov)
    x0, y1, span = J["map_x0"], J["map_y1"], J["map_span"]
    sx = PH / span
    toimg = lambda x, y: ((x - x0) * sx, (y1 - y) * sx)  # noqa: E731
    bm = J["b0max"]
    for i, xc in enumerate(J["cx"]):
        for j, yc in enumerate(J["cy"]):
            a_, b_ = toimg(xc - CELL / 2, yc + CELL / 2)
            c_, d_ = toimg(xc + CELL / 2, yc - CELL / 2)
            od.rectangle((a_, b_, c_, d_), fill=(230, 40, 30, int(min(1.0, b[i, j] / bm) * 175)),
                         outline=(255, 255, 255, 60 if looks[i, j] == 0 else 150))
    im = Image.alpha_composite(im.convert("RGBA"), ov).convert("RGB")
    dr = ImageDraw.Draw(im)
    f = ra.font(16, True)
    lx, ly = toimg(*J["lkp"])
    dr.ellipse((lx - 6, ly - 6, lx + 6, ly + 6), fill=(255, 255, 255))
    dr.text((lx + 9, ly - 9), "last seen", fill=(255, 255, 255), font=f)
    px_, py_ = toimg(*J["person"][:2])
    dr.rectangle((px_ - 5, py_ - 5, px_ + 5, py_ + 5), outline=(255, 70, 60), width=2)
    dr.text((px_ + 8, py_ + 2), "person", fill=(255, 120, 110), font=ra.font(14))
    for k in range(3):
        tr = [toimg(q[k][0], q[k][1]) for _, q, *_ in J["log"][max(0, li - 3000):li + 1:10]]
        if len(tr) > 1:
            dr.line(tr, fill=COLS[k], width=2)
        x_, y_ = toimg(P[k][0], P[k][1])
        dr.ellipse((x_ - 7, y_ - 7, x_ + 7, y_ + 7), fill=COLS[k], outline=(0, 0, 0))
    if J["alert"] and t >= J["alert"][0]:
        ax_, ay_ = toimg(*J["person"][:2])
        dr.ellipse((ax_ - 16, ay_ - 16, ax_ + 16, ay_ + 16), outline=(255, 230, 0), width=3)
    full = Image.new("RGB", (PW, PH), (14, 15, 18))
    full.paste(im, (0, 0))
    d2 = ImageDraw.Draw(full)
    tx = PH + 16
    d2.text((tx, 12), "Shared team map", fill=(244, 243, 238), font=ra.font(22, True))
    lines = ["red = where the person probably is", "fades after each empty look", "",
             "small red square = the person", "(the drones do not know)", "",
             f"looks so far: {int(looks.sum())}", "", "every drone reads and writes", "the same map"]
    for n_, s in enumerate(lines):
        d2.text((tx, 48 + 24 * n_), s, fill=(185, 204, 195), font=ra.font(17))
    return full


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--site", default="sites/catoctin_west")
    ap.add_argument("--rec", required=True, help="the close look, recorded by record_learned.py")
    ap.add_argument("--seed", type=int, default=0, help="detection draws")
    ap.add_argument("--slow-until", type=float, default=25.0, help="mission seconds shown at normal speed first")
    ap.add_argument("--fast", type=float, default=5.0, help="speed-up after that, until the alert")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--frames", type=int, default=0)
    ap.add_argument("--plan-only", action="store_true")
    ap.add_argument("--stills", type=int, nargs="*", default=None, help="render only these frames, as PNGs")
    ap.add_argument("--out", default="results/figures/team_search3d.mp4")
    a = ap.parse_args()
    S = Path(a.site)
    rec = pickle.load(open(a.rec, "rb"))
    M = w3.load(S / "world_map.npz")
    T = w3.load(S / f"world_truth_{rec['world']}.npz")
    tx, ty = rec["target"]
    sx_, sy_ = rec["start"]
    person = (tx, ty, float(T.ground(tx, ty)))
    gap = (sx_, sy_, float(rec["trace"][0][3]))
    lkp = (tx - 95.0, ty + 70.0)
    pad = find_pad(T, person)
    sim = simulate(T, person, gap, pad, lkp, a.seed)
    print(f"pad {np.round(pad, 1)}, alert {sim['alert']}, looks {len(sim['events'])}, "
          f"mission {sim['log'][-1][0]:.0f} s, events {[(round(e[0]), e[1], e[2]) for e in sim['events']]}", flush=True)
    if a.plan_only:
        return
    box = ra.box_of(rec, M, 40.0)
    i0, i1, j0, j1 = box
    allx = [pad[0], lkp[0] - CELL * NCELL / 2, lkp[0] + CELL * NCELL / 2]
    ally = [pad[1], lkp[1] - CELL * NCELL / 2, lkp[1] + CELL * NCELL / 2]
    m = 45.0
    fi0, fj0 = T.ij(min(allx) - m, max(ally) + m)
    fi1, fj1 = T.ij(max(allx) + m, min(ally) - m)
    far = (max(0, fi0), min(T.n, fi1), max(0, fj0), min(T.n, fj1))
    z0 = float(T.dtm[i0:i1, j0:j1].min())
    # the map panel's photo: the search area plus a margin
    span = CELL * NCELL + 140.0
    mx0, my1 = lkp[0] - span / 2, lkp[1] + span / 2
    mi0, mj0 = T.ij(mx0, my1)
    mbox = (mi0, mi0 + int(span), mj0, mj0 + int(span))
    work = Path(a.out).with_suffix(".work")
    work.mkdir(parents=True, exist_ok=True)
    ra.ground_texture(S, M, mbox, np.zeros((int(span), int(span)))).save(work / "map.png")
    # frames: normal speed, then fast until the alert, then normal for the run to the gap and the descent
    ta = sim["alert"][0]
    L = sim["log"]
    tt = np.array([r[0] for r in L])
    jobs, reps = [], []
    t = 0.0
    fin = sim["alert"][1]
    t_end = next((r[0] for r in L if r[3][fin] == "descend" and r[1][fin][2] - T.ground(*r[1][fin][:2]) < 22.0), tt[-1])
    while t <= t_end:
        if t < a.slow_until:
            rate, cap, spd = 1.0, "Release: three drones take off and spread out over the forest", "normal speed"
        elif t < ta - 2.0:
            rate, cap, spd = a.fast, "Searching: each drone takes the cell the rule picks from the shared map", \
                f"▶▶ {a.fast:.0f}× faster"
        else:
            rate, cap, spd = 1.0 if t > ta + 3 else 1.0, \
                f"{NAMES[sim['alert'][1]]}'s camera flags a possible person: it heads for a gap and descends", "normal speed"
        li = int(min(len(L) - 1, np.searchsorted(tt, t)))
        n_rep = 2 if rate > 1.0 else 1  # fast-forward: every other frame, each shown twice
        jobs.append((len(jobs), li, cap, "Close look next: the learned flight controller", spd))
        reps.append(n_rep)
        t += n_rep * rate / FPS
    if a.frames:
        jobs = jobs[: a.frames]
    J = dict(world=rec["world"], far=far, box=box, z0=z0, person=person,
             person_local=(tx, ty, person[2] - z0), log=L, snaps=sim["snaps"], alert=sim["alert"], cx=sim["cx"],
             cy=sim["cy"], lkp=lkp, b0max=float(sim["snaps"][0][1].max()), map_png=str(work / "map.png"), map_x0=mx0, map_y1=my1, map_span=span)
    jp = work / "job.pkl"
    pickle.dump(J, open(jp, "wb"))
    print(f"{len(jobs)} frames to render ({sum(reps[:len(jobs)]) / FPS:.0f} s of video)", flush=True)
    if a.stills is not None:
        _init(str(S), str(jp))
        for n_ in a.stills:
            t1 = time.time()
            frame(jobs[min(n_, len(jobs) - 1)])[1].save(work / f"still_{n_}.png")
            print(f"still {n_}: {time.time() - t1:.1f}s", flush=True)
        return
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                           "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
                           "-preset", "medium", a.out], stdin=subprocess.PIPE)
    t0 = time.time()
    done = {}
    nxt = 0
    with ProcessPoolExecutor(a.workers, mp_context=multiprocessing.get_context("spawn"), initializer=_init,
                             initargs=(str(S), str(jp))) as ex:
        for fi, im in ex.map(frame, jobs, chunksize=4):
            done[fi] = im
            while nxt in done:
                ff.stdin.write(np.asarray(done.pop(nxt)).tobytes() * reps[nxt])
                nxt += 1
                if nxt % 48 == 0:
                    print(f"frame {nxt}/{len(jobs)}  {time.time() - t0:.0f}s", flush=True)
    ff.stdin.close()
    ff.wait()
    print(f"wrote {a.out}: {len(jobs)} frames in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
