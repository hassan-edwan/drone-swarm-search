"""Animated top-down view of held-out flights flown by the learned controller with the training model of
the autopilot and with ArduPilot SITL (scripts/real_site/sitl_learned.py), side by side.

    python scripts/real_site/render_sitl_tracks.py --sitl runs/realism/sitl_flight/flights.jsonl \\
        --policy runs/realism/flight/best.pt --flights 2 5 9 --out results/figures/sitl_learned.mp4

Each panel is one flight: obstacles at flying height (grey: on the drone's map; orange: only in the real
world), the map route (dashed), and the drone's true track with the training model (white) and with
ArduPilot in each wind (colours), all moving on the same clock.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from swarmsearch import learned_flight as lf  # noqa: E402

COLS = {0.5: "#4fc3f7", 2.0: "#ffb74d", 1.0: "#81c784", 0.0: "#ce93d8"}
OUTC = {"reached": "reached the spot", "collided": "COLLIDED", "timeout": "timed out", "aborted": "gave up"}


def band(W, T, x0, x1, y0, y1):
    """Obstacles at flying height (1-4.5 m) in a box: (map, real-only) masks, extent."""
    import math
    M = W.M
    i0, j0 = M.ij(x0, y1)
    i1, j1 = M.ij(x1, y0)
    lo, hi = 1, int(math.ceil(lf.f3.LOW_M + 1.5))
    m = M.occ[i0:i1 + 1, j0:j1 + 1, lo:hi].any(-1)
    t = T.occ[i0:i1 + 1, j0:j1 + 1, lo:hi].any(-1)
    xa, ya = M.xy(i0, j0)
    xb, yb = M.xy(i1, j1)
    return m, t & ~m, (xa - 0.5, xb + 0.5, yb - 0.5, ya + 0.5)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sitl", default="runs/realism/sitl_flight/flights.jsonl")
    ap.add_argument("--policy", default="runs/realism/flight/best.pt")
    ap.add_argument("--flights", type=int, nargs="+", default=[2, 5, 9])
    ap.add_argument("--n-flights", type=int, default=200)
    ap.add_argument("--val-truths", type=int, nargs="+", default=[11, 12])
    ap.add_argument("--speed", type=float, default=1.0, help="video seconds per flight second (inverse)")
    ap.add_argument("--fps", type=int, default=20)
    ap.add_argument("--out", default="results/figures/sitl_learned.mp4")
    a = ap.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import torch
    import train_flight as tf
    from real_site.record_learned import record
    W = lf.Worlds(truth_seeds=tuple(a.val_truths))
    tf._W = W
    vf = tf.val_flights(max(a.n_flights, max(a.flights) + 1), a.val_truths)
    net = tf.make_net()
    net.load_state_dict(torch.load(a.policy, weights_only=False, map_location="cpu")["net"])
    net.eval()

    def policy(o):
        with torch.no_grad():
            return net.pi(torch.as_tensor(o)[None])[0].numpy()
    rows = [json.loads(line) for line in open(a.sitl)]
    rows = [r for r in rows if r.get("method") == "learned" and "track" in r]
    panels = []
    for k in a.flights:
        ep, truth, nav, _ = vf[k]
        rec = record(W, vf[k], "learned", policy)
        tr = [("training model", "white", np.array([(q[0], q[1], q[2]) for q in rec["trace"]]), rec["outcome"])]
        for r in sorted([r for r in rows if r["k"] == k], key=lambda r: r["wind"]):
            P = np.array([(q[0], q[1], q[2]) for q in r["track"]])
            tr.append((f"ArduPilot, wind {r['wind']:g} m/s", COLS.get(r["wind"], "#e57373"), P, r["outcome"]))
        allp = np.vstack([t[2][:, 1:3] for t in tr] + [ep.route, np.array([ep.goal])])
        (x0, y0), (x1, y1) = allp.min(0) - 8, allp.max(0) + 8
        c, h = (np.array([x0, y0]) + np.array([x1, y1])) / 2, max(x1 - x0, y1 - y0) / 2
        x0, x1, y0, y1 = c[0] - h, c[0] + h, c[1] - h, c[1] + h
        m, t, ext = band(W, W.T[truth], x0, x1, y0, y1)
        panels.append(dict(k=k, ep=ep, nav=nav, tracks=tr, m=m, t=t, ext=ext, lim=(x0, x1, y0, y1)))
        print(f"flight {k}: " + "; ".join(f"{n}: {o} at {P[-1, 0]:.1f} s" for n, _, P, o in tr), flush=True)
    t_end = max(P[-1, 0] for p in panels for _, _, P, _ in p["tracks"]) + 1.5
    n = len(panels)
    fig, axs = plt.subplots(1, n, figsize=(6.4 * n, 7.6), dpi=100, facecolor="#111111")
    axs = np.atleast_1d(axs)
    fig.subplots_adjust(left=0.02, right=0.98, top=0.82, bottom=0.12, wspace=0.06)
    fig.text(0.02, 0.95, "Learned flight controller with ArduPilot in the loop", color="white", fontsize=20,
             weight="bold")
    fig.text(0.02, 0.905, "Same held-out flights, same controller: the training model of the autopilot (white) and "
             "ArduPilot SITL, the real copter firmware with simulated physics and wind (colours)",
             color="#cccccc", fontsize=12)
    fig.text(0.02, 0.03, "Grey: obstacles on the drone's map at flying height · orange: only in the real world "
             "(growth, saplings, branches, sheds, wires) · dashed: map route · green ring: within 5 m of the alert spot",
             color="#bbbbbb", fontsize=11)
    arts = []
    for ax, p in zip(axs, panels):
        ax.set_facecolor("#2b2b26")
        img = np.zeros(p["m"].shape + (4,))
        img[p["m"]] = (0.62, 0.62, 0.62, 1)
        img[p["t"]] = (0.95, 0.45, 0.15, 1)
        ax.imshow(img, extent=p["ext"], origin="upper", interpolation="nearest")
        ax.plot(p["ep"].route[:, 0], p["ep"].route[:, 1], "--", color="#90a4ff", lw=1.5)
        g = p["ep"].goal
        ax.add_patch(plt.Circle(g, lf.CLOSE, fill=False, color="#66ff88", lw=2))
        ax.plot(*p["ep"].start, "s", color="white", ms=7)
        ax.set_xlim(p["lim"][:2])
        ax.set_ylim(p["lim"][2:])
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_aspect("equal")
        nav = "camera navigation" if p["nav"] == "vio" else "GPS only"
        ax.set_title(f"Flight {p['k']} · {nav} · route {p['ep'].length:.0f} m", color="white", fontsize=13)
        ax.plot([p["lim"][0] + 3, p["lim"][0] + 13], [p["lim"][2] + 3] * 2, color="white", lw=3)
        ax.text(p["lim"][0] + 8, p["lim"][2] + 4.5, "10 m", color="white", ha="center", fontsize=10)
        lines = []
        for i, (name, col, P, outc) in enumerate(p["tracks"]):
            ln, = ax.plot([], [], color=col, lw=2.2 if i else 2.8, alpha=0.95)
            dot, = ax.plot([], [], "o", color=col, ms=8, mec="black")
            lab = ax.text(0.02, 0.97 - 0.055 * i, "", transform=ax.transAxes, color=col, fontsize=11, va="top",
                          bbox=dict(facecolor="#111111", alpha=0.7, edgecolor="none"))
            lines.append((ln, dot, lab, name, P, outc))
        arts.append(lines)
    clock = fig.text(0.98, 0.95, "", color="white", fontsize=18, ha="right", weight="bold")
    frames = int(t_end * a.fps / a.speed)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.canvas.draw()
    w, h = fig.canvas.get_width_height()
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgba", "-s", f"{w}x{h}",
                           "-r", str(a.fps), "-i", "-", "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2", "-c:v", "libx264",
                           "-pix_fmt", "yuv420p", "-crf", "22", str(out)], stdin=subprocess.PIPE)
    for f in range(frames + a.fps * 2):
        t = min(f * a.speed / a.fps, t_end)
        for lines in arts:
            for ln, dot, lab, name, P, outc in lines:
                kk = int(np.searchsorted(P[:, 0], t, side="right"))
                kk = max(1, kk)
                ln.set_data(P[:kk, 1], P[:kk, 2])
                dot.set_data([P[kk - 1, 1]], [P[kk - 1, 2]])
                done = t >= P[-1, 0]
                lab.set_text(f"{name}: " + (f"{OUTC.get(outc, outc)} in {P[-1, 0]:.1f} s" if done else "flying"))
        clock.set_text(f"t = {t:4.1f} s")
        fig.canvas.draw()
        ff.stdin.write(np.asarray(fig.canvas.buffer_rgba()).tobytes())
    ff.stdin.close()
    ff.wait()
    print(f"wrote {out} ({(frames + 2 * a.fps) / a.fps:.0f} s)")


if __name__ == "__main__":
    main()
