"""Train the learned under-canopy flight controller (swarmsearch/learned_flight.py) with PPO, and compare it
with the current method (map route + stop and re-plan) on held-out flights.

    python scripts/train_flight.py --iters 50 --workers 4 --steps 1024 --out runs/flight        # local check
    python scripts/train_flight.py --iters 600 --workers 120 --steps 2048 --out runs/flight     # cluster
    python scripts/train_flight.py --eval-only --out runs/flight --val-flights 200               # compare

Training flights: west half of the site, real-world draws --train-truths; camera navigation and GPS
(--gps-share). Validation: the same --val-flights every time, east half, real-world draws --val-truths,
half with camera navigation and half with GPS, the policy acting on its mean. The route planner is flown
on the same flights once (cached). best.pt: the best validation score (share close to the spot minus
3 x the share that collide). Resumable (--resume).
"""

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from swarmsearch import learned_flight as lf  # noqa: E402

_W = None  # worlds, loaded before the workers fork
# the autopilot the flights use (set in main before the workers fork): "old" (the first training model) or
# "fit" (fitted to ArduPilot SITL; random around the fit in training, the fit itself in validation)
_CFG = dict(autopilot="old", spread=0.4, send_max=0.1, p_old=0.1, collide_pen=lf.COLLIDE_PEN)


def load_policy(path):
    """The trained controller in a checkpoint, with the observation it was trained on (lf.set_hist)."""
    import torch
    d = torch.load(path, weights_only=False, map_location="cpu")
    lf.set_hist(d.get("hist", 0))
    net = make_net()
    net.load_state_dict(d["net"])
    net.eval()
    return net


def make_net(hidden=256):
    import torch
    import torch.nn as nn

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.pi = nn.Sequential(nn.Linear(lf.OBS_DIM, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(),
                                    nn.Linear(hidden, lf.ACT_DIM))
            self.v = nn.Sequential(nn.Linear(lf.OBS_DIM, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(),
                                   nn.Linear(hidden, 1))
            self.log_std = nn.Parameter(torch.full((lf.ACT_DIM,), -0.5))
            nn.init.orthogonal_(self.pi[-1].weight, 0.01)
            nn.init.zeros_(self.pi[-1].bias)

        def dist(self, x):
            return torch.distributions.Normal(self.pi(x), self.log_std.exp())

        def value(self, x):
            return self.v(x).squeeze(-1)
    return Net()


def _episode(rng, half, truths, gps_share, seed):
    ep = None
    while ep is None:
        ep = _W.sample(rng, half)
    nav = "gps" if rng.random() < gps_share else "vio"
    ap = None
    if _CFG["autopilot"] == "fit":
        ap = lf.sample_autopilot(rng, _CFG["spread"], _CFG["send_max"], _CFG["p_old"])
    task = lf.UnderTask(_W, int(rng.choice(truths)), ep, seed=seed, nav=nav, autopilot=ap)
    task.collide_pen = _CFG["collide_pen"]
    return task


def val_autopilot():
    return dict(lf.AP_FIT) if _CFG["autopilot"] == "fit" else None


def rollout(args):
    """n_steps of experience with the given weights (episodes continue across calls by seed)."""
    import torch
    torch.set_num_threads(1)
    state, seed, n_steps, truths, gps_share = args
    net = make_net()
    net.load_state_dict(state)
    rng = np.random.default_rng(seed)
    task = _episode(rng, "west", truths, gps_share, seed)
    o = task.obs()
    O, A, LP, V, R, Dn = [], [], [], [], [], []
    eps = []
    with torch.no_grad():
        for _ in range(n_steps):
            x = torch.as_tensor(o)[None]
            d = net.dist(x)
            a = d.sample()[0]
            O.append(o)
            A.append(a.numpy())
            LP.append(float(d.log_prob(a[None]).sum()))
            V.append(float(net.value(x)))
            o, r, done = task.step(a.numpy())
            R.append(r)
            Dn.append(done)
            if done:
                eps.append(dict(outcome=task.res.outcome, nav=task.nav_mode, t=task.res.time_s))
                task = _episode(rng, "west", truths, gps_share, int(rng.integers(1 << 30)))
                o = task.obs()
        last_v = float(net.value(torch.as_tensor(o)[None]))
    return dict(obs=np.array(O, np.float32), act=np.array(A, np.float32), logp=np.array(LP, np.float32),
                val=np.array(V, np.float32), rew=np.array(R, np.float32), done=np.array(Dn, bool), last_v=last_v,
                eps=eps)


def val_flights(n, truths, seed=12345):
    """The fixed validation flights: (episode, truth, nav, seed)."""
    rng = np.random.default_rng(seed)
    out = []
    while len(out) < n:
        ep = _W.sample(rng, "east")
        if ep is None:
            continue
        k = len(out)
        out.append((ep, int(truths[k % len(truths)]), "gps" if k % 2 else "vio", 1000 + k))
    return out


def fly_one(args):
    import torch
    torch.set_num_threads(1)
    state, (ep, truth, nav, seed) = args
    task = lf.UnderTask(_W, truth, ep, seed=seed, nav=nav, autopilot=val_autopilot())
    if state is None or state == "tight":
        r = lf.fly(task, state)
    else:
        net = make_net()
        net.load_state_dict(state)
        with torch.no_grad():
            r = lf.fly(task, lambda o: net.pi(torch.as_tensor(o)[None])[0].numpy())
    d = float(np.hypot(*(task.p[:2] - np.array(ep.goal))))
    return dict(outcome=r.outcome, hit=r.hit, nav=nav, time_s=r.time_s, path_m=r.path_m, replans=r.replans,
                final_d=d, min_clear=float(r.min_clear), within15=bool(d <= 15.0 and r.outcome != "collided"))


def summarise(rows):
    out = {}
    for nav in ("vio", "gps", "all"):
        R = [r for r in rows if nav == "all" or r["nav"] == nav]
        if not R:
            continue
        n = len(R)
        close = np.mean([r["outcome"] == "reached" for r in R])
        col = np.mean([r["outcome"] == "collided" for r in R])
        t = [r["time_s"] for r in R if r["outcome"] == "reached"]
        out[nav] = dict(n=n, close=float(close), collided=float(col),
                        aborted=float(np.mean([r["outcome"] == "aborted" for r in R])),
                        timeout=float(np.mean([r["outcome"] == "timeout" for r in R])),
                        time_close=float(np.mean(t)) if t else float("nan"),
                        final_d=float(np.median([r["final_d"] for r in R])),
                        within15=float(np.mean([r.get("within15", False) for r in R])),
                        score=float(close - _CFG.get("col_weight", 3.0) * col))
    return out


def show(name, s):
    for nav, v in s.items():
        print(f"  {name:8s} {nav:4s}: within 5 m {100*v['close']:5.1f}%  within 15 m {100*v['within15']:5.1f}%  collided {100*v['collided']:4.1f}%  "
              f"gave up {100*v['aborted']:4.1f}%  timeout {100*v['timeout']:4.1f}%  "
              f"time to close look {v['time_close']:5.1f} s  median final distance {v['final_d']:4.1f} m", flush=True)


def main():
    global _W
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--steps", type=int, default=1024, help="steps per worker per iteration")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--minibatch", type=int, default=2048)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--ent", type=float, default=0.0)
    ap.add_argument("--gps-share", type=float, default=0.5)
    ap.add_argument("--train-truths", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--val-truths", type=int, nargs="+", default=[11, 12])
    ap.add_argument("--val-every", type=int, default=10)
    ap.add_argument("--val-flights", type=int, default=60)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--autopilot", default="old", choices=["old", "fit"],
                    help="fit: train against ArduPilot's fitted response, randomised; validate on the fit")
    ap.add_argument("--ap-spread", type=float, default=0.4, help="each autopilot constant times U(1-s, 1+s)")
    ap.add_argument("--send-max", type=float, default=0.1, help="send delay U(0, this) s in training")
    ap.add_argument("--p-old", type=float, default=0.1, help="share of training flights with the old model")
    ap.add_argument("--hist", type=int, default=0, help="earlier commands in the observation")
    ap.add_argument("--collide-pen", type=float, default=lf.COLLIDE_PEN)
    ap.add_argument("--col-weight", type=float, default=3.0, help="validation score: close - w * collided")
    ap.add_argument("--init-std", type=float, default=0.25, help="with --init: at least this action spread")
    ap.add_argument("--init", default="", help="start from this checkpoint (new inputs start at zero weight)")
    ap.add_argument("--eval-only", action="store_true", help="compare best.pt with the route planner")
    ap.add_argument("--out", default="runs/flight")
    a = ap.parse_args()
    import multiprocessing as mp

    import torch
    torch.set_num_threads(a.threads)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    _CFG.update(autopilot=a.autopilot, spread=a.ap_spread, send_max=a.send_max, p_old=a.p_old,
                collide_pen=a.collide_pen, col_weight=a.col_weight)
    lf.set_hist(a.hist)
    t0 = time.time()
    _W = lf.Worlds(truth_seeds=tuple(a.train_truths) + tuple(a.val_truths))
    print(f"worlds loaded ({time.time() - t0:.0f} s)", flush=True)
    ctx = mp.get_context("fork")
    pool = ctx.Pool(a.workers)
    vf = val_flights(a.val_flights, a.val_truths)

    base_path = out / f"planner_val_{a.val_flights}.json"
    if base_path.exists():
        base = json.load(open(base_path))
    else:
        base = dict(planner=pool.map(fly_one, [(None, f) for f in vf]),
                    tight=pool.map(fly_one, [("tight", f) for f in vf]))
        json.dump(base, open(base_path, "w"))
    print("route planner (current method), and with the learned controller's clearances (tight), "
          "on the validation flights:")
    show("planner", summarise(base["planner"]))
    show("tight", summarise(base["tight"]))

    def validate(net):
        st = {k: v.detach().clone() for k, v in net.state_dict().items()}
        return pool.map(fly_one, [(st, f) for f in vf])

    net = make_net()
    if a.eval_only:
        net = load_policy(out / "best.pt")
        rows = validate(net)
        json.dump(dict(**base, learned=rows), open(out / "compare.json", "w"))
        show("learned", summarise(rows))
        return

    if a.init and not (a.resume and (out / "ckpt.pt").exists()):
        src = torch.load(a.init, weights_only=False, map_location="cpu")["net"]
        dst = net.state_dict()
        for k, v in src.items():
            if dst[k].shape == v.shape:
                dst[k] = v
            else:  # the first layers take the new inputs (earlier commands) at the end, at zero weight
                w = torch.zeros_like(dst[k])
                w[:, :v.shape[1]] = v
                dst[k] = w
        net.load_state_dict(dst)
        with torch.no_grad():  # explore again: the trained controller's spread has shrunk
            net.log_std.clamp_(min=float(np.log(a.init_std)))
        print(f"started from {a.init}", flush=True)
    opt = torch.optim.Adam(net.parameters(), lr=a.lr)
    it0, best, secs0 = 0, -1e9, 0.0
    ck = out / "ckpt.pt"
    if a.resume and ck.exists():
        d = torch.load(ck, weights_only=False)
        net.load_state_dict(d["net"])
        opt.load_state_dict(d["opt"])
        it0, best, secs0 = d["iter"], d["best"], d["secs"]
        print(f"resumed at iteration {it0}", flush=True)
    log_path = out / "train_log.csv"
    new_log = not (a.resume and log_path.exists())
    logf = open(log_path, "w" if new_log else "a", newline="")
    lw = csv.writer(logf)
    if new_log:
        lw.writerow(["iter", "steps", "episodes", "close", "collided", "timeout", "aborted", "ret", "pl", "vl", "std",
                     "secs"])
    vlog_path = out / "val_log.csv"
    if new_log or not vlog_path.exists():
        with open(vlog_path, "w", newline="") as f:
            csv.writer(f).writerow(["iter", "close", "collided", "close_vio", "collided_vio", "close_gps",
                                    "collided_gps", "score"])
    tstart = time.time() - secs0
    for it in range(it0 + 1, a.iters + 1):
        st = {k: v.detach().clone() for k, v in net.state_dict().items()}
        res = pool.map(rollout, [(st, it * 1000 + w, a.steps, a.train_truths, a.gps_share) for w in range(a.workers)])
        # GAE per worker
        obs, act, logp, adv, ret = [], [], [], [], []
        eps = []
        for r in res:
            n = len(r["rew"])
            A_ = np.zeros(n, np.float32)
            g = 0.0
            for k in range(n - 1, -1, -1):
                nv = r["last_v"] if k == n - 1 else r["val"][k + 1]
                nd = 0.0 if r["done"][k] else 1.0
                delta = r["rew"][k] + a.gamma * nv * nd - r["val"][k]
                g = delta + a.gamma * a.lam * nd * g
                A_[k] = g
            obs.append(r["obs"]); act.append(r["act"]); logp.append(r["logp"])
            adv.append(A_); ret.append(A_ + r["val"])
            eps += r["eps"]
        O = torch.as_tensor(np.concatenate(obs)); Ac = torch.as_tensor(np.concatenate(act))
        LP0 = torch.as_tensor(np.concatenate(logp)); AD = np.concatenate(adv)
        AD = torch.as_tensor((AD - AD.mean()) / (AD.std() + 1e-8)); RT = torch.as_tensor(np.concatenate(ret))
        N = len(O)
        pls, vls = [], []
        for _ in range(a.epochs):
            perm = torch.randperm(N)
            for s0 in range(0, N, a.minibatch):
                idx = perm[s0:s0 + a.minibatch]
                d = net.dist(O[idx])
                lp = d.log_prob(Ac[idx]).sum(-1)
                ratio = (lp - LP0[idx]).exp()
                pl = -torch.min(ratio * AD[idx], ratio.clamp(1 - a.clip, 1 + a.clip) * AD[idx]).mean()
                vl = ((net.value(O[idx]) - RT[idx]) ** 2).mean()
                loss = pl + 0.5 * vl - a.ent * d.entropy().sum(-1).mean()
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 0.5)
                opt.step()
                pls.append(float(pl)); vls.append(float(vl))
        n_ep = max(1, len(eps))
        frac = lambda o: sum(e["outcome"] == o for e in eps) / n_ep  # noqa: E731
        secs = time.time() - tstart
        lw.writerow([it, N, len(eps), round(frac("reached"), 4), round(frac("collided"), 4), round(frac("timeout"), 4),
                     round(frac("aborted"), 4), round(float(np.concatenate([r["rew"] for r in res]).sum() / n_ep), 3),
                     round(float(np.mean(pls)), 5), round(float(np.mean(vls)), 5),
                     round(float(net.log_std.exp().mean()), 4), int(secs)])
        logf.flush()
        print(f"[flight] iter {it}: {len(eps)} flights, close {100*frac('reached'):.0f}%, collided "
              f"{100*frac('collided'):.0f}%, timeout {100*frac('timeout'):.0f}%, std "
              f"{float(net.log_std.exp().mean()):.2f} ({secs:.0f} s)", flush=True)
        if it % a.val_every == 0 or it == a.iters:
            s = summarise(validate(net))
            show(f"it {it}", s)
            with open(vlog_path, "a", newline="") as f:
                csv.writer(f).writerow([it, s["all"]["close"], s["all"]["collided"], s["vio"]["close"],
                                        s["vio"]["collided"], s["gps"]["close"], s["gps"]["collided"],
                                        s["all"]["score"]])
            if s["all"]["score"] > best:
                best = s["all"]["score"]
                torch.save(dict(net=net.state_dict(), iter=it, val=s, hist=lf.HIST, cfg=dict(_CFG)), out / "best.pt")
        torch.save(dict(net=net.state_dict(), opt=opt.state_dict(), iter=it, best=best, secs=time.time() - tstart),
                   str(ck) + ".tmp")
        os.replace(str(ck) + ".tmp", ck)
        torch.save(dict(net=net.state_dict(), iter=it, hist=lf.HIST, cfg=dict(_CFG)), out / "model.pt")
    pool.close()


if __name__ == "__main__":
    main()
