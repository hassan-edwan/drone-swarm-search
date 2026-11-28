"""A realistic-looking scene for render_avoid.py, drawn from the same voxel world the simulator flies in.

Nothing is added or moved: every surface is fitted to the simulator's own 1 m voxels (world3d), only
drawn the way it would look.

- foliage: a smooth surface around the occupied foliage voxels (marching cubes on a lightly smoothed
  occupancy, iso level chosen so a lone voxel still shows and a face stays within ~0.2 m of the voxel
  face), lumpy from a little noise that only pushes the surface inwards; shading baked into each vertex
  from the sun, the open sky above it (darker under the canopy) and how buried it is (ambient occlusion);
- trunks, felled trees: a tapered cylinder along each connected group of trunk voxels (radius from the
  simulator's tree list, kept inside the voxels);
- poles and flagpoles: cylinders on their voxel columns; wires: a smooth curve through each strand of
  wire voxels, drawn as a thin line (see wire_strands / draw_wires);
- buildings and sheds: their voxels, with walls and roofs coloured and shaded;
- ground: the aerial photo, turned into leaf litter where the canopy covers it.

Colours come from small palette textures: a vertex's (u, v) picks its colour, so each mesh is a single
body with smooth per-vertex colour.
"""

from __future__ import annotations

import math
import os
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

SUN = np.array([-0.45, -0.55, 0.70])
SUN = SUN / np.linalg.norm(SUN)
TMP = Path(os.environ.get("TMPDIR", "/tmp"))


# ------------------------------------------------------------------ palettes
def palette(name, dark, light, alt_dark, alt_light, n=64, m=16):
    """u: dark -> light, v: one hue -> another; saved as a PNG texture."""
    u = np.linspace(0, 1, n)[None, :, None] ** 0.9
    v = np.linspace(0, 1, m)[:, None, None]
    lo = np.array(dark, float) * (1 - v) + np.array(alt_dark, float) * v
    hi = np.array(light, float) * (1 - v) + np.array(alt_light, float) * v
    img = lo * (1 - u) + hi * u
    path = TMP / f"pal_{name}_{os.getpid()}.png"
    Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).save(path)
    return path


def _value_noise(shape, scale, seed):
    rng = np.random.default_rng(seed)
    small = rng.random(tuple(max(2, int(math.ceil(s / scale)) + 2) for s in shape))
    z = ndimage.zoom(small, [(s + 2 * scale) / (small.shape[i]) for i, s in enumerate(shape)], order=3)
    sl = tuple(slice(int(scale), int(scale) + s) for s in shape)
    return z[sl][tuple(slice(0, s) for s in shape)]


# ------------------------------------------------------------------ geometry helpers
class Frame:
    """Voxel (i, j, k) -> local world coordinates (x east, y north, z up from z0)."""

    def __init__(self, T, box, z0, step=1):
        i0, i1, j0, j1 = box
        s = step
        g = T.dtm[i0:i1, j0:j1] - z0
        self.g = g[:g.shape[0] // s * s, :g.shape[1] // s * s].reshape(g.shape[0] // s, s, g.shape[1] // s, s).mean((1, 3))
        self.s = s
        self.xw = T.east0 - T.n / 2 + j0
        self.yn = T.north0 + T.n / 2 - i0

    def ground(self, ic, jc):
        """Bilinear ground height at continuous cell-centre coordinates."""
        return ndimage.map_coordinates(self.g, [np.clip(ic, 0, self.g.shape[0] - 1),
                                                np.clip(jc, 0, self.g.shape[1] - 1)], order=1, mode="nearest")

    def world(self, ic, jc, kc):
        s = self.s
        return np.stack([self.xw + (jc + 0.5) * s, self.yn - (ic + 0.5) * s, self.ground(ic, jc) + (kc + 0.5) * s], -1)


def cylinder(p0, p1, r0, r1, sides=10):
    """Vertices, triangles and outward normals of a tapered tube from p0 to p1 (with caps)."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    d = p1 - p0
    L = np.linalg.norm(d)
    if L < 1e-6:
        return None
    d /= L
    a = np.array([0, 0, 1.0]) if abs(d[2]) < 0.9 else np.array([1.0, 0, 0])
    u = np.cross(d, a)
    u /= np.linalg.norm(u)
    w = np.cross(d, u)
    ang = np.linspace(0, 2 * np.pi, sides, endpoint=False)
    ring = np.cos(ang)[:, None] * u + np.sin(ang)[:, None] * w
    V = np.concatenate([p0 + r0 * ring, p1 + r1 * ring, [p0, p1]])
    N = np.concatenate([ring, ring, [-d, d]])
    F = []
    for s in range(sides):
        t = (s + 1) % sides
        F += [[s, t, sides + t], [s, sides + t, sides + s], [2 * sides, t, s], [2 * sides + 1, sides + s, sides + t]]
    return V, np.array(F), N


def shade(V, N, sky, ao=1.0, sun_w=0.62):
    """Brightness 0..1 from the sun, the sky above and occlusion."""
    lam = np.clip(N @ SUN, 0, 1)
    up = 0.5 + 0.5 * N[:, 2]
    return np.clip((sun_w * lam * sky + (1 - sun_w) * up * (0.45 + 0.55 * sky)) * ao, 0, 1)


# ------------------------------------------------------------------ the parts
def foliage(occ_veg, fr: Frame, cut_k=None, seed=0, up=2):
    """Marching-cubes surface of the foliage voxels (those below cut_k only, if given)."""
    from skimage import measure
    o = occ_veg.copy()
    if cut_k is not None:
        o[:, :, int(cut_k):] = False
    if not o.any():
        return None
    big = o.repeat(up, 0).repeat(up, 1).repeat(up, 2).astype(np.float32) if up > 1 else o.astype(np.float32)
    f = ndimage.gaussian_filter(big, 0.42 * up)
    # lumps (only inwards): clumps of leaves at two scales
    f -= 0.12 * _value_noise(f.shape, 1.5 * up, seed) + 0.08 * _value_noise(f.shape, 0.75 * up, seed + 7)
    f = np.pad(f, 1)
    vs, fs, ns, _ = measure.marching_cubes(f, 0.30, allow_degenerate=False)
    vs = (vs - 1 + 0.5) / up - 0.5  # back to voxel-centre coordinates
    V = fr.world(vs[:, 0], vs[:, 1], vs[:, 2])
    # outward normals from the field's gradient (index axes: i south, j east, k up), then to world axes
    gi, gj, gk = np.gradient(f)
    at = (vs + 0.5) * up - 0.5 + 1
    Ni = -np.stack([ndimage.map_coordinates(g_, at.T, order=1, mode="nearest") for g_ in (gi, gj, gk)], -1)
    Ni /= np.linalg.norm(Ni, axis=1, keepdims=True) + 1e-9
    N = np.stack([Ni[:, 1], -Ni[:, 0], Ni[:, 2]], -1)
    # sky: foliage voxels above in the same column (canopy shade), occlusion: local density
    col = np.cumsum(occ_veg[:, :, ::-1], axis=2)[:, :, ::-1]  # voxels at or above k
    ii = np.clip(np.round(vs[:, 0]).astype(int), 0, o.shape[0] - 1)
    jj = np.clip(np.round(vs[:, 1]).astype(int), 0, o.shape[1] - 1)
    kk = np.clip(np.floor(vs[:, 2] + 1).astype(int), 0, o.shape[2] - 1)
    above = col[ii, jj, kk]
    sky = np.exp(-0.22 * fr.s * above)
    dens = ndimage.gaussian_filter(occ_veg.astype(np.float32), 1.6 / fr.s)
    probe = vs + 1.2 * Ni
    ao = 1 - 0.75 * np.clip(ndimage.map_coordinates(dens, probe.T, order=1, mode="constant") * 1.6, 0, 1)
    b = shade(V, N, sky, ao)
    hue = _value_noise(o.shape, 6.0 / fr.s, seed + 1)[ii, jj, np.clip(kk, 0, o.shape[2] - 1)]
    rng = np.random.default_rng(seed + 3)
    b = np.clip(b * (0.85 + 0.3 * rng.random(len(b))), 0, 1)  # leaf-scale flicker of light and shade
    uv = np.stack([0.04 + 0.92 * b, np.clip(0.05 + 0.9 * hue + rng.normal(0, 0.08, len(b)), 0.02, 0.98)], -1)
    return V, fs, uv


def trunks(occ_trunk, trees, fr: Frame):
    """Tapered cylinders along connected groups of trunk voxels."""
    lab, n = ndimage.label(occ_trunk, structure=np.ones((3, 3, 3), bool))
    out = []
    for l_ in range(1, n + 1):
        ii, jj, kk = np.nonzero(lab == l_)
        P = fr.world(ii.astype(float), jj.astype(float), kk.astype(float))
        c = P.mean(0)
        if len(P) < 2:
            d = np.array([0, 0, 1.0])
        else:
            d = np.linalg.svd(P - c, full_matrices=False)[2][0]
        if d[2] < 0:
            d = -d
        t = (P - c) @ d
        vertical = d[2] > 0.92
        if vertical:
            x, y = c[0], c[1]
            gz = float(fr.ground(np.array([ii.mean()]), np.array([jj.mean()]))[0])
            p0, p1 = np.array([x, y, gz - 0.3]), np.array([x, y, P[:, 2].max() + 0.5])
            r = 0.18
            if len(trees):
                dd = np.hypot(trees[:, 0] - (fr.xw + jj.mean() + 0.5), trees[:, 1] - (fr.yn - ii.mean() - 0.5))
                if dd.min() < 3:
                    r = float(np.clip(trees[dd.argmin(), 5], 0.08, 0.45))
            out.append(("trunk", p0, p1, r, r * 0.55))
        else:  # a felled tree: from its foot to its tip
            p0, p1 = c + (t.min() - 0.3) * d, c + (t.max() + 0.3) * d
            if p0[2] > p1[2]:
                p0, p1 = p1, p0
            out.append(("trunk", p0, p1, 0.22, 0.07))
    return out


def poles(occ_pole, fr: Frame, kind="pole"):
    lab, n = ndimage.label(occ_pole.any(axis=2))
    out = []
    for l_ in range(1, n + 1):
        ii, jj = np.nonzero(lab == l_)
        ks = np.nonzero(occ_pole[ii, jj].any(axis=0))[0]
        ic, jc = ii.mean(), jj.mean()
        gz = float(fr.ground(np.array([ic]), np.array([jc]))[0])
        x, y = fr.xw + jc + 0.5, fr.yn - ic - 0.5
        out.append((kind, np.array([x, y, gz - 0.5]), np.array([x, y, gz + ks.max() + 0.9]), 0.14, 0.11))
    return out


def wire_strands(occ_wire, fr: Frame):
    """Each wire as a smooth polyline: strands chained through the voxel centres, heights smoothed."""
    lab, n = ndimage.label(occ_wire, structure=np.ones((3, 3, 3), bool))
    strands = []
    for l_ in range(1, n + 1):
        ii, jj, kk = np.nonzero(lab == l_)
        P = fr.world(ii.astype(float), jj.astype(float), kk.astype(float))
        if len(P) < 3:
            continue
        c = P[:, :2].mean(0)
        d = np.linalg.svd(P[:, :2] - c, full_matrices=False)[2][0]
        t = (P[:, :2] - c) @ d
        left = np.ones(len(P), bool)
        while left.sum() >= 3:
            idx = np.nonzero(left)[0]
            cur = idx[np.argmin(t[idx])]
            chain = [cur]
            left[cur] = False
            while True:
                idx = np.nonzero(left)[0]
                if not len(idx):
                    break
                ahead = idx[(t[idx] > t[cur] - 0.2) & (np.linalg.norm(P[idx] - P[cur], axis=1) < 1.9)]
                if not len(ahead):
                    break
                cost = np.abs(P[ahead, 2] - P[cur, 2]) * 1.5 + np.linalg.norm(P[ahead, :2] - P[cur, :2], axis=1)
                cur = ahead[np.argmin(cost)]
                chain.append(cur)
                left[cur] = False
            if len(chain) >= 3:
                Q = P[chain]
                c2 = Q[:, :2].mean(0)
                d2 = np.linalg.svd(Q[:, :2] - c2, full_matrices=False)[2][0]
                tt = (Q[:, :2] - c2) @ d2
                co = np.polyfit(tt, Q[:, 2], 2 if len(Q) >= 6 else 1)
                ts = np.linspace(tt.min() - 0.5, tt.max() + 0.5, max(8, int(np.ptp(tt) / 1.5)))
                strands.append(np.c_[c2 + ts[:, None] * d2, np.polyval(co, ts)])
    return strands


def box_faces(mask, fr: Frame, colors, sky_col):
    """Exposed voxel faces of a mask, shaded by direction and the sky above (u, v into a palette)."""
    pad = np.pad(mask, 1)
    nb = {"up": pad[1:-1, 1:-1, 2:], "down": pad[1:-1, 1:-1, :-2], "north": pad[:-2, 1:-1, 1:-1],
          "south": pad[2:, 1:-1, 1:-1], "east": pad[1:-1, 2:, 1:-1], "west": pad[1:-1, :-2, 1:-1]}
    normal = {"up": (0, 0, 1), "down": (0, 0, -1), "north": (0, 1, 0), "south": (0, -1, 0), "east": (1, 0, 0),
              "west": (-1, 0, 0)}
    Vs, Fs, UVs = [], [], []
    base = 0
    for d, nbm in nb.items():
        fi, fj, fk = np.nonzero(mask & ~nbm)
        if not len(fi):
            continue
        x, y, z = fr.xw + fj, fr.yn - fi, fr.g[fi, fj] + fk
        q = {"up": [(x, y, z + 1), (x + 1, y, z + 1), (x + 1, y - 1, z + 1), (x, y - 1, z + 1)],
             "down": [(x, y, z), (x, y - 1, z), (x + 1, y - 1, z), (x + 1, y, z)],
             "north": [(x, y, z), (x + 1, y, z), (x + 1, y, z + 1), (x, y, z + 1)],
             "south": [(x, y - 1, z), (x, y - 1, z + 1), (x + 1, y - 1, z + 1), (x + 1, y - 1, z)],
             "east": [(x + 1, y, z), (x + 1, y - 1, z), (x + 1, y - 1, z + 1), (x + 1, y, z + 1)],
             "west": [(x, y, z), (x, y, z + 1), (x, y - 1, z + 1), (x, y - 1, z)]}[d]
        V = np.stack([np.stack([a, b, c], -1).astype(float) for a, b, c in q], 1).reshape(-1, 3)
        nrm = np.broadcast_to(np.array(normal[d], float), (len(V), 3))
        b = shade(V, nrm, np.repeat(sky_col[fi, fj], 4), sun_w=0.55)
        v = np.full(len(V), colors["up"] if d == "up" else colors["side"])
        Vs.append(V)
        UVs.append(np.stack([0.04 + 0.92 * b, v], -1))
        m = len(fi)
        b4 = base + np.arange(m)[:, None] * 4
        Fs.append(np.concatenate([b4 + [0, 1, 2], b4 + [0, 2, 3]], 1).reshape(-1, 3))
        base += 4 * m
    if not Vs:
        return None
    return np.concatenate(Vs), np.concatenate(Fs), np.concatenate(UVs)


def tube_mesh(parts, fr_sky, pal_v):
    """All cylinders of one material in one mesh, shaded."""
    Vs, Fs, UVs = [], [], []
    base = 0
    for kind, p0, p1, r0, r1 in parts:
        c = cylinder(p0, p1, r0, r1)
        if c is None:
            continue
        V, F, N = c
        b = shade(V, N, np.full(len(V), fr_sky(p0)), sun_w=0.5)
        Vs.append(V)
        Fs.append(F + base)
        UVs.append(np.stack([0.04 + 0.92 * b, np.full(len(V), pal_v)], -1))
        base += len(V)
    if not Vs:
        return None
    return np.concatenate(Vs), np.concatenate(Fs), np.concatenate(UVs)


# ------------------------------------------------------------------ pybullet
def push_textured(p, V, F, uv, tex_id, chunk=150000):
    """One or more bodies for a textured mesh (both sides drawn)."""
    F = np.asarray(F).reshape(-1, 3)
    F = np.concatenate([F, F[:, ::-1]])
    ids = []
    for s in range(0, len(F), chunk // 3):
        tri = F[s:s + chunk // 3]
        used, inv = np.unique(tri, return_inverse=True)
        vs = p.createVisualShape(p.GEOM_MESH, vertices=V[used].tolist(), indices=inv.ravel().astype(int).tolist(),
                                 uvs=uv[used].tolist(), normals=[[0, 0, 1]] * len(used))
        b = p.createMultiBody(baseMass=0, baseVisualShapeIndex=vs)
        p.changeVisualShape(b, -1, textureUniqueId=tex_id, rgbaColor=[1, 1, 1, 1])
        ids.append(b)
    return ids


# ------------------------------------------------------------------ objects as they look
_ICO = None


def _ico():
    global _ICO
    if _ICO is None:
        t = (1 + 5 ** 0.5) / 2
        V = np.array([[-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0], [0, -1, t], [0, 1, t], [0, -1, -t], [0, 1, -t],
                      [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1]], float)
        V /= np.linalg.norm(V, axis=1, keepdims=True)
        F = np.array([[0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11], [1, 5, 9], [5, 11, 4], [11, 10, 2],
                      [10, 7, 6], [7, 1, 8], [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9], [4, 9, 5],
                      [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1]])
        _ICO = (V, F)
    return _ICO


def leaf_clumps(veg, fr: Frame, tree_of, hue_of, rng, slab=3):
    """Leaf clusters filling the foliage voxels: one or two per exposed voxel (smaller ones at the edge),
    a few inside; each a lumpy icosahedron, coloured by its tree and shaded by sun, sky above and depth in
    the crown. Returns {height slab: (V, F, uv)}."""
    V0, F0 = _ico()
    pad = np.pad(veg, 1)
    exposed = veg & ~(pad[2:, 1:-1, 1:-1] & pad[:-2, 1:-1, 1:-1] & pad[1:-1, 2:, 1:-1] & pad[1:-1, :-2, 1:-1]
                      & pad[1:-1, 1:-1, 2:] & pad[1:-1, 1:-1, :-2])
    keep = exposed | (veg & ~exposed & (rng.random(veg.shape) < 0.12))
    ii, jj, kk = np.nonzero(keep)
    ex = exposed[ii, jj, kk]
    if fr.s == 1:  # near: two or three small clusters per exposed voxel, one bigger one inside
        rep = np.where(ex, rng.integers(2, 4, len(ii)), 1)
        ii, jj, kk, ex = (np.repeat(a, rep) for a in (ii, jj, kk, ex))
    col = np.cumsum(veg[:, :, ::-1], axis=2)[:, :, ::-1]
    above = col[ii, jj, np.minimum(kk + 1, veg.shape[2] - 1)] * (kk + 1 < veg.shape[2])
    sky = np.exp(-0.25 * fr.s * above)
    n = len(ii)
    # outward direction of each exposed voxel: away from its occupied neighbours
    dens = ndimage.uniform_filter(veg.astype(np.float32), 3)
    gi, gj, gk = (np.gradient(dens)[a][ii, jj, kk] for a in range(3))
    out_w = -np.stack([gj, -gi, gk], -1)
    out_w /= np.linalg.norm(out_w, axis=1, keepdims=True) + 1e-6
    jit = 0.38 if fr.s == 1 else 0.3
    centre = fr.world(ii + rng.uniform(-jit, jit, n), jj + rng.uniform(-jit, jit, n), kk + rng.uniform(-jit, jit, n))
    centre += out_w * ex[:, None] * 0.15 * fr.s
    r = (np.where(ex, rng.uniform(0.33, 0.52, n), rng.uniform(0.6, 0.9, n)) if fr.s == 1 else
         np.where(ex, rng.uniform(0.5, 0.75, n), rng.uniform(0.6, 0.9, n)) * fr.s)
    tid = tree_of[ii, jj]
    hue = np.clip(hue_of(tid) + rng.normal(0, 0.05, n), 0.02, 0.98)
    groups = {}
    for slab_k in np.unique(kk // slab):
        sel = np.nonzero(kk // slab == slab_k)[0]
        m = len(sel)
        # random rotation (via random orthonormal matrices) and lumpy radii per vertex
        Q, _ = np.linalg.qr(rng.normal(size=(m, 3, 3)))
        lump = rng.uniform(0.6, 1.3, (m, len(V0), 1))
        aniso = rng.uniform(0.7, 1.35, (m, 1, 3)) * np.array([1.1, 1.1, 0.8])
        shape = ((V0[None] * lump) @ Q) * aniso * r[sel, None, None]
        Vc = centre[sel, None, :] + shape
        Nc = shape / (np.linalg.norm(shape, axis=2, keepdims=True) + 1e-9)
        Vf, Nf = Vc.reshape(-1, 3), Nc.reshape(-1, 3)
        skv = np.repeat(sky[sel], len(V0))
        ao = np.repeat(np.where(ex[sel], 1.0, 0.55), len(V0))
        b = shade(Vf, Nf, skv, ao) * rng.uniform(0.68, 1.2, len(Vf)) * np.repeat(rng.uniform(0.8, 1.12, m), len(V0))
        b *= 0.75 + 0.25 * np.clip(Nf[:, 2] + 1, 0, 1)  # undersides darker
        uv = np.stack([0.04 + 0.92 * np.clip(b, 0, 1), np.repeat(hue[sel], len(V0))], -1)
        Ff = (np.arange(m)[:, None, None] * len(V0) + F0[None]).reshape(-1, 3)
        groups[int(slab_k)] = (Vf, Ff, uv)
    return groups


def tree_ids(veg, trees, fr: Frame):
    """Which tree each ground cell's foliage belongs to (nearest crown centre within 1.6 crown radii)."""
    n0, n1 = veg.shape[:2]
    out = -np.ones((n0, n1), int)
    if not len(trees):
        return out
    X = fr.xw + np.arange(n1) + 0.5
    Y = fr.yn - np.arange(n0) - 0.5
    sel = np.nonzero((trees[:, 0] > X[0] - 20) & (trees[:, 0] < X[-1] + 20) & (trees[:, 1] < Y[0] + 20)
                     & (trees[:, 1] > Y[-1] - 20))[0]
    if not len(sel):
        return out
    from scipy.spatial import cKDTree
    kd = cKDTree(trees[sel, :2])
    gx, gy = np.meshgrid(X, Y)
    d, k = kd.query(np.c_[gx.ravel(), gy.ravel()])
    ok = d < 1.6 * np.maximum(trees[sel[k], 3], 1.5)
    out.ravel()[ok] = sel[k[ok]]
    return out


def tree_skeletons(trunk_parts, trees, veg, tree_of, fr: Frame, rng):
    """Main branches from each trunk's top into its own crown: tubes from the crown base towards foliage
    voxels of the same tree, spread round the trunk, with a couple of side branches each."""
    tubes = []
    for kind, p0, p1, r0, r1 in trunk_parts:
        if abs((p1 - p0)[2]) < 0.8 * np.linalg.norm(p1 - p0):
            continue  # felled
        x, y = p1[0], p1[1]
        i = int(np.clip(fr.yn - y - 0.5, 0, veg.shape[0] - 1))
        j = int(np.clip(x - fr.xw - 0.5, 0, veg.shape[1] - 1))
        t = tree_of[i, j]
        R = 6
        a0, a1, b0, b1 = max(0, i - R), min(veg.shape[0], i + R + 1), max(0, j - R), min(veg.shape[1], j + R + 1)
        mine = veg[a0:a1, b0:b1] & ((tree_of[a0:a1, b0:b1] == t)[:, :, None] if t >= 0 else True)
        fi, fj, fk = np.nonzero(mine)
        if not len(fi):
            continue
        P = fr.world((fi + a0).astype(float), (fj + b0).astype(float), fk.astype(float))
        base = p1 - np.array([0, 0, 0.3])
        P = P[P[:, 2] > base[2] + 0.5]
        if not len(P):
            continue
        ang = np.arctan2(P[:, 1] - y, P[:, 0] - x)
        nb = int(np.clip(len(P) // 40 + 3, 3, 7))
        for s_ in range(nb):
            a = (s_ + rng.uniform(-0.3, 0.3)) * 2 * np.pi / nb - np.pi
            d_ang = np.abs((ang - a + np.pi) % (2 * np.pi) - np.pi)
            cand = np.nonzero(d_ang < np.pi / nb)[0]
            if not len(cand):
                continue
            # aim at a voxel two-thirds of the way out in that direction
            dist = np.hypot(P[cand, 0] - x, P[cand, 1] - y)
            tip = P[cand[np.argsort(dist)[int(len(cand) * 0.66)]]]
            start = base + np.array([0, 0, rng.uniform(0, 1.0)])
            rb = max(0.05, r1 * 0.75)
            mid = start + (tip - start) * 0.5 + np.array([0, 0, 0.4])
            tubes += [("branch", start, mid, rb, rb * 0.65), ("branch", mid, tip, rb * 0.65, 0.03)]
            for _ in range(2):
                u = rng.uniform(0.35, 0.8)
                q = start + (tip - start) * u
                dirn = rng.normal(size=3)
                dirn[2] = abs(dirn[2]) + 0.3
                tubes.append(("twig", q, q + dirn / np.linalg.norm(dirn) * rng.uniform(1.0, 2.2), rb * 0.4, 0.02))
    return tubes


def small_veg(veg, fr: Frame, rng):
    """Foliage pieces that are not part of a crown (small, low, apart from the canopy): saplings (upright,
    from the ground) become a stem with a small crown; the rest are dead branches, bare sticks."""
    lab, n = ndimage.label(veg, structure=np.ones((3, 3, 3), bool))
    sizes = ndimage.sum(veg, lab, range(1, n + 1))
    tubes, crown_mask = [], np.zeros_like(veg)
    for l_, sl in enumerate(ndimage.find_objects(lab), 1):
        if sl is None or sizes[l_ - 1] > 40 or sl[2].stop > 9:
            continue
        m = lab[sl] == l_
        ii, jj, kk = np.nonzero(m)
        ii, jj, kk = ii + sl[0].start, jj + sl[1].start, kk + sl[2].start
        P = fr.world(ii.astype(float), jj.astype(float), kk.astype(float))
        upright = (kk.min() <= 1) and (np.ptp(P[:, 0]) < 3.5 and np.ptp(P[:, 1]) < 3.5)
        veg[ii, jj, kk] = False
        if upright:
            ci, cj = ii.mean(), jj.mean()
            gz = float(fr.ground(np.array([ci]), np.array([cj]))[0])
            x, y = fr.xw + cj + 0.5, fr.yn - ci - 0.5
            top = P[:, 2].max()
            tubes.append(("stem", np.array([x, y, gz - 0.2]), np.array([x, y, top - 0.3]), 0.045, 0.015))
            wide = kk >= kk.min() + max(1, int(0.55 * (kk.max() - kk.min())))
            crown_mask[ii[wide], jj[wide], kk[wide]] = True
        else:
            c = P.mean(0)
            d = np.linalg.svd(P - c, full_matrices=False)[2][0] if len(P) > 1 else np.array([1.0, 0, 0])
            t = (P - c) @ d
            a, b = c + (t.min() - 0.3) * d, c + (t.max() + 0.3) * d
            tubes.append(("stick", a, b, 0.07, 0.025))
            for _ in range(3):
                q = a + (b - a) * rng.uniform(0.2, 0.9)
                dd = rng.normal(size=3)
                tubes.append(("stick", q, q + dd / np.linalg.norm(dd) * rng.uniform(0.4, 0.9), 0.025, 0.01))
    return tubes, crown_mask


def houses(mask, fr: Frame, rng, kind="house"):
    """Each building (or shed) as walls and a roof: an oriented rectangle fitted to its voxel footprint,
    eaves at the lower part of its roof heights, a gable ridge along the long side at its top; windows and
    a door on houses. Returns (V, F, uv) per material: walls, roof, glass/door."""
    fp = mask.any(axis=2)
    tops = np.where(mask.any(axis=2), mask.shape[2] - 1 - np.argmax(mask[:, :, ::-1], axis=2), -1)
    lab, n = ndimage.label(fp)
    walls, roofs, glass = [], [], []
    for l_ in range(1, n + 1):
        ii, jj = np.nonzero(lab == l_)
        if len(ii) < 2:
            continue
        P = np.c_[fr.xw + jj + 0.5, fr.yn - ii - 0.5]
        c = P.mean(0)
        e = np.linalg.svd(P - c, full_matrices=False)[2] if len(P) > 2 else np.eye(2)
        a1, a2 = e[0], np.array([-e[0][1], e[0][0]])
        u, v = (P - c) @ a1, (P - c) @ a2
        L0, L1 = np.percentile(u, 2) - 0.5, np.percentile(u, 98) + 0.5
        W0, W1 = np.percentile(v, 2) - 0.5, np.percentile(v, 98) + 0.5
        gz = float(np.min(fr.g[ii, jj]))
        h = tops[ii, jj] + 1.0
        ridge = gz + float(h.max())
        eave = gz + float(max(2.2, np.percentile(h, 25) if kind == "house" else h.max() - 0.4))
        if kind == "house":
            eave = min(eave, ridge - 1.2)
        corner = lambda uu, vv, zz: np.array([*(c + uu * a1 + vv * a2), zz])  # noqa: E731
        q = [corner(L0, W0, gz - 0.3), corner(L1, W0, gz - 0.3), corner(L1, W1, gz - 0.3), corner(L0, W1, gz - 0.3)]
        Q = [x + np.array([0, 0, eave - gz + 0.3]) for x in q]
        wv = rng.uniform(0.05, 0.45)  # wall colour (v of the palette)
        for s_ in range(4):
            A, B = q[s_], q[(s_ + 1) % 4]
            walls.append((np.array([A, B, Q[(s_ + 1) % 4], Q[s_]]), wv))
        mid = lambda A, B: (A + B) / 2  # noqa: E731
        R0 = mid(Q[0], Q[3]) + np.array([0, 0, ridge - eave])
        R1 = mid(Q[1], Q[2]) + np.array([0, 0, ridge - eave])
        o3 = np.array([*(0.4 * a2), 0.15])
        rv = rng.uniform(0.6, 0.95)
        roofs.append((np.array([Q[0] - o3, Q[1] - o3, R1, R0]), rv))
        roofs.append((np.array([Q[3] + o3 * [1, 1, -1], Q[2] + o3 * [1, 1, -1], R1, R0]), rv))
        walls.append((np.array([Q[0], Q[3], R0]), wv))
        walls.append((np.array([Q[1], Q[2], R1]), wv))
        if kind != "house":
            continue
        # windows (and a door) on the two long walls, 0.05 m proud of the wall
        for s_ in (0, 2):
            A, B = q[s_], q[(s_ + 1) % 4]
            out_n = -a2 if s_ == 0 else a2
            Lw = np.linalg.norm(B - A)
            dirw = (B - A) / Lw
            nwin = int(Lw // 3.2)
            for w_ in range(nwin):
                cx = (w_ + 0.5) * Lw / nwin
                for z_lo, z_hi in ((1.0, 2.2),) + (((3.6, 4.7),) if eave - gz > 5.0 else ()):
                    if s_ == 0 and w_ == nwin // 2 and z_lo < 2:
                        z_lo, z_hi, hw = 0.3, 2.3, 0.5
                    else:
                        hw = 0.6
                    base = A + dirw * cx + np.array([*(out_n * 0.05), 0])
                    pts = [base - dirw * hw + [0, 0, z_lo + 0.3], base + dirw * hw + [0, 0, z_lo + 0.3],
                           base + dirw * hw + [0, 0, z_hi + 0.3], base - dirw * hw + [0, 0, z_hi + 0.3]]
                    glass.append((np.array(pts), 0.5))
    return walls, roofs, glass


def quads_mesh(quads, light_dir_sky=0.85):
    """Polygons (quads or triangles) with flat shading; uv = (brightness, palette row)."""
    Vs, Fs, UVs = [], [], []
    base = 0
    for P, v in quads:
        n_ = np.cross(P[1] - P[0], P[2] - P[0])
        n_ = n_ / (np.linalg.norm(n_) + 1e-9)
        b = float(shade(P[:1], n_[None], np.array([light_dir_sky]), sun_w=0.55)[0])
        b2 = float(shade(P[:1], -n_[None], np.array([light_dir_sky]), sun_w=0.55)[0])
        b = max(b, b2)
        Vs.append(P)
        UVs.append(np.tile([0.04 + 0.92 * b, v], (len(P), 1)))
        Fs.append(np.array([[0, 1, 2]] + ([[0, 2, 3]] if len(P) == 4 else [])) + base)
        base += len(P)
    if not Vs:
        return None
    return np.concatenate(Vs), np.concatenate(Fs), np.concatenate(UVs)


def build(p, T, box, z0, w3, cut_levels=(None,), seed=0):
    """Everything except the ground and the drone, as real objects fitted to the simulator's voxels.
    Returns {'fixed': bodies, ('leaves', slab): bodies}, the wire strands, the frame and the textures."""
    rng = np.random.default_rng(seed)
    i0, i1, j0, j1 = box
    fr = Frame(T, box, z0)
    occ = T.occ[i0:i1, j0:j1]
    has = lambda k: (occ & k) > 0  # noqa: E731
    wire = has(w3.WIRE)
    bldg = has(w3.BLDG) & ~wire
    struct = has(w3.STRUCT) & ~wire & ~bldg
    pole = has(w3.POLE) & ~wire & ~bldg
    trunk = has(w3.TRUNK) & ~wire & ~bldg & ~pole & ~struct
    veg = (occ > 0) & ~wire & ~bldg & ~pole & ~struct & ~trunk
    col = np.cumsum(veg[:, :, ::-1], axis=2)[:, :, ::-1]
    sky_at = lambda k: np.exp(-0.25 * col[:, :, min(k, col.shape[2] - 1)])  # noqa: E731

    def fr_sky(pt):
        i = int(np.clip(round(fr.yn - pt[1] - 0.5), 0, veg.shape[0] - 1))
        j = int(np.clip(round(pt[0] - fr.xw - 0.5), 0, veg.shape[1] - 1))
        k = int(np.clip(pt[2] - fr.g[i, j], 0, col.shape[2] - 1))
        return float(np.exp(-0.25 * col[i, j, k]))

    tex = {
        "leaf": p.loadTexture(str(palette("leaf", (12, 22, 8), (122, 150, 58), (10, 22, 16), (92, 132, 66)))),
        "bark": p.loadTexture(str(palette("bark", (26, 21, 16), (120, 104, 86), (30, 27, 24), (122, 116, 108)))),
        "pole": p.loadTexture(str(palette("pole", (40, 30, 22), (150, 120, 88), (40, 30, 22), (150, 120, 88)))),
        "wall": p.loadTexture(str(palette("wall", (60, 58, 54), (236, 230, 218), (66, 56, 48), (196, 170, 140)))),
        "roof": p.loadTexture(str(palette("roof", (20, 20, 22), (104, 100, 98), (40, 26, 22), (128, 74, 58)))),
        "glass": p.loadTexture(str(palette("glass", (14, 18, 24), (70, 84, 100), (14, 18, 24), (70, 84, 100)))),
    }
    bodies = {"fixed": []}
    # trees: trunks, branches, small saplings and dead branches, then leaves
    tparts = trunks(trunk, T.trees, fr)
    sticks, sap_crowns = small_veg(veg, fr, rng)  # takes those pieces out of veg
    tree_of = tree_ids(veg, T.trees, fr)
    hue_tab = np.random.default_rng(seed + 11).uniform(0.1, 0.9, len(T.trees) + 1)
    hue_of = lambda t: hue_tab[np.where(t >= 0, t, len(T.trees))]  # noqa: E731
    branches = tree_skeletons(tparts, T.trees, veg, tree_of, fr, rng)
    m = tube_mesh(tparts + branches + sticks, fr_sky, 0.5)
    if m:
        bodies["fixed"] += push_textured(p, *m, tex["bark"])
    for slab_k, (V, F, uv) in leaf_clumps(veg | sap_crowns, fr, tree_of, hue_of, rng).items():
        bodies[("leaves", slab_k)] = push_textured(p, V, F, uv, tex["leaf"])
    # poles (with a crossarm) and flagpoles
    fp = struct.any(axis=2)
    lab, nl = ndimage.label(fp)
    sizes = ndimage.sum(fp, lab, range(1, nl + 1))
    flag_fp = np.isin(lab, 1 + np.nonzero(sizes <= 2)[0])
    pparts = poles(pole, fr)
    arms = []
    for kind, p0, p1, r0, r1 in pparts:
        near = wire[max(0, int(fr.yn - p1[1]) - 3):int(fr.yn - p1[1]) + 4, max(0, int(p1[0] - fr.xw) - 3):int(p1[0] - fr.xw) + 4]
        wi, wj = np.nonzero(near.any(axis=2))
        d = np.array([1.0, 0, 0])
        if len(wi) > 2:
            Pw = np.c_[wj, -wi].astype(float)
            d2 = np.linalg.svd(Pw - Pw.mean(0), full_matrices=False)[2][0]
            d = np.array([-d2[1], d2[0], 0.0])  # across the line
        top = p1 - np.array([0, 0, 0.6])
        arms.append(("arm", top - 0.9 * d, top + 0.9 * d, 0.05, 0.05))
    m = tube_mesh(pparts + poles(struct & flag_fp[:, :, None], fr, "flagpole") + arms, fr_sky, 0.5)
    if m:
        bodies["fixed"] += push_textured(p, *m, tex["pole"])
    # houses and sheds
    for mask, kind in ((bldg, "house"), (struct & ~flag_fp[:, :, None], "shed")):
        walls, roofs, glass = houses(mask, fr, rng, kind)
        for quads, t_ in ((walls, "wall"), (roofs, "roof"), (glass, "glass")):
            m = quads_mesh(quads)
            if m:
                bodies["fixed"] += push_textured(p, *m, tex[t_])
    return bodies, wire_strands(wire, fr), fr, tex


def build_far(p, T, far_box, near_box, z0, w3, tex, step=2):
    """The world beyond the detailed box, from the same voxels at 2 m (foliage, buildings, trunks left out:
    too thin to see at that distance). Returns the bodies."""
    i0, i1, j0, j1 = far_box
    fr = Frame(T, far_box, z0, step)
    s = step
    occ = T.occ[i0:i1, j0:j1]
    n0, n1 = occ.shape[0] // s * s, occ.shape[1] // s * s
    veg = ((occ[:n0, :n1] & w3.VEG) > 0)
    bl = ((occ[:n0, :n1] & (w3.BLDG | w3.STRUCT)) > 0)
    nz = veg.shape[2] // s * s

    def down(m):
        m = m[:, :, :nz]
        return m.reshape(n0 // s, s, n1 // s, s, nz // s, s).mean((1, 3, 5)) > 0.2

    veg2, bl2 = down(veg), down(bl)
    a0, a1, b0, b1 = near_box
    hi0, hi1 = max(0, (a0 - i0) // s + 1), max(0, (a1 - i0) // s - 1)
    hj0, hj1 = max(0, (b0 - j0) // s + 1), max(0, (b1 - j0) // s - 1)
    veg2[hi0:hi1, hj0:hj1] = False
    bl2[hi0:hi1, hj0:hj1] = False
    out = []
    rng = np.random.default_rng(5)
    hue_of = lambda t: np.full(np.shape(t), 0.5) + rng.uniform(-0.35, 0.35, np.shape(t))  # noqa: E731
    tid = np.zeros(veg2.shape[:2], int)
    for V, F, uv in leaf_clumps(veg2, fr, tid, hue_of, rng, slab=1000).values():
        out += push_textured(p, V, F, uv, tex["leaf"])
    # buildings out there: as houses, from the full-resolution voxels (left out inside the near box)
    fr1 = Frame(T, far_box, z0, 1)
    blm = (occ & (w3.BLDG | w3.STRUCT)) > 0
    blm[max(0, a0 - i0):max(0, a1 - i0), max(0, b0 - j0):max(0, b1 - j0)] = False
    walls, roofs, glass = houses(blm, fr1, rng, "house")
    for quads, t_ in ((walls, "wall"), (roofs, "roof"), (glass, "glass")):
        m = quads_mesh(quads)
        if m:
            out += push_textured(p, *m, tex[t_])
    return out


def ground_detail(img, canopy, seed=0):
    """Leaf litter and dappled light where the canopy covers the ground; grass texture in the open."""
    a = np.asarray(img, float)
    h, w = a.shape[:2]
    rng = np.random.default_rng(seed)
    fine = ndimage.gaussian_filter(rng.normal(0, 1, (h, w)), 0.7)
    blot = ndimage.gaussian_filter(rng.normal(0, 1, (h, w)), 3.0)
    blot /= blot.std() + 1e-9
    forest = ndimage.binary_dilation(canopy > 0.3, iterations=3)
    cov = ndimage.gaussian_filter(np.maximum(forest.astype(float), np.clip(canopy, 0, 1)), 1.0)
    cov = np.asarray(Image.fromarray((np.clip(cov, 0, 1) * 255).astype(np.uint8)).resize((w, h), Image.BILINEAR),
                     float)[..., None] / 255
    sat = (a.max(2) - a.min(2)) / (a.max(2) + 1)
    bright = a.mean(2)
    pv = ndimage.binary_opening((sat < 0.16) & (bright > 95), iterations=2)
    paved = ndimage.gaussian_filter(pv.astype(float), 0.8)[..., None]
    grit = ndimage.gaussian_filter(rng.normal(0, 1, (h, w)), 0.6)
    gravel = np.array([118, 114, 104], float) + 22 * grit[..., None] + 8 * blot[..., None]
    grass = np.array([92, 104, 56], float) + 14 * fine[..., None] + np.array([12, 9, 2]) * blot[..., None]
    a = gravel * paved + grass * (1 - paved)
    litter = np.array([88, 70, 46], float) + 16 * fine[..., None] + np.array([10, 7, 3]) * blot[..., None]
    dapple = 0.55 + 0.25 * np.clip(blot, -1.5, 1.5)[..., None] / 1.5
    floor = litter * dapple
    a = a * (1 - 0.9 * cov) + floor * 0.9 * cov
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


def atmosphere(rgb, depth, near, far, sky_top=(118, 156, 205), sky_bot=(214, 224, 233), haze=(196, 208, 220)):
    """Sky gradient where nothing is drawn, distance haze elsewhere."""
    h, w = depth.shape
    z = far * near / (far - (far - near) * depth)  # linear distance along the view
    t = (np.arange(h) / h)[:, None, None]
    grad = np.array(sky_top) * (1 - t) + np.array(sky_bot) * t
    out = rgb.astype(float)
    sky = depth >= 0.99999
    f = (1 - np.exp(-np.clip(z - 20, 0, None) / 260.0))[..., None] * 0.85
    out = out * (1 - f) + np.array(haze) * f
    out[sky] = np.broadcast_to(grad, (h, w, 3))[sky]
    return np.clip(out, 0, 255).astype(np.uint8)
