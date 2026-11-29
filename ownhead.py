"""
ownhead.py - «Eget hode»: lager ditt eget 3D-ansikt ut fra foto forfra og
foto fra siden, og legger spillmodellen helt over pa det.

Forskjell fra mal-modus / presis modus:
  - Malens hodeform brukes IKKE. Malen gir bare «nettet» som spillet krever
    (skjelett, UV-kart, oyne/munn-hull, materialer). Hele ansiktsflaten flyttes
    til ditt ansikt, uten styrke- eller maks-mm-grense.
  - Dybden kommer fra MediaPipe (478 3D-punkter) og rettes med HELE
    profilkurven fra sidebildet (panne, neserygg, nesetupp, lepper, hake).
  - Ansiktsflaten mellom punktene snappes til ditt ansikt (tett tilpasning),
    ikke bare dras med av noen fa punkter.
  - Teksturen lages fra begge bildene: forfra til ansiktet, profilbildet
    (speilet til den andre siden) til kinn, tinninger og orer.

Alt er gratis og kjorer lokalt (numpy + Pillow + MediaPipe), ingen GPU.

Koordinater som i shape.py: meter, Y opp, Z frem, -X = venstre slik du ser bildet.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageFilter

import dense
import render3d
import shape
from fmdl import Fmdl

# MediaPipe-punkter langs midtlinja (panne -> hake)
MIDLINE_MP = [10, 151, 9, 8, 168, 6, 197, 195, 5, 4, 1, 19, 94, 2, 164, 0, 11, 12, 13, 14, 15, 16, 17,
              18, 200, 199, 175, 152]
# profilpunkt (shape.PROFILE_LANDMARKS-rekkefolge) -> MediaPipe-indeks
PROFILE_TO_MP = {1: 168, 2: 4, 3: 0, 4: 17, 5: 152}
EYE_CENTER_MP = (468, 473)
LIPS_MP = (13, 14)
CHEEK_MP = (50, 280)
# kinnbein/kinn litt innenfor kanten (dybden pa selve kanten er usikker bade i bildet og pa modellen)
SIDE_MP = {50, 280, 187, 411, 147, 376, 123, 352, 116, 345, 205, 425}


@dataclass
class OwnHeadSettings:
    symmetric: bool = True       # speiler ansiktet (fjerner stoy fra bildene)
    use_profile: bool = True     # rett dybden med profilbildet
    side_texture: bool = True    # hent kinn/orer fra profilbildet
    depth_scale: float = 1.0     # ekstra skala pa MediaPipe-dybden (1 = som malt)
    detail: float = 0.35         # 0 = bare ditt ansikt, 1 = behold mer av malens smadetaljer
    snap: bool = False           # tett z-snapping (kan krolle nesebor) - av som standard
    clean_texture: bool = True   # glatt warp av fotoet i UV (ingen revner/bolger)
    max_mm: float = 30.0         # bare en sikkerhetsgrense mot helt feile punkter


# ---------------------------------------------------------------------------
# hjelpere
def _weld(P: np.ndarray, tol=1e-5):
    """Slar sammen like posisjoner (huden kan vaere delt i flere mesher med sommer)."""
    key = np.round(P / tol).astype(np.int64)
    _, inv = np.unique(key, axis=0, return_inverse=True)
    return inv.reshape(-1)


def _neighbors(F: np.ndarray, weld: np.ndarray, n: int):
    e = np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    e = weld[e]
    e = e[e[:, 0] != e[:, 1]]
    e = np.vstack([e, e[:, ::-1]])
    e = np.unique(e, axis=0)
    deg = np.bincount(e[:, 0], minlength=n).astype(np.float64)
    return e, deg


def _smooth(values: np.ndarray, F, weld, iterations: int) -> np.ndarray:
    """Laplace-glatting av en verdi per verteks over (sammensveiset) hud."""
    n = weld.max() + 1
    e, deg = _neighbors(F, weld, n)
    v = np.zeros((n,) + values.shape[1:])
    cnt = np.bincount(weld, minlength=n).astype(np.float64)
    np.add.at(v, weld, values)
    v /= np.maximum(cnt, 1).reshape((-1,) + (1,) * (values.ndim - 1))
    for _ in range(iterations):
        acc = np.zeros_like(v)
        np.add.at(acc, e[:, 0], v[e[:, 1]])
        mean = acc / np.maximum(deg, 1).reshape((-1,) + (1,) * (values.ndim - 1))
        v = 0.5 * v + 0.5 * np.where(deg.reshape((-1,) + (1,) * (values.ndim - 1)) > 0, mean, v)
    return v[weld]


def _knn(src: np.ndarray, q: np.ndarray, k: int, chunk=2048):
    """(avstander, indekser) til k naermeste i src for hvert punkt i q (ren numpy)."""
    D = np.empty((len(q), k))
    I = np.empty((len(q), k), np.int64)
    for s in range(0, len(q), chunk):
        d2 = ((q[s:s + chunk, None, :] - src[None, :, :]) ** 2).sum(-1)
        idx = np.argpartition(d2, min(k, d2.shape[1] - 1), axis=1)[:, :k]
        dd = np.take_along_axis(d2, idx, 1)
        o = np.argsort(dd, 1)
        I[s:s + chunk] = np.take_along_axis(idx, o, 1)
        D[s:s + chunk] = np.sqrt(np.take_along_axis(dd, o, 1))
    return D, I


def _dedupe(C: np.ndarray, d: np.ndarray, tol: float, ids=None):
    """Slar sammen punkter som ligger nesten oppa hverandre (f.eks. over- og
    underleppe pa en lukket munn) - ellers kan RBF-feltet eksplodere."""
    keep_c, keep_d, keep_i, used = [], [], [], np.zeros(len(C), bool)
    for i in range(len(C)):
        if used[i]:
            continue
        near = (np.linalg.norm(C - C[i], axis=1) < tol) & ~used
        used |= near
        keep_c.append(C[near].mean(0))
        keep_d.append(d[near].mean(0))
        if ids is not None:
            keep_i.append(set(int(x) for x in np.asarray(ids)[near]))
    if ids is not None:
        return np.array(keep_c), np.array(keep_d), keep_i
    return np.array(keep_c), np.array(keep_d)


# MediaPipe-punkter i folder: nesebor/nesevinger, leppenes indre kant, oyelokkenes kant
FOLD_MP = set([79, 309, 59, 289, 60, 290, 166, 392, 20, 250, 75, 305, 240, 460, 99, 328, 97, 326, 98, 327,
               64, 294, 48, 278, 115, 344, 220, 440, 218, 438, 237, 457, 2, 141, 370, 94, 19, 125, 354,
               78, 308, 95, 324, 88, 318, 178, 402, 87, 317, 14, 13, 82, 312, 81, 311, 80, 310, 191, 415,
               33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246,
               263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466])


def _near_fold(_c, ids) -> bool:
    return bool(ids) and any(i in FOLD_MP for i in ids)


def _bary_eval(P, F, bary):
    tri, bc = bary
    return (P[F[tri]] * bc[..., None]).sum(1)


def _smoothstep(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


class SkinField:
    """Forskyvning som er eksakt pa hudverteksene (P0 -> P0 + D). Alt annet
    (oyevipper, munnhule, har, oyeepler) folger naermeste hud."""

    def __init__(self, P0: np.ndarray, D: np.ndarray):
        self.P0, self.D = P0, D

    def __call__(self, p):
        p = np.asarray(p, float)
        Dd, I = _knn(self.P0, p, 8)
        w = 1.0 / (Dd + 1e-6) ** 2
        w /= w.sum(1, keepdims=True)
        return (w[..., None] * self.D[I]).sum(1)


def _bary(P: np.ndarray, F: np.ndarray, pts: np.ndarray):
    """For hvert punkt: trekanten det ligger naermest og barysentriske vekter."""
    cen = P[F].mean(1)
    tri = np.zeros(len(pts), np.int64)
    bcs = np.zeros((len(pts), 3))
    dist = np.zeros(len(pts))
    for k, p in enumerate(pts):
        cand = np.argsort(((cen - p) ** 2).sum(1))[:12]
        best = (1e9, 0, np.array([1.0, 0, 0]))
        for f in cand:
            a, b, c = P[F[f]]
            v0, v1, v2 = b - a, c - a, p - a
            d00, d01, d11 = v0 @ v0, v0 @ v1, v1 @ v1
            den = d00 * d11 - d01 * d01
            if abs(den) < 1e-20:
                continue
            v = (d11 * (v2 @ v0) - d01 * (v2 @ v1)) / den
            w = (d00 * (v2 @ v1) - d01 * (v2 @ v0)) / den
            bc = np.clip([1 - v - w, v, w], 0, 1)
            bc /= bc.sum()
            dd = np.linalg.norm(bc @ P[F[f]] - p)
            if dd < best[0]:
                best = (dd, f, bc)
        dist[k], tri[k], bcs[k] = best
    return tri, bcs, dist


def solve_surface(P0, F, weld, pts, disp, fixed, smooth=0.15, fixed_w=4.0, z_weight=None):
    """Glatt forskyvning av hele huden som treffer punktene (pts -> pts + disp).
    Loses pa selve nettet (bi-Laplace), sa den buler ikke ut slik RBF kan.
    Punktene festes barysentrisk i trekanten de ligger i (ikke til naermeste
    hjorner), sa folder ved nesebor og lepper ikke krolles.
    fixed: hudvertekser som skal sta i ro (hals mot kroppen).
    z_weight: vekt per punkt for dybden (0 = bare x/y styres av punktet)."""
    n = weld.max() + 1
    e, deg = _neighbors(F, weld, n)
    M = np.eye(n)
    np.add.at(M, (e[:, 0], e[:, 1]), -1.0 / np.maximum(deg[e[:, 0]], 1))
    tri, bc, _ = _bary(P0, F, pts)
    C = np.zeros((len(pts), n))
    for k in range(3):
        np.add.at(C, (np.arange(len(pts)), weld[F[tri, k]]), bc[:, k])
    fw = np.zeros(n, bool)
    fw[weld[fixed]] = True
    Fm = np.zeros((fw.sum(), n))
    Fm[np.arange(fw.sum()), np.where(fw)[0]] = fixed_w
    S = smooth ** 2 * (M.T @ M) + Fm.T @ Fm + 1e-8 * np.eye(n)
    X = np.zeros((n, 3))
    for ax in range(3):
        w = np.ones(len(pts)) if (ax < 2 or z_weight is None) else np.asarray(z_weight, float)
        Cw = C * w[:, None]
        X[:, ax] = np.linalg.solve(S + Cw.T @ C, Cw.T @ disp[:, ax])
    return X[weld]


def fold_score(P0, P1, F, region=None) -> float:
    """Andel (arealvektet) av trekantene der flaten er knekt eller snudd
    (normalen dreid mer enn 50 grader). 0 = helt glatt deformasjon."""
    def nrm(P):
        n = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]])
        a = np.linalg.norm(n, axis=1)
        return n / (a[:, None] + 1e-15), a
    n0, a0 = nrm(P0)
    n1, _ = nrm(P1)
    bad = (n0 * n1).sum(1) < np.cos(np.radians(50))
    w = a0 if region is None else a0 * region
    return float((bad * w).sum() / (w.sum() + 1e-15))


# ---------------------------------------------------------------------------
# profilbildet
class Profile:
    """Profilkurven (forreste punkt per rad) og kobling profil-foto <-> modell."""

    def __init__(self, img: Image.Image, pts):
        import autopoints
        self.img = img
        self.pts = np.asarray(pts, float)
        right, left, _fg, scale = autopoints._contour(img)
        tip, eye = self.pts[2], self.pts[6]
        self.sign = 1 if tip[0] >= eye[0] else -1        # +1: nesa peker mot hoyre i bildet
        self.xs = (right if self.sign > 0 else left) / scale
        self.scale = scale
        self.a = self.b = self.k = self.c = None
        self.trend = (0.0, 0.0)   # helning mellom bildene: z_profil = z_modell + t0*y + t1

    def u_at(self, v: np.ndarray) -> np.ndarray:
        """Konturens x (piksler) i hoyde v (piksler)."""
        r = np.asarray(v, float) * self.scale
        r0 = np.clip(np.floor(r).astype(int), 0, len(self.xs) - 2)
        f = r - r0
        return self.xs[r0] * (1 - f) + self.xs[r0 + 1] * f

    def fit(self, T: np.ndarray):
        """Kobler profilbildet til modellens koordinater via punktene langs midtlinja.
        T: 478 malpunkter (modellkoordinater) fra bildet forfra."""
        vs, ys = [], []
        for k, mp in PROFILE_TO_MP.items():
            vs.append(self.pts[k, 1])
            ys.append(T[mp, 1])
        A = np.column_stack([vs, np.ones(len(vs))])
        (a, b), *_ = np.linalg.lstsq(A, np.array(ys), rcond=None)
        self.a, self.b, self.k = a, b, abs(a)
        # dybde: z = sign*k*u + c. c velges slik at midtlinja passer best (median)
        mid = np.array(MIDLINE_MP)
        u = self.u_at((T[mid, 1] - b) / a)
        ok = ~np.isnan(u)
        self.c = float(np.median(T[mid[ok], 2] - self.sign * self.k * u[ok]))

    def z_at(self, y: np.ndarray) -> np.ndarray:
        return self.sign * self.k * self.u_at((np.asarray(y) - self.b) / self.a) + self.c

    def to_photo(self, y: np.ndarray, z: np.ndarray) -> np.ndarray:
        y = np.asarray(y, float)
        z = np.asarray(z, float) + self.trend[0] * y + self.trend[1]
        u = (z - self.c) / (self.sign * self.k)
        v = (np.asarray(y) - self.b) / self.a
        return np.column_stack([u, v])

    def skin_mask(self, cheek_uv) -> np.ndarray:
        """Hud i profilbildet (0..1), ut fra fargen pa kinnet."""
        W, H = self.img.size
        f = 800.0 / max(W, H)
        small = self.img.convert("RGB").resize((int(W * f), int(H * f)), Image.BILINEAR)
        a = np.asarray(small, np.float32)
        cu, cv = np.asarray(cheek_uv) * f
        r = max(4, int(0.012 * max(a.shape)))
        patch = a[int(cv) - r:int(cv) + r, int(cu) - r:int(cu) + r].reshape(-1, 3)
        ref = np.median(patch, 0)
        lum = a.sum(-1) + 1e-3
        chroma = a / lum[..., None]
        rc = ref / (ref.sum() + 1e-3)
        dist = np.linalg.norm(chroma - rc, axis=-1)
        lr = lum / (ref.sum() + 1e-3)
        m = (_smoothstep(1 - (dist - 0.02) / 0.03) * ((lr > 0.45) & (lr < 1.8))).astype(np.float32)
        im = Image.fromarray((m * 255).astype(np.uint8), "L").filter(ImageFilter.MedianFilter(5))
        im = im.filter(ImageFilter.MinFilter(5)).filter(ImageFilter.GaussianBlur(2))
        return np.asarray(im.resize((W, H), Image.BILINEAR), np.float32) / 255.0


# ---------------------------------------------------------------------------
class OwnFit(dense.Fit):
    """Samme grensesnitt som dense.Fit (field, project_texture), men lager
    hodeformen helt fra bildene."""

    def __init__(self, fm: Fmdl, model_lm: np.ndarray, photo_lm: np.ndarray, s: OwnHeadSettings,
                 side_img: Image.Image | None = None, side_pts=None, template_img: Image.Image | None = None):
        self.fm, self.s = fm, s
        self.side_img = side_img
        self.template_img = template_img
        photo_lm = np.asarray(photo_lm, float)
        valid = ~np.isnan(model_lm[:, 0])
        valid[len(photo_lm):] = False
        self.valid = np.where(valid)[0]
        if len(self.valid) < 150:
            raise ValueError(f"Fant bare {len(self.valid)} ansiktspunkter pa basismodellen. Prov en annen basis.")
        L = model_lm[self.valid]
        Q = photo_lm[self.valid]
        stable = np.array([i not in dense.UNSTABLE for i in self.valid])

        # 1) ditt ansikt i modellens koordinater (alle 478 punkter)
        q2 = photo_lm[:, :2] * [1, -1]
        sc, R, t = dense._similarity(q2[self.valid][stable], L[stable, :2])
        self.photo_to_model = (sc, R, t)
        T = np.zeros((len(photo_lm), 3))
        T[:, :2] = (sc * (R @ q2.T)).T + t
        T[:, 2] = -photo_lm[:, 2] * sc * s.depth_scale
        # dybden festes ved sidene av ansiktet (foran orene), slik at hodeskallen,
        # orene og halsen star der de skal, og nese/munn/hake far sin egen dybde
        side_ok = [k for k, i in enumerate(self.valid) if i in SIDE_MP]
        if len(side_ok) >= 3:
            T[:, 2] += np.median(L[side_ok, 2] - T[self.valid[side_ok], 2])
        else:
            T[:, 2] += np.mean(L[stable, 2] - T[self.valid[stable], 2])
        self.profile = None
        self.profile_dz = np.zeros(len(T))
        if s.use_profile and side_img is not None and side_pts is not None and len(side_pts) == shape.N_PROFILE:
            try:
                self.profile = Profile(side_img, side_pts)
                self.profile.fit(T)
                self.profile_dz = self._profile_correction(T)
                T[:, 2] += self.profile_dz
            except Exception:  # noqa: BLE001 - profilen er et tillegg; uten den brukes bare forfra
                self.profile = None
        if s.symmetric:
            T = self._symmetrize_targets(T, model_lm)
        self.T = T

        # 2) glatt felt som flytter malens punkter til dine (full styrke)
        disp = T[self.valid] - L
        edge = np.array([i in dense.FACE_OVAL for i in self.valid])
        disp[edge, 2] = 0.0   # dybden i ansiktskanten er usikker: la feltet bestemme den
        disp = shape.clamp_disp(disp, s.max_mm / 1000.0)
        Lc, disp, self._dedupe_ids = _dedupe(L, disp, 0.0025, ids=self.valid)
        P0, UV, F, ids = shape.skin_geometry(fm)
        weld = _weld(P0)
        chin_y = L[:, 1].min()
        back_z = L[:, 2].min() - 0.05
        fixed = np.where((P0[:, 1] < chin_y - 0.04) | (P0[:, 2] < back_z))[0]
        # i folder (nesebor, leppekant, oyelokk-kant) er MediaPipe-dybden usikker:
        # der styrer punktene bare x/y, og dybden folger av glatt form
        tri_l, bc_l, _ = _bary(P0, F, Lc)
        self._lc_bary = (tri_l, bc_l)
        zw = np.array([0.15 if _near_fold(c, Lc_ids) else 1.0 for c, Lc_ids in zip(Lc, self._dedupe_ids)])
        # automatisk kvalitetskontroll: glatt nok til at ingenting krolles/knekker
        face_tri = np.zeros(len(F))
        cen0 = P0[F].mean(1)
        face_tri[(cen0[:, 2] > L[:, 2].min()) & (cen0[:, 1] > chin_y - 0.01)] = 1.0
        self.shape_log = []
        for smooth in (0.08, 0.15, 0.3, 0.6, 1.2):
            D = solve_surface(P0, F, weld, Lc, disp, fixed, smooth=smooth, z_weight=zw)
            fs = fold_score(P0, P0 + D, F, face_tri)
            err = np.median(np.linalg.norm((_bary_eval(P0 + D, F, self._lc_bary) - Lc) - disp, axis=1))
            self.shape_log.append((smooth, fs, err))
            if fs < 0.004:
                break
        if s.detail < 1.0 and s.snap:
            D[:, 2] += self._snap(P0, F, ids, weld, D)
        self.field = SkinField(P0, D)
        self.L, self.Q = L, Q
        self.photo_full = photo_lm

    # ---- dybde fra profilen ----
    def _profile_correction(self, T):
        pr = self.profile
        mid = np.array(MIDLINE_MP)
        zp = pr.z_at(T[mid, 1])
        ok = ~np.isnan(zp)
        corr = np.clip(zp[ok] - T[mid[ok], 2], -0.012, 0.012)
        y = T[mid[ok], 1]
        o = np.argsort(y)
        y, corr = y[o], corr[o]
        if len(corr) >= 3:  # fjern enkeltutslag
            c2 = corr.copy()
            for i in range(1, len(corr) - 1):
                c2[i] = np.median(corr[i - 1:i + 2])
            corr = c2
        # fjern hodehelning (profilbildet kan vaere tatt med haka litt opp/ned):
        # en lineaer trend i dybden langs hoyden er rotasjon, ikke form
        if len(corr) >= 4:
            A = np.column_stack([y, np.ones_like(y)])
            coef, *_ = np.linalg.lstsq(A, corr, rcond=None)
            pr.trend = (float(coef[0]), float(coef[1]))
            corr = np.clip(corr - A @ coef, -0.01, 0.01)
        self.profile_corr = (y, corr)
        dz = np.interp(T[:, 1], y, corr, left=corr[0], right=corr[-1])
        return dz * np.exp(-(T[:, 0] / 0.02) ** 2)

    @staticmethod
    def _symmetrize_targets(T, model_lm):
        """Speiler ansiktet. Speilparene finnes pa basismodellen (symmetrisk), ellers i bildet."""
        cx = np.median(T[MIDLINE_MP, 0])
        base = T.copy()
        base[:, 0] -= cx
        ml = np.full_like(base, np.nan)
        n = min(len(model_lm), len(base))
        ml[:n] = model_lm[:n]
        pairs = dense.mirror_pairs(ml, tol=0.004)
        pb = dense.mirror_pairs(base, tol=0.006)
        pairs = np.where(pairs >= 0, pairs, pb)
        out = base.copy()
        for i, j in enumerate(pairs):
            if j >= 0 and pairs[j] == i:
                out[i] = 0.5 * (base[i] + base[j] * [-1, 1, 1])
        out[MIDLINE_MP, 0] = 0.0
        out[:, 0] += cx
        return out

    # ---- tett tilpasning ----
    def _snap(self, P0, F, ids, weld, D):
        s = self.s
        P1 = P0 + D
        T = self.T
        use = np.array([i for i in range(468) if not np.isnan(T[i, 0])])
        xy = T[use, :2]
        lo = xy.min(0) - 0.002
        px = 0.0005
        size = (int((xy[:, 0].max() - lo[0] + 0.002) / px) + 1, int((xy[:, 1].max() - lo[1] + 0.002) / px) + 1)

        def grid(p):
            return np.column_stack([(p[:, 0] - lo[0]) / px, size[1] - 1 - (p[:, 1] - lo[1]) / px])
        import facecore
        tris = np.array(facecore.delaunay(xy), np.int64)
        e = np.linalg.norm(xy[tris] - xy[np.roll(tris, 1, 1)], axis=2).max(1)
        tris = tris[e < 0.03]       # ikke fyll inn konkave kanter
        att, zt, cov = render3d.rasterize(grid(T[use]), T[use, 2], tris, T[use, 2:3].astype(np.float32), size)
        # hvor langt inn i ansiktet (myk kant)
        covim = Image.fromarray((cov * 255).astype(np.uint8), "L").filter(ImageFilter.MinFilter(9))
        covim = covim.filter(ImageFilter.GaussianBlur(10))
        inner = np.asarray(covim, np.float32) / 255.0
        g = grid(P1)
        zt_v = render3d.sample(np.where(cov, zt, np.nan)[..., None], g[:, 0], g[:, 1])[:, 0]
        in_v = render3d.sample(inner[..., None], g[:, 0], g[:, 1])[:, 0]
        # synlig forfra (ikke innsiden av munnen / bak nesa)
        _, zb, cv2 = render3d.rasterize(g, P1[:, 2], F, P1[:, 2:3].astype(np.float32), size)
        xi = np.clip(g[:, 0].astype(int), 0, size[0] - 1)
        yi = np.clip(g[:, 1].astype(int), 0, size[1] - 1)
        visible = P1[:, 2] >= np.where(cv2[yi, xi], zb[yi, xi], -np.inf) - 0.0015
        n = shape.vertex_normals(P1, F, ids)
        w = _smoothstep((n[:, 2] - 0.25) / 0.35) * in_v * visible
        # hold igjen rundt oyehullene og munnspalten (der malens kanter ma passe)
        for i in EYE_CENTER_MP:
            if not np.isnan(T[i, 0]):
                dd = np.linalg.norm(P1[:, :2] - T[i, :2], axis=1)
                w *= _smoothstep((dd - 0.012) / 0.008)
        lip = np.nanmean(T[list(LIPS_MP)], 0)
        dd = np.hypot((P1[:, 0] - lip[0]) / 2.5, P1[:, 1] - lip[1])
        w *= 0.3 + 0.7 * _smoothstep((dd - 0.003) / 0.006)
        dz = np.where(np.isnan(zt_v), 0.0, zt_v - P1[:, 2]) * w
        dz = np.clip(dz, -0.012, 0.012)
        if s.symmetric:
            mir = P0 * [-1, 1, 1]
            D, I = _knn(P0, mir, 1)
            ok = D[:, 0] < 0.002
            dz = np.where(ok, 0.5 * (dz + dz[I[:, 0]]), dz)
        # lavpass: malens sma former (nesebor, lepper) kan beholdes med «detail»
        it = int(4 + 40 * s.detail)
        dz_s = _smooth(dz, F, weld, it)
        dz = dz_s + (1 - s.detail) * (_smooth(dz, F, weld, 3) - dz_s)
        return dz

    # ---- tekstur ----
    def project_texture(self, photo: Image.Image, tex_size, template_pts=None, hairline_px=None):
        warped, cover = super().project_texture(photo, tex_size, template_pts, hairline_px)
        if self.s.clean_texture:
            try:
                cw, cc = self._clean_front(photo, tex_size, hairline_px)
                # der flaten vender bort fra kameraet (nesesider, kinn mot orene) blir fotoet
                # forfra utstrakt: la profilbildet ta over der
                cc = cc * self._front_facing_uv(tex_size)
                # den glatte warpen eier hele ansiktet; 3D-projeksjonen brukes bare utenfor
                warped = cw * cc[..., None] + warped * (1 - cc[..., None])
                cover = np.maximum(cc, cover * (1 - cc))
            except Exception:  # noqa: BLE001
                import traceback
                traceback.print_exc()
        if not (self.s.side_texture and self.profile is not None):
            return warped, cover
        try:
            side, scov = self._side_texture(tex_size)
        except Exception:  # noqa: BLE001
            import traceback
            traceback.print_exc()
            return warped, cover
        # fargetilpasning profil -> forfra der begge ser huden
        both = (cover > 0.5) & (scov > 0.5)
        if both.sum() > 200:
            gain = warped[both].mean(0) / np.maximum(side[both].mean(0), 1e-3)
            side = np.clip(side * np.clip(gain, 0.6, 1.6), 0, 1)
        wf = cover
        ws = scov * 0.6 * (1 - np.clip(cover * 1.5, 0, 1))   # profilen bare der forfra ikke ser
        tot = wf + ws
        col = (warped * wf[..., None] + side * ws[..., None]) / np.maximum(tot, 1e-6)[..., None]
        has = tot > 1e-4
        out = np.where(has[..., None], col, warped)
        return out.astype(np.float32), np.maximum(cover, scov).astype(np.float32)

    def _side_texture(self, tex_size):
        pr = self.profile
        fm = self.fm
        P0, UV, F, ids = shape.skin_geometry(fm)
        P1 = P0 + self.field(P0)
        n = shape.vertex_normals(P1, F, ids)
        s_vis = -1.0 if pr.sign > 0 else 1.0      # hvilken side av modellen profilbildet viser
        W, H = tex_size
        uvpx = UV * [W - 1, H - 1]
        attrs = np.column_stack([P1, n[:, 0]]).astype(np.float32)
        att, _, cov = render3d.rasterize(uvpx, P1[:, 2], F, attrs, (W, H))
        sel = cov
        p = att[sel][:, :3]
        nx = att[sel][:, 3]
        side_of = np.sign(p[:, 0])
        side_of[side_of == 0] = 1
        out_n = nx * side_of                            # >0 = flaten vender ut mot siden
        facing = _smoothstep((out_n - 0.25) / 0.4)
        pm = p.copy()
        pm[:, 0] = s_vis * np.abs(p[:, 0])              # speilet til siden som er fotografert
        uv = pr.to_photo(pm[:, 1], pm[:, 2])
        ph = np.asarray(pr.img.convert("RGB"), np.float32) / 255.0
        cols = render3d.sample(ph, uv[:, 0], uv[:, 1])
        # skjult bak nesa/kinnet sett fra siden?
        vuv = pr.to_photo(P1[:, 1], P1[:, 2])
        lo = vuv.min(0) - 5
        k = 512 / max(vuv.max(0) - lo)
        _, zb, zc = render3d.rasterize((vuv - lo) * k, s_vis * P1[:, 0], F,
                                       P1[:, :1].astype(np.float32), (512, 512))
        txy = (uv - lo) * k
        xi = np.clip(txy[:, 0].astype(int), 0, 511)
        yi = np.clip(txy[:, 1].astype(int), 0, 511)
        front = np.where(zc[yi, xi], zb[yi, xi], -np.inf)
        occl = np.clip(1.0 - (front - np.abs(p[:, 0]) - 0.002) / 0.004, 0, 1)
        # bare hud (ikke har / bakgrunn)
        ch = self.T[CHEEK_MP[0] if s_vis < 0 else CHEEK_MP[1]].copy()
        cheek_uv = pr.to_photo(np.array([ch[1]]), np.array([ch[2]]))[0]
        skin = pr.skin_mask(cheek_uv)
        sk = render3d.sample(skin[..., None], uv[:, 0], uv[:, 1])[:, 0]
        c = facing * occl * sk
        if self.template_img is not None:
            # malens alfa = har/bryn/skjegg: ikke hent derfra
            ta = np.asarray(self.template_img.convert("RGBA").resize((W, H)), np.float32)[..., 3] / 255.0
            if ta.min() < 0.98:
                c *= 1 - ta[sel]
        out = np.zeros((H, W, 3), np.float32)
        cover = np.zeros((H, W), np.float32)
        out[sel] = cols
        cover[sel] = c
        return out, cover


def prepare(template_tex_path, template_img: Image.Image, photo_lm, s: OwnHeadSettings | None = None,
            side_img: Image.Image | None = None, side_pts=None) -> OwnFit | None:
    """Lager OwnFit for basismodellen (None hvis den ikke ligger i en face-mappe med face.fpk)."""
    from fmdl import fpk_read
    import facecore
    s = s or OwnHeadSettings()
    pdir = facecore.template_player_dir(template_tex_path)
    if pdir is None or not (pdir / "#Win" / "face.fpk").exists():
        return None
    fpk = pdir / "#Win" / "face.fpk"
    fm = Fmdl(fpk_read(fpk, "face_high.fmdl"))
    mlm = dense.cached_model_landmarks(fpk, fm, template_img, template_tex_path)
    if mlm is None:
        return None
    return OwnFit(fm, mlm, np.asarray(photo_lm, float), s, side_img, side_pts, template_img)


def preview_render(fit: OwnFit, texture: Image.Image, size=440, photos=None) -> Image.Image:
    """Det nye hodet forfra, skratt og rett fra siden (med lys)."""
    from PIL import ImageDraw
    fm = fit.fm
    T = np.asarray(texture.convert("RGB"), np.float32) / 255.0
    th, tw = T.shape[:2]
    views = (0, 40, 90)
    cw = size * 3 // 4
    out = Image.new("RGB", (cw * len(views), size), (45, 45, 45))
    P0, UV, F, ids = shape.skin_geometry(fm)
    P = P0 + fit.field(P0)
    n = shape.vertex_normals(P, F, ids)
    c = np.array([0.0, P[:, 1].mean(), P[:, 2].mean()])
    sc = size * 0.92 / (P[:, 1].max() - P[:, 1].min())
    for i, yaw in enumerate(views):
        a = np.radians(-yaw if (fit.profile is None or fit.profile.sign > 0) else yaw)
        R = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
        Q = (P - c) @ R.T
        nn = n @ R.T
        light = np.clip(0.55 + 0.45 * (nn @ np.array([0.3, 0.4, 0.86])), 0.3, 1.1)
        xy = np.stack([Q[:, 0] * sc + cw / 2, size / 2 - Q[:, 1] * sc], 1)
        att, _, cov = render3d.rasterize(xy, Q[:, 2], F, np.column_stack([UV, light]).astype(np.float32),
                                         (cw, size))
        col = render3d.sample(T, att[..., 0] * (tw - 1), att[..., 1] * (th - 1)) * att[..., 2:3]
        img = np.where(cov[..., None], np.clip(col, 0, 1), 45 / 255)
        out.paste(Image.fromarray((img * 255).astype(np.uint8)), (i * cw, 0))
    d = ImageDraw.Draw(out)
    for i, txt in enumerate(("Forfra", "Skratt", "Fra siden")):
        d.text((i * cw + 8, 6), txt, fill="white")
    d.text((8, size - 16), "Eget hode - formen kommer fra bildene dine", fill="white")
    return out


# ---------------------------------------------------------------------------
# Automatisk kontroll: stemmer teksturen med hodet?
CHECK_GROUPS = {
    "oyne": [33, 133, 159, 145, 362, 263, 386, 374, 160, 144, 385, 380],
    "oyenbryn": [70, 63, 105, 66, 107, 336, 296, 334, 293, 300],
    "nese": [1, 4, 5, 195, 197, 98, 327, 64, 294, 2],
    "munn": [61, 291, 0, 17, 13, 14, 37, 267, 84, 314],
}


def _render_front_textured(fit: "OwnFit", texture: Image.Image, size=900):
    """Det nye hodet rett forfra med ferdig tekstur (lys gra i oyehullene, som dense)."""
    T = np.asarray(texture.convert("RGB"), np.float32) / 255.0
    th, tw = T.shape[:2]
    P0, UV, F, ids = shape.skin_geometry(fit.fm)
    P = P0 + fit.field(P0)
    main = fit.fm.positions(fit.fm.meshes[shape.face_mesh(fit.fm)])
    main = main + fit.field(main)
    c = main.mean(0)
    sc = size * 0.8 / (main[:, 1].max() - main[:, 1].min())

    def proj(p):
        return np.stack([(p[:, 0] - c[0]) * sc + size / 2, size / 2 - (p[:, 1] - c[1]) * sc], 1)
    att, _, cov = render3d.rasterize(proj(P), P[:, 2], F, UV.astype(np.float32), (size, size))
    col = render3d.sample(T, att[..., 0] * (tw - 1), att[..., 1] * (th - 1))
    img = np.where(cov[..., None], col, 0.75)
    return Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8)), proj, sc


def check_texture(fit: "OwnFit", texture: Image.Image):
    """Kjorer MediaPipe pa det ferdige 3D-hodet og maler hvor langt oyne, nese, munn
    osv. i teksturen ligger fra der de er i formen. Returnerer
    ({gruppe: mm}, avvik per punkt i modellkoordinater {mp-indeks: (dx, dy)}) eller (None, None)."""
    import autopoints
    img, proj, sc = _render_front_textured(fit, texture)
    det = autopoints._mesh(img)
    if det is None:
        return None, None
    lm1 = fit.L + fit.field(fit.L)            # punktene pa det nye hodet
    exp_px = proj(lm1)
    delta = {}
    for k, i in enumerate(fit.valid):
        if i in dense.UNSTABLE or i >= len(det):
            continue
        d = det[i, :2] - exp_px[k]
        delta[int(i)] = (d[0] / sc, -d[1] / sc)  # meter, modellens x/y
    res = {}
    for g, idx in CHECK_GROUPS.items():
        v = [np.hypot(*delta[i]) for i in idx if i in delta]
        if v:
            res[g] = float(np.median(v) * 1000)
    return res, delta


def auto_correct(fit: "OwnFit", photo: Image.Image, tex_size, make_face, hairline_px=None,
                 rounds=2, log=print):
    """Lager teksturen, sjekker den med MediaPipe pa 3D-hodet, og flytter
    fotoprojeksjonen til oyne/nese/munn treffer formen. make_face(projected) -> tekstur.
    Returnerer (tekstur, projected, rapport)."""
    sc, R, _t = fit.photo_to_model
    projected = fit.project_texture(photo, tex_size, hairline_px=hairline_px)
    face = make_face(projected)
    rep, delta = check_texture(fit, face)
    first = rep
    for r in range(rounds):
        if not delta:
            break
        log("  Kontroll %d: " % (r + 1) + ", ".join(f"{g} {v:.1f} mm" for g, v in rep.items()))
        if max(rep.values()) < 0.6:
            break
        Q_prev = fit.Q.copy()
        step = np.zeros_like(fit.Q)
        for k, i in enumerate(fit.valid):
            if int(i) in delta:
                dx, dy = delta[int(i)]
                step[k, :2] = (R.T @ np.array([dx, dy])) / sc * [1, -1]
        better = False
        for gain in (0.8, 0.4):          # prov halvt steg hvis helt steg ikke hjalp
            fit.Q = Q_prev + gain * step
            new_proj = fit.project_texture(photo, tex_size, hairline_px=hairline_px)
            new_face = make_face(new_proj)
            new_rep, new_delta = check_texture(fit, new_face)
            if new_rep is not None and np.mean(list(new_rep.values())) < np.mean(list(rep.values())) - 0.05:
                face, projected, rep, delta = new_face, new_proj, new_rep, new_delta
                better = True
                break
        if not better:
            fit.Q = Q_prev       # ble ikke bedre: behold forrige
            break
    report = {"for": first, "etter": rep}
    return face, projected, report


def report_text(report) -> str:
    if not report or not report.get("etter"):
        return "Kontroll: fant ikke ansiktet pa 3D-hodet (kunne ikke sjekke)."
    lines = []
    for g, v in report["etter"].items():
        before = (report.get("for") or {}).get(g)
        mark = "OK" if v < 1.5 else ("litt av" if v < 3 else "SJEKK")
        b = f" (for: {before:.1f})" if before is not None and abs(before - v) > 0.05 else ""
        lines.append(f"{g}: {v:.1f} mm{b}  {mark}")
    return "Kontroll av tekstur mot hodeform (MediaPipe pa ferdig 3D-hode):\n" + "\n".join(lines)


# ---------------------------------------------------------------------------
# Ren tekstur: glatt landemerke-warp direkte i UV-kartet
def _tps_fit(src: np.ndarray, dst: np.ndarray, lam=1e-4):
    """Thin plate spline src -> dst (2D). Returnerer funksjon for nye punkter."""
    n = len(src)
    d = np.linalg.norm(src[:, None] - src[None], axis=2)
    K = np.where(d > 0, d * d * np.log(d + 1e-12), 0.0)
    P = np.hstack([np.ones((n, 1)), src])
    A = np.zeros((n + 3, n + 3))
    A[:n, :n] = K + lam * np.eye(n)
    A[:n, n:] = P
    A[n:, :n] = P.T
    b = np.zeros((n + 3, 2))
    b[:n] = dst
    sol = np.linalg.solve(A, b)
    w, a = sol[:n], sol[n:]

    def f(q, chunk=65536):
        out = np.empty((len(q), 2))
        for s in range(0, len(q), chunk):
            qq = q[s:s + chunk]
            r = np.linalg.norm(qq[:, None] - src[None], axis=2)
            U = np.where(r > 0, r * r * np.log(r + 1e-12), 0.0)
            out[s:s + chunk] = U @ w + a[0] + qq @ a[1:]
        return out
    return f


def landmark_uvs(fm: Fmdl, pts3d: np.ndarray) -> np.ndarray:
    """UV for 3D-punkter som ligger pa huden (naermeste punkt pa naermeste trekant)."""
    P, UV, F, _ = shape.skin_geometry(fm)
    cen = P[F].mean(1)
    out = np.full((len(pts3d), 2), np.nan)
    for k, p in enumerate(pts3d):
        if np.isnan(p[0]):
            continue
        cand = np.argsort(((cen - p) ** 2).sum(1))[:12]
        best, buv = 1e9, None
        for f in cand:
            a, b, c = P[F[f]]
            v0, v1, v2 = b - a, c - a, p - a
            d00, d01, d11 = v0 @ v0, v0 @ v1, v1 @ v1
            d20, d21 = v2 @ v0, v2 @ v1
            den = d00 * d11 - d01 * d01
            if abs(den) < 1e-20:
                continue
            v = (d11 * d20 - d01 * d21) / den
            w = (d00 * d21 - d01 * d20) / den
            u = 1 - v - w
            bc = np.clip([u, v, w], 0, 1)
            bc /= bc.sum()
            q = bc @ P[F[f]]
            dist = np.linalg.norm(q - p)
            if dist < best:
                best, buv = dist, bc @ UV[F[f]]
        out[k] = buv
    return out


def balance_light(photo: Image.Image, photo_lm: np.ndarray, amount=0.8) -> Image.Image:
    """Jevner ut lyset venstre/hoyre i ansiktet (speiler lavfrekvent lysstyrke om
    ansiktets midtlinje) og demper harde skygger litt. Detaljene beholdes."""
    a = np.asarray(photo.convert("RGB"), np.float32) / 255.0
    H, W = a.shape[:2]
    mid = photo_lm[MIDLINE_MP, :2]
    cx = float(np.median(mid[:, 0]))
    face_w = float(np.ptp(np.asarray(photo_lm)[list(dense.FACE_OVAL), 0]))
    lum = a.mean(-1)
    f = 400.0 / max(W, H)
    small = Image.fromarray((np.clip(lum, 0, 1) * 255).astype(np.uint8)).resize((int(W * f), int(H * f)), Image.BILINEAR)
    small = small.filter(ImageFilter.GaussianBlur(float(max(2.0, face_w * f * 0.08))))
    lp = np.asarray(small.resize((W, H), Image.BILINEAR), np.float32) / 255.0 + 1e-3
    xs = np.clip((2 * cx - np.arange(W)).astype(int), 0, W - 1)
    lpm = lp[:, xs]
    target = np.sqrt(lp * lpm)
    gain = np.clip(target / lp, 0.75, 1.35) ** amount
    out = np.clip(a * gain[..., None], 0, 1)
    return Image.fromarray((out * 255 + 0.5).astype(np.uint8))


def _clean_front(self, photo: Image.Image, tex_size, hairline_px=None):
    """Fotoet forfra lagt i UV med en glatt warp gjennom 478 punkter:
    ingen revner, bolger eller hull ved nese, oyne og munn."""
    W, H = tex_size
    if getattr(self, "L_uv", None) is None:
        self.L_uv = landmark_uvs(self.fm, self.L)
    ok = ~np.isnan(self.L_uv[:, 0])
    ok &= np.array([i not in dense.IRIS for i in self.valid])
    uv = self.L_uv[ok] * [W - 1, H - 1]
    q = self.Q[ok, :2]
    # slar sammen nesten like UV-punkter (TPS taler ikke duplikater)
    uv, q = _dedupe(uv / W, q, 0.002)
    uv *= W
    f = _tps_fit(uv / W, q, lam=2e-5)
    ph = balance_light(photo, self.photo_full)
    region = self._face_region(photo.size, hairline_px)
    # bare piksler som er hud (dekket av hudmeshen) i UV
    P0, UVm, F, _ = shape.skin_geometry(self.fm)
    _, _, cov = render3d.rasterize(UVm * [W - 1, H - 1], np.zeros(len(UVm)), F,
                                   np.zeros((len(UVm), 1), np.float32), (W, H))
    # warp bare et utsnitt rundt ansiktet (raskere)
    lo = np.maximum(uv.min(0) - 0.12 * W, 0).astype(int)
    hi = np.minimum(uv.max(0) + 0.12 * W, [W - 1, H - 1]).astype(int)
    ys, xs = np.mgrid[lo[1]:hi[1] + 1, lo[0]:hi[0] + 1]
    # TPS regnes i et grovt rutenett (hver 8. piksel) og interpoleres - glatt uansett, mye raskere
    step = 8
    gy = np.arange(lo[1], hi[1] + step, step)
    gx = np.arange(lo[0], hi[0] + step, step)
    GX, GY = np.meshgrid(gx, gy)
    gq = f(np.column_stack([GX.ravel(), GY.ravel()]).astype(np.float64) / W).reshape(len(gy), len(gx), 2)
    pq = render3d.sample(gq.astype(np.float32), ((xs - lo[0]) / step).ravel(), ((ys - lo[1]) / step).ravel())
    pa = np.asarray(ph, np.float32) / 255.0
    cols = render3d.sample(pa, pq[:, 0], pq[:, 1])
    reg = render3d.sample(region[..., None], pq[:, 0], pq[:, 1])[:, 0]
    out = np.zeros((H, W, 3), np.float32)
    cover = np.zeros((H, W), np.float32)
    out[ys.ravel(), xs.ravel()] = cols
    cover[ys.ravel(), xs.ravel()] = reg
    cover *= cov
    return out, cover


def _front_facing_uv(self, tex_size):
    W, H = tex_size
    P0, UV, F, ids = shape.skin_geometry(self.fm)
    P1 = P0 + self.field(P0)
    n = shape.vertex_normals(P1, F, ids)
    att, _, cov = render3d.rasterize(UV * [W - 1, H - 1], P1[:, 2], F, n[:, 2:3].astype(np.float32), (W, H))
    fac = _smoothstep((att[..., 0] - 0.3) / 0.35)
    if not (self.s.side_texture and self.profile is not None):
        fac = np.maximum(fac, 0.6)          # uten profil: bruk fotoet forfra likevel
    return np.where(cov, fac, 1.0).astype(np.float32)


OwnFit._clean_front = _clean_front
OwnFit._front_facing_uv = _front_facing_uv


def shape_report(fit: "OwnFit") -> str:
    """Kort tekst om formkontrollen (hvor glatt formen ble, og hvor godt den treffer punktene)."""
    if not getattr(fit, "shape_log", None):
        return ""
    smooth, fs, err = fit.shape_log[-1]
    mark = "OK" if fs < 0.012 else "SJEKK"
    return (f"Formkontroll: {len(fit.shape_log)} forsok, valgt glatthet {smooth:g}, "
            f"knekte trekanter {fs * 100:.1f} %, avvik fra punktene {err * 1000:.1f} mm  {mark}")
