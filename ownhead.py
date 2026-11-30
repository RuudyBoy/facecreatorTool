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
# oyeeplene, tennene og munnhulen kommer fra spillets felles modell og flyttes ikke av
# face_high - derfor ma oyne og munnlinje bli der basisen har dem (ellers stikker
# tenner/svart munnhule ut og oynene "bommer" i spillet). Formen rundt beholdes.
LEFT_EYE_MP = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246, *range(468, 473)]
RIGHT_EYE_MP = [263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466, *range(473, 478)]
INNER_LIP_MP = [78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308, 324, 318, 402, 317, 14, 87, 178, 88, 95]
OUTER_LIP_MP = [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 375, 321, 405, 314, 17, 84, 181, 91, 146]
# nesa (rygg, tupp, vinger) - langt fra tenner og oyeepler, sa den kan fa full form
NOSE_MP = [1, 2, 4, 5, 6, 19, 44, 45, 48, 64, 94, 97, 98, 115, 122, 125, 141, 168, 195, 196, 197,
           218, 219, 220, 235, 237, 238, 239, 240, 241, 242, 248, 250, 274, 275, 278, 279, 294, 326,
           327, 328, 344, 351, 354, 370, 412, 417, 419, 420, 437, 438, 439, 440, 455, 456, 457, 458,
           459, 460, 461, 462]
LIP_PAIRS_MP = [(80, 88), (81, 178), (82, 87), (13, 14), (312, 317), (311, 402), (310, 318), (191, 95), (415, 324)]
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
    shape_amount: float = 0.4    # 0 = behold basisens hode (bare ny tekstur), 1 = full form fra bildene
    nose_amount: float = 1.0     # nesa (fra profilbildet) - egen styrke
    outer_amount: float | None = None  # kjeve/kinn/panne; None = 1.5 x shape_amount (maks 1)
    depth_3d: float = 1.0        # dybde fra 3D-ansiktsmodellen (3DDFA_V2); 0 = bare MediaPipe
    mica: bool = True            # personlig hodeform fra MICA (FLAME) i stedet for 3DDFA, hvis vektene finnes
    enhance: bool = True         # sma/uskarpe bilder gjores skarpere med AI (Real-ESRGAN) for teksturen
    photo_hairline: bool = True  # harfestet fra fotoet males pa huden (lokker i panna tas ikke med)
    width_follow: float | None = 0.9  # hvor mye bredden pa kinn/kjeve folger bildet (None = som formen)
    width_scale: float = 1.0     # >1 = bredere/tykkere kinn og kjeve (oyne og munn star fast)
    length_scale: float = 1.0    # <1 = kortere ansikt (haka opp / panna ned; oyne og munn star fast)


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


def _mirror_average(P0: np.ndarray, D: np.ndarray, tol: float = 0.012) -> np.ndarray:
    """Gjor hele hodeformen symmetrisk: flyttingen av hvert punkt blir snittet av
    punktet og speilpunktet (x speilet). Gjelder ogsa orer, kinn og kjeve, som ellers
    kan bli ulike nar fotoet er tatt litt skjevt eller lyset faller ulikt."""
    mir = P0 * [-1, 1, 1]
    dist, I = _knn(P0, mir, 4)
    w = 1.0 / (dist + 1e-4)
    Dm = (D[I] * w[..., None]).sum(1) / w.sum(1)[:, None] * [-1, 1, 1]   # forskyvning i speilpunktet
    ok = dist[:, 0] < tol
    out = D.copy()
    out[ok] = 0.5 * (D[ok] + Dm[ok])
    return out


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
        vs, ys = np.array(vs), np.array(ys)
        use = np.ones(len(vs), bool)
        self.dropped = []
        for _ in range(2):   # robust: et profilpunkt som bommer grovt, tas ut automatisk
            A = np.column_stack([vs[use], np.ones(use.sum())])
            (a, b), *_ = np.linalg.lstsq(A, ys[use], rcond=None)
            res = np.abs(a * vs + b - ys)
            worst = int(np.argmax(np.where(use, res, -1)))
            if res[worst] > 0.005 and use.sum() > 3:
                use[worst] = False
                self.dropped.append(list(PROFILE_TO_MP)[worst])
            else:
                break
        A = np.column_stack([vs[use], np.ones(use.sum())])
        (a, b), *_ = np.linalg.lstsq(A, ys[use], rcond=None)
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
def frontalize(lm: np.ndarray, max_deg=25.0):
    """Roterer MediaPipe-punktene om loddrett akse slik at ansiktet ser rett fram.
    Vinkelen males pa ytre oyekroker og kinnkanter (gjennomsnitt). Returnerer (punkter, grader)."""
    P = np.asarray(lm, float).copy()
    if len(P) < 455 or P.shape[1] < 3:
        return P, 0.0
    v1, v2 = P[263] - P[33], P[454] - P[234]
    yaw = 0.5 * (np.arctan2(v1[2], v1[0]) + np.arctan2(v2[2], v2[0]))
    yaw = float(np.clip(yaw, -np.radians(max_deg), np.radians(max_deg)))
    if abs(yaw) < np.radians(1.0):
        return P, float(np.degrees(yaw))
    c = P[[33, 263, 234, 454, 1, 152]].mean(0)
    x, z = P[:, 0] - c[0], P[:, 2] - c[2]
    cs, sn = np.cos(yaw), np.sin(yaw)
    P[:, 0] = c[0] + cs * x + sn * z
    P[:, 2] = c[2] - sn * x + cs * z
    return P, float(np.degrees(yaw))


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

        # 0) hodet litt vridd i bildet (yaw): roter punktene rett forfra for formen
        #    (teksturen bruker fortsatt de ekte punktene i bildet)
        shape_lm, self.yaw_deg = frontalize(photo_lm)
        # 1) ditt ansikt i modellens koordinater (alle 478 punkter)
        q2 = shape_lm[:, :2] * [1, -1]
        sc, R, t = dense._similarity(q2[self.valid][stable], L[stable, :2])
        self.photo_to_model = (sc, R, t)
        T = np.zeros((len(photo_lm), 3))
        T[:, :2] = (sc * (R @ q2.T)).T + t
        T[:, 2] = -shape_lm[:, 2] * sc * s.depth_scale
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
        disp = self._anchor_game_parts(disp)
        disp = shape.clamp_disp(disp, s.max_mm / 1000.0)
        # hvor mye form som hentes fra bildene; nesa far alltid full form (den er
        # det man kjenner igjen fra siden, og ligger trygt unna tenner/oyeepler)
        amt = self._region_amount(L, s)
        # uten profilbilde: nesa folger samme styrke (basisens vanlige profil beholdes)
        if s.shape_amount > 0 and self.profile is not None:
            nose = np.array([i in set(NOSE_MP) for i in self.valid])
            if nose.any():
                d = np.linalg.norm(L[:, None, :] - L[nose][None, :, :], axis=2).min(1)
                f = np.exp(-(d / 0.008) ** 2)            # myk overgang til kinn/overleppe
                lips = np.array([i in set(INNER_LIP_MP) | set(OUTER_LIP_MP) for i in self.valid])
                f[lips] = 0.0
                amt = amt + np.clip(s.nose_amount - amt, 0, None) * f
        # bredden (x) av kinn/kjeve/tinninger folger bildet nesten helt: den henger ikke
        # sammen med oyeepler/tenner, og er det man ser forst forfra
        ampx = amt
        if s.width_follow is not None and s.shape_amount > 0:
            far = getattr(self, "region_far", np.ones(len(L)))
            ampx = np.maximum(amt, s.width_follow * far)
        disp = disp * amt[:, None]
        disp[:, 0] = disp[:, 0] / np.maximum(amt, 1e-6) * ampx
        disp = disp + self._manual_scale(L, s)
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
        if s.symmetric:
            D = _mirror_average(P0, D)
        self.field = SkinField(P0, D)
        self.L, self.Q = L, Q
        self.photo_full = photo_lm

    # ---- dybde fra profilen ----
    def _profile_correction(self, T):
        pr = self.profile
        mid = np.array(MIDLINE_MP)
        zp = pr.z_at(T[mid, 1])
        ok = ~np.isnan(zp)
        corr = np.clip(zp[ok] - T[mid[ok], 2], -0.018, 0.018)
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
        # Helningen males bare pa panne og nese (der MediaPipe-dybden er palitelig).
        # Tidligere ble hele kurven brukt, og da ble en kraftig/tilbaketrukket hake
        # tolket som helning og fjernet (haka ble ca. 15 mm feil).
        if len(corr) >= 4:
            A = np.column_stack([y, np.ones_like(y)])
            upper = y >= T[4, 1] - 0.003
            if upper.sum() < 4:
                upper = np.ones_like(y, bool)
            coef, *_ = np.linalg.lstsq(A[upper], corr[upper], rcond=None)
            coef[0] = np.clip(coef[0], -0.5, 0.5)
            pr.trend = (float(coef[0]), float(coef[1]))
            corr = np.clip(corr - A @ coef, -0.016, 0.016)
        self.profile_corr = (y, corr)
        dz = np.interp(T[:, 1], y, corr, left=corr[0], right=corr[-1])
        return dz * np.exp(-(T[:, 0] / 0.02) ** 2)

    def _region_amount(self, L, s):
        """Formstyrke per punkt: lav (shape_amount) rundt oyne og munn, der spillets
        oyeepler og tenner sitter fast; hoy (outer_amount) for kjeve, kinn, panne og
        ansiktslengde, som ikke henger sammen med noe i spillet. Myk overgang."""
        lo = float(np.clip(s.shape_amount, 0.0, 1.0))
        hi = float(np.clip(s.outer_amount if s.outer_amount is not None else min(1.0, 1.5 * lo), lo, 1.0))
        if lo <= 0:
            return np.zeros(len(L))
        pos = {i: k for k, i in enumerate(self.valid)}
        far = np.ones(len(L))
        for grp, r0, r1, xs in ((LEFT_EYE_MP, 0.013, 0.028, 1.0), (RIGHT_EYE_MP, 0.013, 0.028, 1.0),
                                (INNER_LIP_MP + OUTER_LIP_MP, 0.016, 0.034, 0.75)):
            ks = [pos[i] for i in grp if i in pos]
            if len(ks) < 4:
                continue
            c = L[ks].mean(0)
            d = np.sqrt(((L[:, 0] - c[0]) * xs) ** 2 + (L[:, 1] - c[1]) ** 2)
            far = np.minimum(far, _smoothstep((d - r0) / (r1 - r0)))
        self.region_far = far
        return lo + (hi - lo) * far

    def _manual_scale(self, L, s):
        """Bredde/lengde for hand: flytter kjeve, kinn, hake og panne, ikke oyne og munn."""
        w, l = float(s.width_scale), float(s.length_scale)
        extra = np.zeros_like(L)
        if abs(w - 1) < 1e-3 and abs(l - 1) < 1e-3:
            return extra
        pos = {i: k for k, i in enumerate(self.valid)}
        far = getattr(self, "region_far", np.ones(len(L)))
        def mean(grp):
            ks = [pos[i] for i in grp if i in pos]
            return L[ks].mean(0) if ks else None
        eyes = [m for m in (mean(LEFT_EYE_MP), mean(RIGHT_EYE_MP)) if m is not None]
        cx = float(np.mean([e[0] for e in eyes])) if eyes else float(L[:, 0].mean())
        # bredde: mest i kinn/kjeve, mindre i tinningene
        extra[:, 0] = (L[:, 0] - cx) * (w - 1) * far
        mouth = mean(INNER_LIP_MP + OUTER_LIP_MP)
        brow = mean(BROW_MP)
        if mouth is not None:
            below = L[:, 1] < mouth[1]
            extra[below, 1] += (L[below, 1] - mouth[1]) * (l - 1)
        if brow is not None:
            above = L[:, 1] > brow[1]
            extra[above, 1] += (L[above, 1] - brow[1]) * (l - 1)
        return extra

    def _anchor_game_parts(self, disp):
        """Holder oyne og munnlinje der spillets oyeepler og tenner sitter."""
        pos = {i: k for k, i in enumerate(self.valid)}
        disp = disp.copy()
        # oyne: hele flyttingen (ogsa dybde) tas bort - oyeeplet star fast
        # munn: bare opp/ned/sideveis; dybden folger profilen din
        for grp, axes in ((LEFT_EYE_MP, [0, 1, 2]), (RIGHT_EYE_MP, [0, 1, 2]),
                          (INNER_LIP_MP, [0, 1]), (OUTER_LIP_MP, [0, 1])):
            ks = [pos[i] for i in grp if i in pos]
            if len(ks) < 4:
                continue
            m = disp[ks].mean(0)
            for ax in axes:
                disp[ks, ax] -= m[ax]
        # munnen lukket: over- og underleppe flyttes likt
        for a, b in LIP_PAIRS_MP:
            if a in pos and b in pos:
                avg = 0.5 * (disp[pos[a]] + disp[pos[b]])
                disp[pos[a]] = disp[pos[b]] = avg
        return disp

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
        # harfestet finnes med hudmodellen (mer palitelig enn kontrast-sok)
        try:
            hl = skin_hairline(photo, self.photo_full)
            # to uavhengige metoder: bruk den laveste (minst fare for a fa har inn pa huden)
            if hairline_px is None or hl[1] > hairline_px[1]:
                hairline_px = hl
            self.hairline_px = hairline_px
        except Exception:  # noqa: BLE001
            pass
        out, cov = self._project_raw(photo, tex_size, template_pts, hairline_px)
        try:
            out, cov = self._skin_gate(out, cov, photo, tex_size)
        except Exception:  # noqa: BLE001
            import traceback
            traceback.print_exc()
            return out, cov
        if getattr(self.s, "photo_hairline", False):
            try:
                out, cov = _paint_hairline(self, out, cov, photo, tex_size, template_pts)
            except Exception:  # noqa: BLE001
                import traceback
                traceback.print_exc()
        return out, cov

    def _project_raw(self, photo: Image.Image, tex_size, template_pts=None, hairline_px=None):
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
        return out.astype(np.float32), np.clip(wf + ws / 0.6, 0, 1).astype(np.float32)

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
            side_img: Image.Image | None = None, side_pts=None, front_img: Image.Image | None = None,
            extra_imgs=None, log=print) -> OwnFit | None:
    """Lager OwnFit for basismodellen (None hvis den ikke ligger i en face-mappe med face.fpk)."""
    from fmdl import fpk_read
    import facecore
    s = s or OwnHeadSettings()
    if front_img is not None and s.depth_3d > 0:
        try:
            import face3d
            photo_lm = face3d.improve_depth(front_img, photo_lm, s.depth_3d, width=0.6 * s.depth_3d,
                                            log=log, extra_photos=extra_imgs, use_mica=s.mica)
        except Exception as e:  # noqa: BLE001
            print("3D-modellen feilet, bruker vanlig dybde:", e)
    pdir = facecore.template_player_dir(template_tex_path)
    if pdir is None or not (pdir / "#Win" / "face.fpk").exists():
        return None
    fpk = pdir / "#Win" / "face.fpk"
    fm = Fmdl(fpk_read(fpk, "face_high.fmdl"))
    mlm = dense.cached_model_landmarks(fpk, fm, template_img, template_tex_path)
    if mlm is None:
        return None
    return OwnFit(fm, mlm, np.asarray(photo_lm, float), s, side_img, side_pts, template_img)


def preview_render(fit: OwnFit, texture: Image.Image, size=440, photos=None, hair=None, hair_rgb=None) -> Image.Image:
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
        att, zsk, cov = render3d.rasterize(xy, Q[:, 2], F, np.column_stack([UV, light]).astype(np.float32),
                                         (cw, size))
        col = render3d.sample(T, att[..., 0] * (tw - 1), att[..., 1] * (th - 1)) * att[..., 2:3]
        img = np.where(cov[..., None], np.clip(col, 0, 1), 45 / 255)
        if hair is not None and hair[0] is not None and hair[1]:
            img = _draw_hair(img, cov, zsk, hair, hair_rgb, c, R, sc, cw, size)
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



# ---------------------------------------------------------------------------
# Hudmodell: bare HUD fra bildene havner pa huden (ikke har, bakgrunn, lys/skygge-flekker)
SKIN_SAMPLE_MP = [50, 280, 205, 425, 101, 330, 36, 266, 151, 9, 108, 337, 118, 347, 187, 411]
# indre ansikt som alltid beholdes (bryn, oyne, nese, munn er ikke "hudfarget", men skal med)
INNER_MP = [70, 63, 105, 66, 107, 336, 296, 334, 293, 300, 46, 276, 124, 353, 143, 372, 116, 345,
            207, 427, 212, 432, 202, 422, 210, 430, 18, 200, 199, 175]


def _ycc(rgb):
    return rgb @ np.array([[0.299, 0.587, 0.114], [-0.168736, -0.331264, 0.5], [0.5, -0.418688, -0.081312]]).T


class SkinModel:
    """Hudfarge malt i fotoet (kinn, panne, nese) som en gaussisk modell i YCbCr."""

    def __init__(self, photo: Image.Image, lm: np.ndarray):
        a = np.asarray(photo.convert("RGB"), np.float32) / 255.0
        H, W = a.shape[:2]
        fw = float(np.ptp(lm[[234, 454], 0]))
        r = max(3, int(fw * 0.025))
        px = []
        for i in SKIN_SAMPLE_MP:
            x, y = int(lm[i, 0]), int(lm[i, 1])
            if r <= x < W - r and r <= y < H - r:
                px.append(a[y - r:y + r, x - r:x + r].reshape(-1, 3))
        px = _ycc(np.vstack(px))
        # robust: kast de 10 % mest avvikende (fregner, skygge, glans)
        med = np.median(px, 0)
        d = np.abs(px - med).sum(1)
        px = px[d < np.quantile(d, 0.9)]
        self.c_mean = px[:, 1:].mean(0)
        self.c_cov = np.cov(px[:, 1:].T) + np.eye(2) * 2e-5
        self.c_inv = np.linalg.inv(self.c_cov)
        self.y_mean, self.y_std = float(px[:, 0].mean()), float(px[:, 0].std() + 0.02)

    def likelihood(self, rgb: np.ndarray) -> np.ndarray:
        """0..1 per piksel: hvor sannsynlig er det at dette er hud."""
        y = _ycc(rgb.reshape(-1, 3))
        dc = y[:, 1:] - self.c_mean
        m2 = np.einsum("ni,ij,nj->n", dc, self.c_inv, dc)
        pc = _smoothstep(1 - (np.sqrt(m2) - 3.0) / 2.5)
        # for lyst (blondt/hvitt har, overeksponert) eller for morkt (morkt har, skygge)
        zy = (y[:, 0] - self.y_mean) / self.y_std
        py = _smoothstep(1 - (zy - 2.2) / 1.5) * _smoothstep(1 - (-zy - 3.0) / 1.5)
        return (pc * py).reshape(rgb.shape[:-1])


def _skin_gate(self, out, cov, photo, tex_size):
    """Fjerner alt som ikke er hud (har, vegg, harde lysflekker) fra kantene av fotoomradet
    - der tar malen (farget til din hudfarge) over. Bryn/oyne/munn i midten beholdes."""
    W, H = tex_size
    self.skin_model = SkinModel(photo, self.photo_full)
    like = self.skin_model.likelihood(out)
    # beskyttet indre ansikt i UV (polygon gjennom INNER_MP-punktene)
    if getattr(self, "L_uv", None) is None:
        self.L_uv = landmark_uvs(self.fm, self.L)
    pos = {int(i): k for k, i in enumerate(self.valid)}
    poly = [self.L_uv[pos[i]] * [W - 1, H - 1] for i in INNER_MP if i in pos and not np.isnan(self.L_uv[pos[i], 0])]
    from PIL import ImageDraw
    inner = Image.new("L", (W, H), 0)
    if len(poly) >= 3:
        pts = np.array(poly)
        c = pts.mean(0)
        ang = np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0])
        pts = pts[np.argsort(ang)]
        ImageDraw.Draw(inner).polygon([tuple(p) for p in pts], fill=255)
        inner = inner.filter(ImageFilter.GaussianBlur(W / 200))
    inner = np.asarray(inner, np.float32) / 255.0
    # inne i ansiktet beskyttes bare oyne/bryn/nese/munn; harlokker i panna (lav
    # hudsannsynlighet) slippes ut og erstattes av hud
    feat = _feature_mask(self, W, H, r_scale=1.6)
    lock = inner * (1 - feat) * (1 - like)
    above = _above_brows_mask(self, W, H)
    # morke harlokker: mye morkere enn huden rundt i panna (hudmodellen tar ikke alltid
    # brunt har som ikke-hud)
    try:
        a = np.clip(np.asarray(out, np.float32), 0, 1)
        lum = a @ np.array([0.299, 0.587, 0.114], np.float32)
        sm = lambda x: np.asarray(Image.fromarray(x.astype(np.float32), "F").resize((256, 256), Image.BILINEAR), np.float32)
        up = lambda x: np.asarray(Image.fromarray(x.astype(np.float32), "F").resize((W, H), Image.BILINEAR), np.float32)
        ws = sm(inner * like * (1 - feat) + 1e-4)
        loc = up(_gblur_np(sm(lum) * ws, 12) / np.maximum(_gblur_np(ws, 12), 1e-4))
        dark = _smoothstep((0.85 - lum / np.maximum(loc, 1e-3)) / 0.08)
        dark = up(_gblur_np(np.minimum(sm(dark) * 1.6, 1), 1.5))      # litt storre, myk kant
        lock = np.maximum(lock, dark * (1 - feat) * above)
        self.last_lock = lock
    except Exception:  # noqa: BLE001
        pass
    inner = np.clip(inner - lock * above, 0, 1)
    gate = np.maximum(inner, like * (1 - lock * above))
    # myk kant og ingen enkeltpiksel-stoy
    g = Image.fromarray((gate * 255).astype(np.uint8), "L").resize((512, 512), Image.BILINEAR)
    g = g.filter(ImageFilter.MinFilter(3)).filter(ImageFilter.GaussianBlur(2)).resize((W, H), Image.BILINEAR)
    gate = np.minimum(gate, np.asarray(g, np.float32) / 255.0 + inner)
    self.last_gate = gate
    try:
        out = _calm_skin(self, out, W, H)
        out = _even_light(self, out, cov * np.clip(gate, 0, 1), W, H)
    except Exception:  # noqa: BLE001
        pass
    try:
        out = _mirror_far_side(self, out, W, H)
    except Exception:  # noqa: BLE001
        pass
    return out, (cov * np.clip(gate, 0, 1)).astype(np.float32)


def _paint_hairline(self, out, cov, photo, tex_size, template_pts=None):
    """Harfestet som i fotoet: haret i bildet (segmentert med AI) projiseres til UV, og
    hele harpartiet (ogsa der basisens harfeste sitter hoyere) males med harfargen fra
    fotoet og harstrukturen fra basisen. Tynne lokker som henger ned i panna fjernes med en
    morfologisk apning. Hodebunnen far da samme farge som frisyren (ingen mork hodebunn
    under lyst har)."""
    import hairseg
    W, H = tex_size
    seg = hairseg.segment(photo)
    hcol = hairseg.hair_color(photo, seg["hair"])
    if hcol is None:
        return out, cov
    hm = Image.fromarray((np.clip(seg["hair"], 0, 1) * 255).astype(np.uint8), "L").convert("RGB")
    hw, _hc = self._project_raw(hm, tex_size, template_pts, None)
    m = np.clip(np.asarray(hw, np.float32)[..., 0], 0, 1)
    # apning: fjerner tynne lokker/stra, beholder det store harpartiet
    mi = Image.fromarray(((m > 0.5) * 255).astype(np.uint8), "L").resize((512, 512), Image.NEAREST)
    kk = 13
    mi = mi.filter(ImageFilter.MinFilter(kk)).filter(ImageFilter.MaxFilter(kk))
    mi = mi.resize((W, H), Image.BILINEAR).filter(ImageFilter.GaussianBlur(W / 300))
    m = np.asarray(mi, np.float32) / 255.0
    # symmetrisk harfeste (UV-ene er speilsymmetriske): snitt av begge sider, sa en lokk
    # eller skill pa den ene siden ikke gir skjevt harfeste
    m = _smoothstep((0.5 * (m + m[:, ::-1]) - 0.3) / 0.4)
    # bare over brynene, ikke over oyne/bryn, og ikke helt ut ved orene
    u = (np.arange(W, dtype=np.float32) + 0.5) / W
    side = 1 - _smoothstep((np.abs(u - 0.5) - 0.28) / 0.16)
    m *= _above_brows_mask(self, W, H) * (1 - _feature_mask(self, W, H, r_scale=1.8)) * side[None, :]
    self.hairline_mask = m
    if m.max() < 0.05:
        return out, cov
    o = np.clip(np.asarray(out, np.float32), 0, 1)
    # harstrukturen hentes fra basisens egen hodebunn (fotoet er utstrakt der)
    src = o
    if getattr(self, "template_img", None) is not None:
        src = np.asarray(self.template_img.convert("RGB").resize((W, H), Image.BILINEAR), np.float32) / 255.0
    lum = src @ np.array([0.299, 0.587, 0.114], np.float32)
    sm = lambda x: np.asarray(Image.fromarray(x.astype(np.float32), "F").resize((512, 512), Image.BILINEAR), np.float32)
    up = lambda x: np.asarray(Image.fromarray(x.astype(np.float32), "F").resize((W, H), Image.BILINEAR), np.float32)
    hp = lum - up(_gblur_np(sm(lum), 3.0))
    hp = hp / max(float(np.std(hp[m > 0.5])) if (m > 0.5).any() else 1.0, 1e-3)
    base = np.array(hcol, np.float32) / 255.0
    hair = np.clip(base[None, None, :] * np.clip(1 + 0.18 * hp, 0.6, 1.4)[..., None], 0, 1)
    k = (0.9 * m)[..., None]
    o = o * (1 - k) + hair * k
    return o.astype(np.asarray(out).dtype), np.maximum(cov, m).astype(np.float32)


def _mirror_far_side(self, out, W, H):
    """Hodet vridd i bildet: siden som vender bort blir sammenklemt og skjev. Den siden
    hentes (delvis) speilvendt fra siden som vender mot kameraet. UV-ene er speilsymmetriske."""
    yaw = getattr(self, "yaw_deg", 0.0)
    if abs(yaw) < 3.0:
        return out
    pos = {int(i): k for k, i in enumerate(self.valid)}
    far_lm = 263 if yaw > 0 else 33
    if far_lm not in pos or np.isnan(self.L_uv[pos[far_lm], 0]):
        return out
    far_right = self.L_uv[pos[far_lm], 0] > 0.5
    a = np.asarray(out, np.float32)
    mir = a[:, ::-1]
    u = (np.arange(W, dtype=np.float32) + 0.5) / W
    d = (u - 0.5) if far_right else (0.5 - u)          # >0 pa siden som vender bort
    side = _smoothstep((d - 0.04) / 0.12)
    w = float(np.clip((abs(yaw) - 3.0) / 9.0, 0, 1)) * 0.85
    k = (side * w)[None, :, None]
    return (a * (1 - k) + mir * k).astype(np.asarray(out).dtype)


BROW_MP = [70, 63, 105, 66, 107, 46, 53, 52, 65, 55, 336, 296, 334, 293, 300, 276, 283, 282, 295, 285]


def _feature_mask(self, W, H, r_scale=1.0, groups=None):
    from PIL import ImageDraw
    pos = {int(i): k for k, i in enumerate(self.valid)}
    feat = Image.new("L", (W, H), 0)
    d = ImageDraw.Draw(feat)
    r = W / 70 * r_scale
    for grp in groups or (LEFT_EYE_MP, RIGHT_EYE_MP, BROW_MP, OUTER_LIP_MP, INNER_LIP_MP, NOSE_MP):
        for i in grp:
            if i in pos and not np.isnan(self.L_uv[pos[i], 0]):
                x, y = self.L_uv[pos[i]] * [W - 1, H - 1]
                d.ellipse([x - r, y - r, x + r, y + r], fill=255)
    return np.asarray(feat.filter(ImageFilter.GaussianBlur(W / 120)), np.float32) / 255.0


def _above_brows_mask(self, W, H):
    """1 over brynene (panne), 0 under - harlokker henger bare der."""
    pos = {int(i): k for k, i in enumerate(self.valid)}
    ys = [self.L_uv[pos[i], 1] for i in BROW_MP if i in pos and not np.isnan(self.L_uv[pos[i], 1])]
    if not ys:
        return np.zeros((H, 1), np.float32)
    yb = (min(ys) - 0.01) * (H - 1)
    y = np.arange(H, dtype=np.float32)[:, None]
    return _smoothstep((yb - y) / (H * 0.02)).astype(np.float32)


def _gblur_np(x: np.ndarray, sig: float) -> np.ndarray:
    r = max(1, int(3 * sig))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / max(sig, 1e-3)) ** 2)
    k /= k.sum()
    p = np.pad(x, r, mode="edge")
    y = np.apply_along_axis(lambda v: np.convolve(v, k, "valid"), 1, p)
    return np.apply_along_axis(lambda v: np.convolve(v, k, "valid"), 0, y).astype(np.float32)


def _even_light(self, out, w, W, H, strength=0.7):
    """Jevner ut sterke skygger og sidelys: stor-skala lysstyrke i ansiktet trekkes
    mot et rolig, speilsymmetrisk lys. Smadetaljer (porer, rynker, kanter) beholdes."""
    a = np.clip(np.asarray(out, np.float32), 0, 1)
    lum = a @ np.array([0.299, 0.587, 0.114], np.float32)
    ww = np.clip(np.asarray(w, np.float32), 0, 1)

    def wblur(img, sig):
        def b(x):
            small = np.asarray(Image.fromarray(x.astype(np.float32), "F").resize((256, 256), Image.BILINEAR), np.float32)
            small = _gblur_np(small, sig * 256 / W)
            return np.asarray(Image.fromarray(small, "F").resize((W, H), Image.BILINEAR), np.float32)
        return b(img * ww) / np.maximum(b(ww), 1e-3)
    lo = wblur(lum, W / 40)                    # skygger/lysflekker
    mir = lo[:, ::-1]
    target = wblur(0.5 * (lo + mir), W / 12)   # rolig, symmetrisk lys
    gain = np.clip(target / np.maximum(lo, 1e-3), 0.6, 1.6) ** strength
    k = (ww > 0.05).astype(np.float32)
    g = 1 + (gain - 1) * k
    return np.clip(a * g[..., None], 0, 1).astype(np.asarray(out).dtype)


def _calm_skin(self, out, W, H, amount=0.45):
    """Roligere hud: demper middels store skygger/rynker (smilerynker, poser, lysflekker)
    fra fotoet, men lar oyne, bryn og lepper vaere skarpe. Gjor at folk ikke ser eldre ut."""
    from PIL import ImageDraw
    pos = {int(i): k for k, i in enumerate(self.valid)}
    feat = Image.new("L", (W, H), 0)
    d = ImageDraw.Draw(feat)
    r = W / 70
    for grp in (LEFT_EYE_MP, RIGHT_EYE_MP, BROW_MP, OUTER_LIP_MP, INNER_LIP_MP):
        for i in grp:
            if i in pos and not np.isnan(self.L_uv[pos[i], 0]):
                x, y = self.L_uv[pos[i]] * [W - 1, H - 1]
                d.ellipse([x - r, y - r, x + r, y + r], fill=255)
    feat = np.asarray(feat.filter(ImageFilter.GaussianBlur(W / 120)), np.float32) / 255.0
    a = np.clip(out, 0, 1).astype(np.float32)

    def blur(img, sig):
        ch = [np.asarray(Image.fromarray((img[..., k] * 255 + 0.5).astype(np.uint8), "L")
                         .filter(ImageFilter.GaussianBlur(sig)), np.float32) / 255.0
              for k in range(3)]
        return np.stack(ch, -1)
    s = W / 2048.0
    band = blur(a, 1.5 * s) - blur(a, 24 * s)
    k = amount * (1 - feat)[..., None]
    return np.clip(a - k * band, 0, 1).astype(out.dtype)


OwnFit._skin_gate = _skin_gate


# ---------------------------------------------------------------------------
# Har: bruk frisyren fra en annen spiller (face-mappe)
def _visible(fm: Fmdl, m) -> bool:
    return (m.vertex_count >= 10 and m.pos_offset is not None
            and len(np.unique(fm.positions(m).round(4), axis=0)) > 1)


def _tex_of(fm: Fmdl, m) -> str:
    try:
        return fm.mesh_textures(m).get("Base_Tex_SRGB", "").lower()
    except Exception:  # noqa: BLE001
        return ""


def hair_skin_meshes(hair: Fmdl) -> list[int]:
    """Mesher i frisyren som er hud (hodebunn/orer/nakke med face_bsm-tekstur).
    Mange modde-ansikter har hele bakhodet og orene i hair_high."""
    return [m.index for m in hair.meshes if _visible(hair, m) and _tex_of(hair, m).startswith("face_bsm")]


def _head_points(face: Fmdl, hair: Fmdl | None = None) -> np.ndarray:
    P = [face.positions(face.meshes[i]) for i in shape.skin_meshes(face)]
    if hair is not None:
        P += [hair.positions(hair.meshes[i]) for i in hair_skin_meshes(hair)]
    return np.vstack(P)


def _head_center(P: np.ndarray) -> np.ndarray:
    top = P[:, 1].max()
    y = top - 0.11                                   # omtrent oyne/orer
    s = P[np.abs(P[:, 1] - y) < 0.03]
    return np.array([np.median(s[:, 0]), y, (np.percentile(s[:, 2], 2) + np.percentile(s[:, 2], 98)) / 2])


def _fib_dirs(n=900) -> np.ndarray:
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * i / n)
    th = np.pi * (1 + 5 ** 0.5) * i
    return np.stack([np.sin(phi) * np.cos(th), np.cos(phi), np.sin(phi) * np.sin(th)], 1)


def _radius_map(P: np.ndarray, C: np.ndarray, dirs: np.ndarray):
    """Ytterste radius til hodeoverflaten i hver retning fra C (NaN = ingen hud der)."""
    d = P - C
    r = np.linalg.norm(d, axis=1)
    _, I = _knn(dirs, d / np.maximum(r, 1e-9)[:, None], 1)
    R = np.full(len(dirs), -np.inf)
    np.maximum.at(R, I[:, 0], r)
    R[~np.isfinite(R)] = np.nan
    return R


def head_morph(donor_head: np.ndarray, new_head: np.ndarray):
    """Lager en avbildning fra giverhodet til det nye hodet: forst flytting (hvis
    giveren ligger litt annerledes), sa radiell justering slik at alt som ligger
    utenpa hodet (har) beholder avstanden til hodebunnen. Returnerer f(points)."""
    # Alle PES-hoder ligger i samme rom (samme skjelett), sa ingen flytting: en
    # flytting beregnet fra hodetoppen bommer nar giveren har isse/bakhode i frisyren
    # eller mangler det (det var det som fikk haret til a skli av i v0.9).
    t = np.zeros(3)
    D = donor_head + t
    C = _head_center(new_head)
    dirs = _fib_dirs()
    rd, rn = _radius_map(D, C, dirs), _radius_map(new_head, C, dirs)
    delta = rn - rd
    ok = np.isfinite(delta)
    if ok.sum() < 20:
        delta = np.zeros(len(dirs))
    else:
        # retninger uten hud pa en av dem: naermeste gyldige; sa glatting
        _, I = _knn(dirs[ok], dirs[~ok], 1)
        delta[~ok] = delta[ok][I[:, 0]]
        _, NB = _knn(dirs, dirs, 10)
        for _ in range(3):
            delta = 0.5 * delta + 0.5 * delta[NB].mean(1)
    delta = np.clip(delta, -0.03, 0.03)

    def f(p: np.ndarray) -> np.ndarray:
        q = p + t
        d = q - C
        r = np.linalg.norm(d, axis=1)
        u = d / np.maximum(r, 1e-9)[:, None]
        Dd, I = _knn(dirs, u, 4)
        w = 1.0 / (Dd + 1e-3)
        w /= w.sum(1, keepdims=True)
        dl = (delta[I] * w).sum(1)
        return q + u * dl[:, None]
    f.center = C
    f.shift = t
    f.delta = delta
    return f


def fit_hair_to_head(hair: Fmdl, donor_face: Fmdl, new_face: Fmdl, hide_skin=True) -> dict:
    """Flytter frisyren fra giverhodet over pa det nye hodet (radiell tilpasning mot
    hodebunnen). Hudbiter i frisyren (bakhode/orer fra giveren) skjules nar det nye
    hodet selv dekker dem - ellers far man et ekstra hode med orer i spillet."""
    donor_head = _head_points(donor_face, hair)
    new_head = _head_points(new_face)
    f = head_morph(donor_head, new_head)
    skin = set(hair_skin_meshes(hair))
    covers = new_head[:, 1].max() > donor_head[:, 1].max() - 0.02 and np.ptp(new_head[:, 2]) > 0.15
    hidden = []
    for m in hair.meshes:
        if m.vertex_count == 0 or m.pos_offset is None:
            continue
        p = hair.positions(m)
        if len(np.unique(p.round(5), axis=0)) <= 1:
            continue
        if m.index in skin and hide_skin and covers:
            hair.set_positions(m, np.repeat(f.center[None], len(p), 0).astype(np.float32))
            hidden.append(m.index)
            continue
        new = f(p)
        hair.set_positions(m, new.astype(np.float32))
        hair.recompute_normals(m, p, new)
    return {"flytting_mm": (f.shift * 1000).round(1).tolist(), "hud skjult": hidden,
            "maks justering_mm": float(np.abs(f.delta).max() * 1000)}


def swap_hair(player_dir, donor_dir, player_id: str, hair_color=None, hide_beard=True) -> dict:
    """Bytter frisyren i en eksportert spillermappe med frisyren til donor_dir (en
    face-mappe med #Win/face.fpk og sourceimages). Returnerer info."""
    import facecore as fc
    from pathlib import Path
    from fmdl import fpk_read, fpk_rebuild
    player_dir, donor_dir = Path(player_dir), Path(donor_dir)
    fpk = player_dir / "#Win" / "face.fpk"
    dfpk = donor_dir / "#Win" / "face.fpk"
    if not dfpk.exists():
        raise ValueError(f"Fant ikke #Win/face.fpk i {donor_dir}")
    hair = Fmdl(fpk_read(dfpk, "hair_high.fmdl"))
    new_face = Fmdl(fpk_read(fpk, "face_high.fmdl"))
    donor_face = Fmdl(fpk_read(dfpk, "face_high.fmdl"))
    fit_info = fit_hair_to_head(hair, donor_face, new_face)
    info = {"frisyre fra": donor_dir.name}
    if fit_info["hud skjult"]:
        info["hudbiter i frisyren skjult (bruker hodet vart)"] = ", ".join(map(str, fit_info["hud skjult"]))
    if hide_beard:
        nb = hide_beard_parts(hair, new_face)
        if nb:
            info["skjegg-biter skjult i frisyren"] = str(nb)
    fc.retarget_textures(hair, player_id)
    # teksturene frisyren bruker: kopier fra giveren (og farg om onskelig)
    src_tex = donor_dir / "sourceimages" / "#windx11"
    dst_tex = player_dir / "sourceimages" / "#windx11"
    dst_tex.mkdir(parents=True, exist_ok=True)
    import shutil
    needed = {Path(n).stem for n, pth in hair.texture_refs() if "/face/real/" in pth}
    copied = []
    for stem in sorted(needed):
        if stem.startswith("face_"):
            continue  # ansiktsteksturene er vare egne
        f = src_tex / f"{stem}.ftex"
        if f.exists():
            shutil.copy2(f, dst_tex / f.name)
            copied.append(f.name)
            if hair_color and "_bsm" in stem:
                from ftex import dds_to_ftex, ftex_to_image
                img = fc.recolor_hair_texture(ftex_to_image(f), hair_color)
                tmp = dst_tex / f"{stem}.dds"
                tmp.write_bytes(fc.dds_with_mips(img))
                dds_to_ftex(tmp, f, dst_tex / f.name)
                tmp.unlink()
    info["harteksturer"] = ", ".join(copied)
    fpk_rebuild(fpk, {"hair_high.fmdl": bytes(hair.data)}, fpk)
    return info


def hair_for_preview(fit: "OwnFit", base_fpk, donor_dir=None):
    """(har-Fmdl pa det nye hodet, harteksturbilde) til forhandsvisning."""
    from pathlib import Path
    from fmdl import fpk_read
    import facecore as fc
    if donor_dir:
        dfpk = Path(donor_dir) / "#Win" / "face.fpk"
        hair = Fmdl(fpk_read(dfpk, "hair_high.fmdl"))
        new_face = Fmdl(bytes(fit.fm.data))
        shape.apply_field(new_face, fit.field, shape.rigid_meshes(new_face))
        fit_hair_to_head(hair, Fmdl(fpk_read(dfpk, "face_high.fmdl")), new_face)
        tex_dir = Path(donor_dir) / "sourceimages" / "#windx11"
    else:
        hair = Fmdl(fpk_read(base_fpk, "hair_high.fmdl"))
        shape.apply_field(hair, fit.field)
        tex_dir = Path(base_fpk).parent.parent / "sourceimages" / "#windx11"
    hide_beard_parts(hair, Fmdl(bytes(fit.fm.data)))
    # tekstur per mesh (noen frisyrer bruker hair_parts_bsm, andre hair_parts_bsm_alp)
    texs = {}
    for m in hair.meshes:
        try:
            name = Path(hair.mesh_textures(m).get("Base_Tex_SRGB", "")).stem
        except Exception:  # noqa: BLE001
            name = ""
        f = tex_dir / f"{name}.ftex"
        if name and f.exists():
            if name not in texs:
                img = fc.load_rgba(str(f))
                fa = tex_dir / f"{name}_alp.ftex"
                if not name.endswith("_alp") and fa.exists():   # alfa ligger i _alp-varianten
                    a = fc.load_rgba(str(fa)).getchannel("A").resize(img.size)
                    img = Image.merge("RGBA", (*img.convert("RGB").split(), a))
                texs[name] = img
            texs[m.index] = texs[name]
    return hair, texs



def _draw_hair(img, skin_cov, skin_z, hair, hair_rgb, c, R, sc, cw, size):
    """Tegner haret (alfa-kort) oppa hodet i forhandsvisningen."""
    hfm, texs = hair
    cache = {}
    out = img.copy()
    zb = np.where(skin_cov, skin_z, -np.inf)
    for m in hfm.meshes:
        if m.vertex_count == 0 or m.pos_offset is None or hfm.uvs(m) is None:
            continue
        p = hfm.positions(m)
        if len(np.unique(p.round(5), axis=0)) <= 1 or m.index not in texs:
            continue
        key = id(texs[m.index])
        if key not in cache:
            Hx = np.asarray(texs[m.index].convert("RGBA"), np.float32) / 255.0
            if hair_rgb is not None:
                import facecore as fc
                Hx[..., :3] = fc.recolor(Hx[..., :3], hair_rgb)
            cache[key] = Hx
        H = cache[key]
        hh, hw = H.shape[:2]
        Q = (p - c) @ R.T
        xy = np.stack([Q[:, 0] * sc + cw / 2, size / 2 - Q[:, 1] * sc], 1)
        att, z, cv = render3d.rasterize(xy, Q[:, 2], hfm.faces(m), hfm.uvs(m).astype(np.float32), (cw, size))
        rgba = render3d.sample(H, att[..., 0] * (hw - 1), att[..., 1] * (hh - 1))
        show = cv & (z >= zb - 0.002) & (rgba[..., 3] > 0.35)
        out[show] = np.clip(rgba[show, :3] * 0.9, 0, 1)
        zb = np.where(show, z, zb)
    return out


def hide_beard_parts(hair: Fmdl, face_ref: Fmdl) -> int:
    """Skjuler skjegg/bart-biter som ligger i samme mesh som haret: hver sammenhengende
    del av meshen som stort sett ligger rundt munn/hake/kjeve foran samles i ett punkt."""
    ref = dense.beard_reference(face_ref, shape.load_template_pts())
    nose_y, chin, face_z = ref["nose_y"], ref["chin"], ref["face_z"]
    inside = _head_center(_head_points(face_ref))   # samles inni hodet - aldri synlig
    hidden = 0
    for m in hair.meshes:
        if m.vertex_count < 10 or m.pos_offset is None:
            continue
        p = hair.positions(m)
        if len(np.unique(p.round(4), axis=0)) <= 1:
            continue
        f = hair.faces(m)
        par = np.arange(len(p))

        def find(a):
            while par[a] != a:
                par[a] = par[par[a]]
                a = par[a]
            return a
        for a, b, c in f:
            ra, rb, rc = find(a), find(b), find(c)
            par[rb] = ra
            par[find(rc)] = ra
        roots = np.array([find(i) for i in range(len(p))])
        zone = (p[:, 1] < nose_y + 0.005) & (p[:, 1] > chin[1] - 0.03) & (p[:, 2] > face_z - 0.045)
        new = p.copy()
        changed = False
        for r in np.unique(roots):
            sel = roots == r
            if zone[sel].mean() > 0.6:
                new[sel] = inside
                changed = True
                hidden += 1
        if changed:
            hair.set_positions(m, new.astype(np.float32))
    return hidden


# ---------------------------------------------------------------------------
# Anbefalte basismaler (testet: rene hudmesher, ingen sommer/striper ved orene)
RECOMMENDED_BASES = ["58764", "170416", "107985"]
# ansiktsproporsjoner forfra (delt pa oyeavstand): kinnbredde, kjevebredde, ansiktshoyde,
# nese-hake, nesebredde, hakebredde - malt pa basismodellene
BASE_SHAPES = {
    "58764": [1.498, 1.245, 1.732, 0.725, 0.457, 0.740],    # gjennomsnitt
    "170416": [1.588, 1.213, 1.853, 0.757, 0.434, 0.706],   # langt, smal nese
    "107985": [1.449, 1.163, 1.748, 0.735, 0.483, 0.680],   # smalt
}
BASE_NAMES = {"58764": "gjennomsnitt", "170416": "langt", "107985": "smalt"}


def face_proportions(lm) -> np.ndarray:
    P = np.asarray(lm, float)[:, :2] * [1, -1]
    eye = np.linalg.norm(P[33] - P[263])
    d = lambda a, b: np.linalg.norm(P[a] - P[b]) / eye  # noqa: E731
    return np.array([d(234, 454), d(172, 397), d(10, 152), d(2, 152), d(129, 358), d(149, 378)])


# uten profilbilde beholdes basisens nese: 58764 har stor nese, sa den velges da bare
# nar proporsjonene passer klart bedre
NOSE_PENALTY_NO_PROFILE = {"58764": 3.0}


def rank_bases(photo_lm, available=None, has_profile=True) -> list[tuple[str, float]]:
    """Basisene sortert etter hvor godt proporsjonene passer bildet forfra (best forst)."""
    m = face_proportions(photo_lm)
    sc = np.array([0.08, 0.08, 0.10, 0.05, 0.04, 0.05])
    out = []
    for pid, b in BASE_SHAPES.items():
        if available is not None and pid not in available:
            continue
        score = float((((m - np.array(b)) / sc) ** 2).sum())
        if not has_profile:
            score += NOSE_PENALTY_NO_PROFILE.get(pid, 0.0)
        out.append((pid, score))
    return sorted(out, key=lambda t: t[1])


# Frisyrer som er testet pa egne hoder (tilpasses automatisk til hodeformen)
HAIR_LIBRARY = {
    "170416": "Snauklipt / buzz",
    "107985": "Kort og krollete",
    "140865": "Kort med undercut",
    "126677": "Kort med sideskill",
    "58764": "Kort, bakoverstroket",
}


def find_hair_library(roots, max_dirs=200000) -> dict:
    """{ID: mappe} for frisyrene i HAIR_LIBRARY som finnes under roots."""
    return find_recommended_bases(roots, max_dirs, want=list(HAIR_LIBRARY))


def find_recommended_bases(roots, max_dirs=200000, want=None) -> dict:
    """{ID: mappe} for de anbefalte basisene som finnes under roots."""
    import os
    from pathlib import Path
    found = {}
    want = set(want or RECOMMENDED_BASES)
    n = 0
    for root in roots:
        if not root or not Path(root).exists():
            continue
        for dirpath, dirnames, _files in os.walk(root):
            n += 1
            if n > max_dirs:
                return found
            for d in list(dirnames):
                if d in want and d not in found:
                    p = Path(dirpath) / d
                    if (p / "#Win" / "face.fpk").exists():
                        found[d] = p
            if len(found) == len(want):
                return found
    return found


# ---------------------------------------------------------------------------
# Detaljer: normalkart (face_nrm) fra fotoet - porer, stubb, sma folder fra DITT ansikt
def detail_normal_map(face: Image.Image, mask: np.ndarray, template_nrm: Image.Image,
                      strength=1.1, keep_template=0.6) -> Image.Image:
    """Lager face_nrm: der fotoet dekker ansiktet brukes smadetaljer fra fotoet
    (hoypass av lysstyrken som hoyde), ellers malens normalkart.
    Format som spillets: R = X, G = Y (tangentrom), B = 0, A = 255 (DXT5)."""
    W, H = face.size
    tn = np.asarray(template_nrm.convert("RGBA").resize((W, H), Image.BILINEAR), np.float32) / 255.0
    L = np.asarray(face.convert("L"), np.float32) / 255.0
    s1 = W / 1024.0
    lo = np.asarray(Image.fromarray((L * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(4 * s1)), np.float32) / 255.0
    fine = np.asarray(Image.fromarray((L * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(0.7 * s1)), np.float32) / 255.0
    h = np.clip(fine - lo, -0.12, 0.12)
    gx = np.gradient(h, axis=1)
    gy = np.gradient(h, axis=0)
    k = strength * 10.0 / s1
    nx = np.clip(-k * gx, -0.5, 0.5)
    ny = np.clip(k * gy, -0.5, 0.5)
    tx, ty = tn[..., 0] * 2 - 1, tn[..., 1] * 2 - 1
    m = np.clip(mask, 0, 1)
    ox = (keep_template * tx + nx) * m + tx * (1 - m)
    oy = (keep_template * ty + ny) * m + ty * (1 - m)
    out = np.zeros((H, W, 4), np.float32)
    out[..., 0] = np.clip(ox * 0.5 + 0.5, 0, 1)
    out[..., 1] = np.clip(oy * 0.5 + 0.5, 0, 1)
    out[..., 3] = 1.0
    return Image.fromarray((out * 255 + 0.5).astype(np.uint8), "RGBA")


def write_detail_normal(player_dir, base_tex_dir, face: Image.Image, mask) -> str | None:
    """Skriver <spiller>/sourceimages/#windx11/face_nrm.ftex med detaljer fra fotoet."""
    from pathlib import Path
    import facecore as fc
    from ftex import dds_to_ftex
    src = Path(base_tex_dir) / "face_nrm.ftex"
    if not src.exists():
        return None
    m = np.asarray(mask, np.float32)
    if m.max() > 1.5:
        m = m / 255.0
    if m.shape[::-1] != face.size:
        m = np.asarray(Image.fromarray((np.clip(m, 0, 1) * 255).astype(np.uint8)).resize(face.size), np.float32) / 255.0
    nrm = detail_normal_map(face, m, fc.load_rgba(str(src)))
    dst = Path(player_dir) / "sourceimages" / "#windx11"
    tmp = dst / "face_nrm.dds"
    tmp.write_bytes(fc.dds_with_mips(nrm))
    dds_to_ftex(tmp, src, dst / "face_nrm.ftex")
    tmp.unlink()
    return str(dst / "face_nrm.ftex")


# ---------------------------------------------------------------------------
# Bedre auto-punkter
def skin_hairline(photo: Image.Image, lm: np.ndarray, skin: "SkinModel | None" = None):
    """Harfestet midt pa pannen: gar oppover fra pannepunktet (MediaPipe 151 -> 10)
    til huden slutter (hudmodell), i stedet for a gjette ut fra kontrast."""
    skin = skin or SkinModel(photo, lm)
    a = np.asarray(photo.convert("RGB"), np.float32) / 255.0
    H, W = a.shape[:2]
    x0, y0 = lm[151, :2]
    x1, y1 = lm[10, :2]
    d = np.array([x1 - x0, y1 - y0])
    step = d / (np.linalg.norm(d) + 1e-9)
    fw = float(np.ptp(lm[[234, 454], 0]))
    r = max(2, int(fw * 0.012))
    last_skin = np.array([x0, y0])
    p = np.array([x0, y0], float)
    miss = 0
    for _ in range(int(fw * 0.8)):
        p = p + step
        xi, yi = int(p[0]), int(p[1])
        if not (r <= xi < W - r and r <= yi < H - r):
            break
        patch = a[yi - r:yi + r, xi - r:xi + r].reshape(-1, 3)
        if np.median(skin.likelihood(patch)) > 0.4:
            last_skin = p.copy()
            miss = 0
        else:
            miss += 1
            if miss > r * 2:
                break
    return [float(last_skin[0]), float(last_skin[1])]


def profile_quality(fit: "OwnFit") -> str | None:
    """Advarsel hvis profilpunktene ikke stemmer med fotoet forfra (feil punkt/skjevt bilde)."""
    pr = fit.profile
    if pr is None:
        return None
    names = {1: "neserot", 2: "nesetupp", 3: "overleppe", 4: "underleppe", 5: "hakebunn"}
    if getattr(pr, "dropped", None):
        return ("Profilpunkt som bommet ble hoppet over automatisk: "
                + ", ".join(names[k] for k in pr.dropped) + ". Sjekk gjerne profilbildet.")
    errs = []
    for k, mp in PROFILE_TO_MP.items():
        y = pr.a * pr.pts[k, 1] + pr.b
        errs.append(abs(y - fit.T[mp, 1]) * 1000)
    worst = int(np.argmax(errs))
    if max(errs) > 5:
        return (f"Profilpunktet «{names[list(PROFILE_TO_MP)[worst]]}» passer ikke med fotoet forfra "
                f"({max(errs):.0f} mm). Sjekk det i profilbildet.")
    return None


def photo_quality(fit: "OwnFit", photo: Image.Image) -> list[str]:
    """Enkle varsler om fotoet forfra: for vridd, skjevt lys, smil, uskarpt, for lite.
    Verktoyet retter mye av dette selv, men et godt bilde gir best resultat."""
    out = []
    lm = np.asarray(getattr(fit, "photo_full", None), float)
    if lm.ndim != 2 or len(lm) < 468:
        return out
    yaw = abs(getattr(fit, "yaw_deg", 0.0))
    if yaw > 15:
        out.append(f"Hodet er vridd ca. {yaw:.0f} grader. Rettes opp, men under 10 grader gir best resultat.")
    fw = np.linalg.norm(lm[454, :2] - lm[234, :2])
    if fw < 250:
        out.append(f"Ansiktet er lite i bildet ({fw:.0f} piksler bredt). Bruk et storre/skarpere bilde for bedre hud.")
    # smil / apen munn: avstand mellom leppene i forhold til munnbredden
    mw = np.linalg.norm(lm[291, :2] - lm[61, :2])
    gap = np.linalg.norm(lm[14, :2] - lm[13, :2])
    if mw > 0 and gap / mw > 0.12:
        out.append("Munnen er apen (tenner synes). Et bilde med lukket munn passer bedre til spillets munn.")
    try:
        g = np.asarray(photo.convert("L"), np.float32)
        x0, x1 = int(max(lm[234, 0], 0)), int(min(lm[454, 0], g.shape[1] - 1))
        y0, y1 = int(max(lm[10, 1], 0)), int(min(lm[152, 1], g.shape[0] - 1))
        crop = g[y0:y1, x0:x1]
        if crop.size > 1000:
            # lys: venstre mot hoyre kinn
            def cheek(i):
                x, y = lm[i, :2].astype(int)
                r = max(4, int(fw * 0.06))
                return float(g[max(y - r, 0):y + r, max(x - r, 0):x + r].mean())
            a, b = cheek(50), cheek(280)
            if min(a, b) > 0 and max(a, b) / min(a, b) > 1.35:
                out.append("Sterkt lys fra en side. Skyggene jevnes ut automatisk, men jevnt lys forfra er best.")
            # skarphet: variasjon i Laplace, skalert til ansiktsstorrelse
            s = 256.0 / max(crop.shape)
            small = np.asarray(Image.fromarray(crop.astype(np.uint8)).resize(
                (max(8, int(crop.shape[1] * s)), max(8, int(crop.shape[0] * s)))), np.float32)
            lap = (small[1:-1, :-2] + small[1:-1, 2:] + small[:-2, 1:-1] + small[2:, 1:-1] - 4 * small[1:-1, 1:-1])
            if lap.var() < 20:
                out.append("Bildet ser uskarpt ut. Huden blir bedre med et skarpere bilde.")
            if crop.mean() > 215:
                out.append("Ansiktet er veldig lyst (blits/overeksponert). Detaljer i huden kan forsvinne.")
    except Exception:  # noqa: BLE001
        pass
    return out


def bald_texture(img: Image.Image, stubble: float = 0.25, stubble_rgb=None) -> Image.Image:
    """Snauklipt/skallet: harbunnen malt pa face_bsm_alp (topp og sider) byttes med hud i
    pannefargen, med litt skjeggstubb-skygge (stubble 0 = blank skalle, 0.4 = tydelig stubb)."""
    rgba = np.asarray(img.convert("RGBA"), np.float32) / 255.0
    a = rgba[..., :3]
    H, W = a.shape[:2]
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    u, v = (xx + 0.5) / W, (yy + 0.5) / H
    lum = a @ np.array([0.299, 0.587, 0.114], np.float32)
    fore = a[int(0.23 * H):int(0.29 * H), int(0.42 * W):int(0.58 * W)].reshape(-1, 3)
    skin = np.median(fore, 0)
    sl = float(skin @ np.array([0.299, 0.587, 0.114]))
    # har = merkbart morkere enn panna, eller tydelig annen farge
    dcol = np.linalg.norm(a / np.maximum(lum[..., None], 1e-3) - skin / max(sl, 1e-3), axis=-1)
    hair = np.maximum(_smoothstep((0.9 - lum / max(sl, 1e-3)) / 0.1), _smoothstep((dcol - 0.1) / 0.1))
    # ansiktet (bryn, oyne, munn, skjegg) og halsen ror vi aldri
    face = ((u - 0.5) / 0.22) ** 2 + ((v - 0.47) / 0.26) ** 2 < 1
    # orene (UV ca. u 0.135 / 0.865, v 0.47) er hud med egen farge - rores ikke
    ears = ((np.abs(u - 0.5) - 0.365) / 0.07) ** 2 + ((v - 0.47) / 0.12) ** 2 < 1
    face = face | ears
    region = (v < 0.62) & ~face
    m = hair * region
    sm = lambda x: np.asarray(Image.fromarray(x.astype(np.float32), "F").resize((256, 256), Image.BILINEAR), np.float32)
    up = lambda x: np.asarray(Image.fromarray(x.astype(np.float32), "F").resize((W, H), Image.BILINEAR), np.float32)
    m = np.clip(up(_gblur_np(sm(m), 5)) * 2.0, 0, 1) * region
    m = up(_gblur_np(sm(m), 1.5))
    # hele toppen av hodet er alltid harbunn
    m = np.maximum(m, _smoothstep((0.14 - v) / 0.05) * (~face))
    # hud som panna, svakt lysere mot toppen; stubben er en gra-blalig skygge med
    # struktur fra det gamle haret
    base = skin[None, None, :] * (1.0 + 0.04 * _smoothstep((0.2 - v) / 0.2))[..., None]
    if stubble_rgb is not None:
        sc = np.array(stubble_rgb, np.float32) / 255.0
    else:
        g = float(skin.mean())
        sc = (0.55 * (0.5 * skin + 0.5 * np.array([g, g, g * 1.05]))).astype(np.float32)
    hp = lum - up(_gblur_np(sm(lum), 2.0))
    hp = hp / max(float(np.std(hp[m > 0.5])) if (m > 0.5).any() else 1.0, 1e-3)
    st = np.clip(stubble * (1.0 + 0.2 * hp), 0, 1)[..., None]
    bald = base * (1 - st) + sc[None, None, :] * st
    out = a * (1 - m[..., None]) + bald * m[..., None]
    rgba[..., :3] = np.clip(out, 0, 1)
    return Image.fromarray((rgba * 255 + 0.5).astype(np.uint8), "RGBA")


def make_bald(player_dir, player_id: str, stubble: float = 0.25, stubble_rgb=None) -> dict:
    """Fjerner frisyren (meshen skjules inni hodet) og maler harbunnen pa ansiktsteksturen
    som hud med litt stubb. For snauklipte/skallede spillere."""
    import facecore as fc
    from pathlib import Path
    from fmdl import fpk_read, fpk_rebuild
    from ftex import dds_to_ftex, ftex_to_image
    player_dir = Path(player_dir)
    fpk = player_dir / "#Win" / "face.fpk"
    hair = Fmdl(fpk_read(fpk, "hair_high.fmdl"))
    face = Fmdl(fpk_read(fpk, "face_high.fmdl"))
    inside = _head_center(_head_points(face))
    n = 0
    for m in hair.meshes:
        if m.vertex_count < 3 or m.pos_offset is None:
            continue
        p = hair.positions(m)
        hair.set_positions(m, np.repeat(np.asarray(inside, np.float32)[None, :], len(p), 0))
        n += 1
    fpk_rebuild(fpk, {"hair_high.fmdl": bytes(hair.data)}, fpk)
    tex = player_dir / "sourceimages" / "#windx11" / "face_bsm_alp.ftex"
    img = bald_texture(ftex_to_image(tex), stubble, stubble_rgb)
    tmp = tex.with_suffix(".dds")
    tmp.write_bytes(fc.dds_with_mips(img))
    dds_to_ftex(tmp, tex, tex)
    tmp.unlink()
    return {"frisyre skjult (mesher)": n, "harbunn malt som hud": "ja"}
