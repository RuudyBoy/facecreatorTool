"""MICA (Zielon et al. 2022, MPI-IS): personlig 3D-hodeform (FLAME) fra ett foto - i ren numpy.

MICA bruker et ansiktsgjenkjenningsnett (ArcFace, iResNet-100) som kjenner igjen HVEM personen
er, og et lite nett som gjor dette om til FLAME-form (300 tall). Formen blir derfor mye mer
personlig enn fra punktene i bildet, som alltid havner naer et gjennomsnittsansikt.

Vektene (mica_np.npz, ca. 60 MB) lages en gang fra mica.tar. Lisens: MICA og FLAME er gratis
for ikke-kommersiell bruk (se LISENS_3DDFA.txt). Ingen torch trengs.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

NPZ = Path(__file__).with_name("mica_np.npz")
_M = None
LAYERS = [3, 13, 30, 3]
# ArcFace-malposisjoner (112x112): oyne, nesetupp, munnviker
ARC_DST = np.array([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
                    [41.5493, 92.3655], [70.7299, 92.2041]], np.float32)


def available() -> bool:
    return NPZ.exists()


class _Mica:
    def __init__(self, path=NPZ):
        z = np.load(path)
        self.z = {k: z[k] for k in z.files}

    def w(self, name):
        if "q/a/" + name in self.z:
            q = self.z["q/a/" + name].astype(np.float32)
            s = self.z["s/a/" + name]
            return q * s.reshape((-1,) + (1,) * (q.ndim - 1))
        return self.z["a/" + name]

    def bn(self, x, name):
        g, b = self.w(name + ".weight"), self.w(name + ".bias")
        m, v = self.w(name + ".running_mean"), self.w(name + ".running_var")
        s = g / np.sqrt(v + 1e-5)
        return x * s + (b - m * s)

    @staticmethod
    def prelu(x, a):
        return np.where(x > 0, x, x * a)

    def conv(self, x, name, stride=1):
        """HWC-konvolusjon, 3x3 (padding 1) eller 1x1."""
        k = self.w(name)          # out,in,kh,kw
        if k.shape[2] == 1:
            return x[::stride, ::stride] @ k[:, :, 0, 0].T
        p = np.pad(x, ((1, 1), (1, 1), (0, 0)))
        H, W, C = x.shape
        Ho, Wo = (H - 1) // stride + 1, (W - 1) // stride + 1
        out = np.zeros((Ho, Wo, k.shape[0]), np.float32)
        for dy in range(3):
            for dx in range(3):
                out += p[dy:dy + stride * Ho:stride, dx:dx + stride * Wo:stride] @ k[:, :, dy, dx].T
        return out

    def arcface(self, img):
        """img: 112x112x3 RGB float, (x-127.5)/127.5. Returnerer 512-vektor (normalisert)."""
        x = self.conv(img.astype(np.float32), "conv1.weight")
        x = self.prelu(self.bn(x, "bn1"), self.w("prelu.weight"))
        for li, n in enumerate(LAYERS):
            for b in range(n):
                p = f"layer{li + 1}.{b}."
                stride = 2 if b == 0 else 1
                out = self.bn(x, p + "bn1")
                out = self.conv(out, p + "conv1.weight")
                out = self.prelu(self.bn(out, p + "bn2"), self.w(p + "prelu.weight"))
                out = self.conv(out, p + "conv2.weight", stride)
                out = self.bn(out, p + "bn3")
                if b == 0:
                    idn = self.bn(self.conv(x, p + "downsample.0.weight", stride), p + "downsample.1")
                else:
                    idn = x
                x = out + idn
        x = self.bn(x, "bn2")                       # 7x7x512
        f = x.transpose(2, 0, 1).reshape(-1)        # samme rekkefolge som torch.flatten (C,H,W)
        f = self.w("fc.weight") @ f + self.w("fc.bias")
        f = self.bn(f, "features")
        return f / (np.linalg.norm(f) + 1e-12)

    def shape_code(self, ident):
        h = ident
        for i in range(4):
            h = self.z[f"r/network.{i}.weight"] @ h + self.z[f"r/network.{i}.bias"]
            h = np.where(h > 0, h, 0.2 * h)
        return self.z["r/output.weight"] @ h + self.z["r/output.bias"]

    def vertices(self, code):
        """FLAME-hodet (5023 punkter, meter) uten uttrykk og hodestilling."""
        sd = self.z["f/shapedirs"].astype(np.float32)
        return self.z["f/v_template"] + sd @ code


def model() -> _Mica:
    global _M
    if _M is None:
        _M = _Mica()
    return _M


def _similarity(src, dst):
    """Likeformet transformasjon (skala, rotasjon, flytt) src -> dst (Umeyama)."""
    ms, md = src.mean(0), dst.mean(0)
    s0, d0 = src - ms, dst - md
    U, S, Vt = np.linalg.svd(d0.T @ s0 / len(src))
    D = np.eye(2)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        D[1, 1] = -1
    R = U @ D @ Vt
    sc = np.trace(np.diag(S) @ D) / s0.var(0).sum()
    M = np.zeros((2, 3))
    M[:, :2] = sc * R
    M[:, 2] = md - sc * R @ ms
    return M


def five_points(mesh: np.ndarray) -> np.ndarray:
    """ArcFace-punktene fra MediaPipe (478 punkter): oyesentre (iris), nesetupp, munnviker.
    Bildets venstre oye forst (slik ArcFace forventer)."""
    m = np.asarray(mesh, float)[:, :2]
    a, b = m[468], m[473]
    l_eye, r_eye = (a, b) if a[0] < b[0] else (b, a)
    c1, c2 = m[61], m[291]
    l_m, r_m = (c1, c2) if c1[0] < c2[0] else (c2, c1)
    return np.array([l_eye, r_eye, m[4], l_m, r_m], np.float32)


def aligned_crop(photo, mesh) -> np.ndarray:
    from PIL import Image
    M = _similarity(five_points(mesh), ARC_DST)
    Mi = np.linalg.inv(np.vstack([M, [0, 0, 1]]))[:2]
    img = photo.convert("RGB").transform((112, 112), Image.AFFINE, tuple(Mi.reshape(-1)), Image.BILINEAR)
    return np.asarray(img, np.float32)


def identity(photo, mesh) -> np.ndarray:
    crop = aligned_crop(photo, mesh)
    return model().arcface((crop - 127.5) / 127.5)


def shape_from_photos(items, log=None):
    """items: [(foto, mediapipe-punkter)]. Snitt av identiteten fra alle bildene (og speilbildet)
    gir en stabil form. Returnerer (FLAME-kode 300, hodepunkter (5023,3) i mm)."""
    from PIL import ImageOps
    ids = []
    for img, mesh in items:
        ids.append(identity(img, mesh))
        mi = ImageOps.mirror(img.convert("RGB"))
        mm = np.asarray(mesh, float).copy()
        mm[:, 0] = img.width - 1 - mm[:, 0]
        ids.append(identity(mi, mm))
    ident = np.mean(ids, 0)
    ident /= np.linalg.norm(ident) + 1e-12
    m = model()
    code = m.shape_code(ident)
    if log:
        log(f"MICA: personlig hodeform fra {len(items)} bilde(r).")
    return code, m.vertices(code) * 1000.0


# ---------------------------------------------------------------------------
# Plassere MICA-hodet i fotoet (for dybde og omriss i Eget hode)
# ---------------------------------------------------------------------------
# indre lepper og iris flytter seg med uttrykket; omrisset glir langs kinnet
_LIPS_IN = [13, 14, 78, 308, 81, 82, 87, 178, 311, 312, 317, 402, 95, 88, 324, 318, 191, 80, 415, 310]
_OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377,
         152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]


def mp_index() -> np.ndarray:
    """FLAME-punkt for hvert av de 478 MediaPipe-punktene."""
    return model().z["f/mp478"].astype(np.int64)


def _weights():
    w = np.ones(478)
    w[_LIPS_IN] = 0.2
    w[468:] = 0.0
    w[_OVAL] = 0.3
    return w


def fit_pose(V: np.ndarray, mesh: np.ndarray, w=None):
    """Skalert ortografisk kamera som legger FLAME-hodet V (mm) over MediaPipe-punktene.
    Returnerer (s, R 3x3, t) slik at bilde = s * R[:2] @ X + t, z = s * R[2] @ X (storre = naermere)."""
    X = V[mp_index()]
    L = np.asarray(mesh, float)[:, :2]
    w = _weights() if w is None else w
    sw = w.sum()
    xm, lm = (X * w[:, None]).sum(0) / sw, (L * w[:, None]).sum(0) / sw
    sq = np.sqrt(w)[:, None]
    A = np.linalg.lstsq((X - xm) * sq, (L - lm) * sq, rcond=None)[0].T
    U, S, Vt = np.linalg.svd(A, full_matrices=False)
    R2 = U @ Vt
    s = S.mean()
    R = np.vstack([R2, np.cross(R2[0], R2[1])])
    if R[2] @ (X[1] - X[[234, 454]].mean(0)) < 0:     # nesetuppen naermest kameraet
        R[2] = -R[2]
    t = lm - s * R2 @ xm
    return s, R, t


def project(V, pose):
    s, R, t = pose
    P = s * V @ R.T
    P[:, :2] += t
    return P.astype(np.float32)


def depth_at(V, pose, pts_px, grid: int = 512):
    """Som face3d.depth_at, men for MICA-hodet: (z, dekket, xy) i punktene pts_px.
    z i piksler (storre = naermere), xy = hvor punktet ligger pa MICA-hodet sett forfra."""
    import render3d
    P = project(V, pose)
    F = model().z["f/faces"].astype(np.int64)
    used = np.unique(F)
    x0, y0 = P[used, 0].min(), P[used, 1].min()
    k = grid / max(np.ptp(P[used, 0]), np.ptp(P[used, 1]))
    xy = np.column_stack([(P[:, 0] - x0) * k, (P[:, 1] - y0) * k]).astype(np.float32)
    attrs = P.astype(np.float32)
    att, zb, cov = render3d.rasterize(xy, P[:, 2], F, attrs, (grid + 1, grid + 1))
    p = (np.asarray(pts_px, float)[:, :2] - [x0, y0]) * k
    s3 = render3d.sample(np.where(cov[..., None], att, np.nan).astype(np.float32), p[:, 0], p[:, 1])
    ok = render3d.sample(cov[..., None].astype(np.float32), p[:, 0], p[:, 1])[:, 0] > 0.99
    ok = ok & ~np.isnan(s3).any(1)
    return s3[:, 2], ok, s3[:, :2]
