"""3D-ansiktsform fra ett foto med 3DDFA_V2 (MIT-lisens, cleardusk) - kjores i ren numpy.

Nettverket (MobileNet V1, 120x120) anslar 62 parametre: hodestilling (12), form (40) og
uttrykk (10) i Basel Face Model. Formen gir dybden i ansiktet (kinn, kjeve, nese, panne)
mye bedre enn MediaPipe, som bare er trent pa a finne punktene i bildet.
Ingen torch/onnx: vektene ligger i face3d_mb1.npz (lages en gang fra originalvektene).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

_MODEL = None
NPZ = Path(__file__).with_name("face3d_mb1.npz")
SIZE = 120
BLOCKS = ["dw2_1", "dw2_2", "dw3_1", "dw3_2", "dw4_1", "dw4_2", "dw5_1", "dw5_2", "dw5_3",
          "dw5_4", "dw5_5", "dw5_6", "dw6"]
STRIDE2 = {"dw2_2", "dw3_2", "dw4_2", "dw5_6"}


def available() -> bool:
    return NPZ.exists()


class _Model:
    def __init__(self, path=NPZ):
        z = np.load(path)
        self.w = {k[4:]: z[k].astype(np.float32) for k in z.files if k.startswith("net/")}
        self.u = z["bfm/u"].astype(np.float32).reshape(-1)
        def basis(k):
            a = z[k].astype(np.float32)
            return a * z[k + "_scale"] if k + "_scale" in z.files else a
        self.w_shp = basis("bfm/w_shp")
        self.w_exp = basis("bfm/w_exp")
        self.tri = z["bfm/tri"].astype(np.int64)
        self.keypoints = z["bfm/keypoints"].astype(np.int64)
        self.mean = z["ms/mean"].astype(np.float32)
        self.std = z["ms/std"].astype(np.float32)

    def bn(self, x, name):
        w = self.w
        g, b = w[name + ".weight"], w[name + ".bias"]
        m, v = w[name + ".running_mean"], w[name + ".running_var"]
        s = g / np.sqrt(v + 1e-5)
        return x * s + (b - m * s)

    @staticmethod
    def _pad(x):
        return np.pad(x, ((1, 1), (1, 1), (0, 0)))

    def dw(self, x, k, stride):
        """3x3 dybdevis konvolusjon (HWC)."""
        H, W, C = x.shape
        p = self._pad(x)
        Ho, Wo = (H + 2 - 3) // stride + 1, (W + 2 - 3) // stride + 1
        out = np.zeros((Ho, Wo, C), np.float32)
        kk = k[:, 0]  # C,3,3
        for dy in range(3):
            for dx in range(3):
                out += p[dy:dy + stride * Ho:stride, dx:dx + stride * Wo:stride, :] * kk[:, dy, dx]
        return out

    def conv1(self, x):
        k = self.w["conv1.weight"]  # 32,3,3,3
        H, W, _ = x.shape
        p = self._pad(x)
        Ho, Wo = (H - 1) // 2 + 1, (W - 1) // 2 + 1
        cols = np.stack([p[dy:dy + 2 * Ho:2, dx:dx + 2 * Wo:2, :] for dy in range(3) for dx in range(3)], 2)
        # cols: Ho,Wo,9,3 ; k -> 9,3,32
        kk = k.transpose(2, 3, 1, 0).reshape(9, 3, -1)
        return np.einsum("hwkc,kco->hwo", cols, kk, optimize=True)

    def forward(self, img):
        """img: 120x120x3 float (BGR, normalisert)."""
        x = np.maximum(self.bn(self.conv1(img), "bn1"), 0)
        for b in BLOCKS:
            x = self.dw(x, self.w[b + ".conv_dw.weight"], 2 if b in STRIDE2 else 1)
            x = np.maximum(self.bn(x, b + ".bn_dw"), 0)
            k = self.w[b + ".conv_sep.weight"][:, :, 0, 0]  # out,in
            x = x @ k.T
            x = np.maximum(self.bn(x, b + ".bn_sep"), 0)
        x = x.mean((0, 1))
        return x @ self.w["fc.weight"].T + self.w["fc.bias"]


def model() -> _Model:
    global _MODEL
    if _MODEL is None:
        _MODEL = _Model()
    return _MODEL


def _crop(img: np.ndarray, roi):
    h, w = img.shape[:2]
    sx, sy, ex, ey = [int(round(v)) for v in roi]
    res = np.zeros((ey - sy, ex - sx, 3), np.uint8)
    x0, y0, x1, y1 = max(sx, 0), max(sy, 0), min(ex, w), min(ey, h)
    if x1 > x0 and y1 > y0:
        res[y0 - sy:y1 - sy, x0 - sx:x1 - sx] = img[y0:y1, x0:x1]
    try:
        import cv2
        return cv2.resize(res, (SIZE, SIZE), interpolation=cv2.INTER_LINEAR)
    except ImportError:
        from PIL import Image
        return np.asarray(Image.fromarray(res).resize((SIZE, SIZE), Image.BILINEAR))


def _roi_from_pts(pts):
    x0, y0 = pts.min(0)
    x1, y1 = pts.max(0)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    r = max(x1 - x0, y1 - y0) / 2
    ll = np.sqrt(2) * 2 * r
    return [cx - ll / 2, cy - ll / 2, cx + ll / 2, cy + ll / 2]


def _parse(param):
    R_ = param[:12].reshape(3, 4)
    return R_[:, :3], R_[:, 3:], param[12:52], param[52:62]


def fit(photo, landmarks_px: np.ndarray, iters: int = 2) -> dict:
    """Kjorer 3DDFA pa fotoet. landmarks_px: (N,2) punkter i bildet (f.eks. MediaPipe)
    brukes til a beskjaere ansiktet. Returnerer parametre og 3D-punkter."""
    m = model()
    rgb = np.asarray(photo.convert("RGB"))
    bgr = rgb[:, :, ::-1].copy()
    roi = _roi_from_pts(np.asarray(landmarks_px, float)[:, :2])
    for it in range(iters):
        inp = (_crop(bgr, roi).astype(np.float32) - 127.5) / 128.0
        param = m.forward(inp) * m.std + m.mean
        if it < iters - 1:
            # andre runde: beskjaer etter 3DDFA sine egne 68 punkter (slik originalen gjor)
            v = image_vertices(param, roi, m.keypoints)
            roi = _roi_from_pts(v[:, :2])
    R, off, a_shp, a_exp = _parse(param)
    return {"param": param, "roi": roi, "R": R, "offset": off, "shape": a_shp, "exp": a_exp}


def image_vertices(param, roi, idx=None, expression=True) -> np.ndarray:
    """BFM-punktene i bildekoordinater (x, y piksler, z i piksler)."""
    m = model()
    R, off, a_shp, a_exp = _parse(param)
    if not expression:
        a_exp = a_exp * 0
    if idx is None:
        base = m.u + m.w_shp @ a_shp + m.w_exp @ a_exp
    else:
        rows = idx   # flate indekser (x,y,z per punkt etter hverandre)
        base = m.u[rows] + m.w_shp[rows] @ a_shp + m.w_exp[rows] @ a_exp
    pts = R @ base.reshape(3, -1, order="F") + off
    pts[0] -= 1
    pts[2] -= 1
    pts[1] = SIZE - pts[1]
    sx, sy, ex, ey = roi
    s = ((ex - sx) / SIZE + (ey - sy) / SIZE) / 2
    pts[0] = pts[0] * (ex - sx) / SIZE + sx
    pts[1] = pts[1] * (ey - sy) / SIZE + sy
    pts[2] *= s
    return pts.T.astype(np.float32)


def neutral_shape(res: dict, with_expression: bool = False) -> np.ndarray:
    """Personens form uten hodestilling (og uten uttrykk/smil): (N,3), x hoyre, y opp, z frem,
    i BFM-enheter (ca. mm)."""
    m = model()
    base = m.u + m.w_shp @ res["shape"]
    if with_expression:
        base = base + m.w_exp @ res["exp"]
    return base.reshape(3, -1, order="F").T.astype(np.float32)


def depth_at(res: dict, pts_px: np.ndarray, grid: int = 512, return_xy: bool = False):
    """3DDFA-dybden (z i piksler, storre = naermere kamera) og ansiktsdekning i punktene
    pts_px (N,2). Rasteriserer BFM-flaten med z-buffer, sa bare den synlige flaten brukes."""
    import render3d
    m = model()
    V = image_vertices(res["param"], res["roi"])
    sx, sy, ex, ey = res["roi"]
    k = grid / max(ex - sx, ey - sy)
    xy = np.column_stack([(V[:, 0] - sx) * k, (V[:, 1] - sy) * k]).astype(np.float32)
    F = m.tri.T if m.tri.shape[0] == 3 else m.tri
    V0 = image_vertices(res["param"], res["roi"], expression=False)   # samme person uten smil/uttrykk
    attrs = np.column_stack([V[:, 2], V0[:, 0], V0[:, 1]]).astype(np.float32)
    att, zb, cov = render3d.rasterize(xy, V[:, 2], F, attrs, (grid, grid))
    p = (np.asarray(pts_px, float)[:, :2] - [sx, sy]) * k
    s3 = render3d.sample(np.where(cov[..., None], att, np.nan).astype(np.float32), p[:, 0], p[:, 1])
    ok = render3d.sample(cov[..., None].astype(np.float32), p[:, 0], p[:, 1])[:, 0] > 0.99
    ok = ok & ~np.isnan(s3).any(1)
    if return_xy:
        return s3[:, 0], ok, s3[:, 1:3]
    return s3[:, 0], ok


def _fill(vals, ok, P):
    """Verdier for punkter utenfor 3DDFA-flaten: vektet snitt av de 6 naermeste."""
    out = vals.copy()
    Pok, vok = P[ok], vals[ok]
    for i in np.where(~ok)[0]:
        dd = np.linalg.norm(Pok - P[i], axis=1)
        nn = np.argsort(dd)[:6]
        w = 1.0 / (dd[nn] + 1e-3)
        out[i] = (vok[nn] * w[:, None]).sum(0) / w.sum() if vals.ndim == 2 else (vok[nn] * w).sum() / w.sum()
    return out


def _smooth01(t):
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


STABLE_MP = [33, 133, 362, 263, 168, 6, 197, 1]   # oyekroker + neserygg: felles referanse


def yaw_deg(res: dict) -> float:
    """Hvor mye hodet er vridd i bildet (grader, fortegn = retning)."""
    R = res["R"] / np.linalg.norm(res["R"][0])
    return float(np.degrees(np.arcsin(np.clip(-R[2, 0], -1, 1))))


def combine_shapes(res: dict, extra_photos, log=None, max_yaw: float = 55.0) -> dict:
    """Flere bilder av samme person (rett forfra, litt skjevt, fra siden): 3D-modellen
    leser formen i hvert bilde, og snittet brukes. Bilder tatt litt fra siden viser dybden
    (nese, kinn, hake) mye bedre enn bildet forfra, og snittet fjerner tilfeldige feil."""
    import autopoints
    shapes, weights, used = [res["shape"]], [1.0], []
    for k, img in enumerate(extra_photos or []):
        try:
            lm = autopoints.dense_front(img)
            if lm is None:
                if log:
                    log(f"Ekstra bilde {k + 1}: fant ikke ansiktet - hoppes over.")
                continue
            r = fit(img, lm[:, :2])
            y = yaw_deg(r)
            if abs(y) > max_yaw:
                if log:
                    log(f"Ekstra bilde {k + 1}: for mye fra siden ({y:.0f} grader) - hoppes over.")
                continue
            # bilder litt fra siden (15-45 grader) teller mest: der synes dybden
            w = 1.0 + 1.0 * np.clip((abs(y) - 8) / 20, 0, 1)
            shapes.append(r["shape"])
            weights.append(w)
            used.append(f"{y:+.0f}")
        except Exception as e:  # noqa: BLE001
            if log:
                log(f"Ekstra bilde {k + 1} feilet: {e}")
    if len(shapes) == 1:
        return res
    w = np.array(weights)[:, None]
    mean = (np.array(shapes) * w).sum(0) / w.sum()
    out = dict(res)
    out["shape"] = mean.astype(np.float32)
    p = res["param"].copy()
    p[12:52] = mean
    out["param"] = p
    if log:
        log(f"3D-form fra {len(shapes)} bilder (vinkler: 0, {', '.join(used)} grader).")
    return out


def improve_depth(photo, mesh: np.ndarray, amount: float = 1.0, width: float = 0.6, log=None,
                  extra_photos=None, use_mica: bool = True) -> np.ndarray:
    """3D-modellen (3DDFA) forbedrer MediaPipe-punktene:
    - dybden (z) byttes med 3DDFA-dybden (glir tilbake til MediaPipe ved orene)
    - bredde/omriss (x, y) av kinn, kjeve og hake trekkes mot 3D-modellens form uten
      smil/uttrykk (width = hvor mye). Oyne, nese og munn beholder MediaPipe-plasseringen."""
    mesh = np.asarray(mesh, float).copy()
    if not available() or (amount <= 0 and width <= 0):
        return mesh
    mz = _mica_depth(photo, mesh, extra_photos, log) if use_mica else None
    if mz is not None:
        z, ok, xy0 = mz
        return _apply_depth(mesh, z, ok, xy0, amount, width, ok_xy=np.ones(len(mesh), bool))
    res = fit(photo, mesh[:, :2])
    # speilvendt fotoforfra er et "gratis" ekstra bilde: 3D-modellens form fra ett bilde
    # varierer mye (speilet bilde gir 40-70 % annen form), snittet er mye stabilere
    from PIL import ImageOps
    res = combine_shapes(res, [ImageOps.mirror(photo.convert("RGB"))] + list(extra_photos or []), log)
    z, ok, xy0 = depth_at(res, mesh[:, :2], return_xy=True)
    if ok.sum() < 100:
        if log:
            log("3D-modellen fant ikke ansiktet - bruker vanlig form.")
        return mesh
    return _apply_depth(mesh, z, ok, xy0, amount, width)


def _mica_depth(photo, mesh, extra_photos, log):
    """MICA (personlig hodeform fra ansiktsgjenkjenning): dybde og omriss. None hvis ikke tilgjengelig."""
    try:
        import mica
        if not mica.available():
            return None
        import autopoints
        items = [(photo, mesh)]
        for img in extra_photos or []:
            lm = autopoints.dense_front(img)
            if lm is not None:
                items.append((img, lm))
        code, V = mica.shape_from_photos(items, log)
        pose = mica.fit_pose(V, mesh)
        z, ok, _ = mica.depth_at(V, pose, mesh[:, :2])
        if ok.sum() < 100:
            return None
        # omriss: hvor hvert MediaPipe-punkt ligger pa MICA-hodet (samme sted i ansiktet)
        xy0 = mica.project(V, pose)[mica.mp_index(), :2]
        return z, ok, xy0
    except Exception as e:  # noqa: BLE001 - MICA er et tillegg; ellers brukes 3DDFA
        if log:
            log(f"MICA feilet ({e}) - bruker 3DDFA.")
        return None


def _apply_depth(mesh, z, ok, xy0, amount, width, ok_xy=None):
    mesh = mesh.copy()
    P = mesh[:, :2]
    c = mesh[[33, 263, 1, 152], :2].mean(0)
    half = max(np.ptp(mesh[:, 0]) / 2, 1.0)
    rx = np.abs(mesh[:, 0] - c[0]) / half
    # --- dybde ---
    d = np.zeros(len(mesh))
    d[ok] = -z[ok] - mesh[ok, 2]
    d = _fill(d, ok, P)
    d = d - d[1]
    edge = 1 - _smooth01((rx - 0.55) / 0.3)
    mesh[:, 2] += amount * d * edge
    # --- bredde / omriss ---
    if width > 0:
        okx = ok if ok_xy is None else ok_xy
        dxy = np.zeros((len(mesh), 2))
        dxy[okx] = xy0[okx] - P[okx]
        dxy = _fill(dxy, okx, P)
        dxy -= np.median(dxy[[i for i in STABLE_MP if okx[i]] or [1]], 0)
        # bare utover i ansiktet (kinn, kjeve, hake), ikke oyne/nese/munn
        ry = (mesh[:, 1] - c[1]) / half
        outer = np.maximum(_smooth01((rx - 0.35) / 0.35), _smooth01((ry - 0.55) / 0.3))
        mesh[:, :2] += width * dxy * outer[:, None]
    return mesh
