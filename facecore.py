"""
facecore.py - kjernen i facecreatoren (ingen GUI).

Gjor dette:
  1. Tar et portrettbilde (foto) og en basis-ansiktstekstur fra spillet (template,
     f.eks. face_bsm_alp.dds fra en eksisterende spiller).
  2. Bruker landemerker (oyne, nese, munn, hake ...) klikket i begge bildene.
  3. Warper fotoet inn i teksturens UV-layout med stykkevis affin warp
     (Delaunay-triangler).
  4. Fargematcher fotoet mot templaten (eller omvendt), lager en myk maske
     og blander dem.
  5. Eksporterer PNG (forhandsvisning) og DDS (DXT5/BC3) i templatens storrelse.

Kun gratis avhengigheter: Pillow + numpy.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

# Rekkefolgen landemerkene klikkes i. Samme rekkefolge i foto og template.
# "venstre"/"hoyre" = slik DU ser bildet (ikke spillerens venstre).
LANDMARKS = [
    "Panne midt (ved harfestet)",
    "Ytre ende venstre oyenbryn",
    "Ytre ende hoyre oyenbryn",
    "Venstre oye - ytre krok",
    "Venstre oye - indre krok",
    "Hoyre oye - indre krok",
    "Hoyre oye - ytre krok",
    "Neserot (mellom oynene)",
    "Nesetupp",
    "Venstre neseborr",
    "Hoyre neseborr",
    "Venstre munnvik",
    "Hoyre munnvik",
    "Overleppe midt",
    "Underleppe midt",
    "Hakebunn (nederste punkt pa haka)",
    "Venstre kjeve (under ore)",
    "Hoyre kjeve (under ore)",
    "Venstre oye - overlokk midt (kanten mot oyet)",
    "Venstre oye - underlokk midt (kanten mot oyet)",
    "Hoyre oye - overlokk midt (kanten mot oyet)",
    "Hoyre oye - underlokk midt (kanten mot oyet)",
]
N_LANDMARKS = len(LANDMARKS)


# ----------------------------------------------------------------------------
# Delaunay (Bowyer-Watson) - liten egen implementasjon, slipper scipy
# ----------------------------------------------------------------------------
def delaunay(points: np.ndarray) -> list[tuple[int, int, int]]:
    pts = [tuple(map(float, p)) for p in points]
    n = len(pts)
    minx, miny = np.min(points, axis=0)
    maxx, maxy = np.max(points, axis=0)
    d = max(maxx - minx, maxy - miny) * 20 + 1
    cx, cy = (minx + maxx) / 2, (miny + maxy) / 2
    pts += [(cx - d, cy - d), (cx + d, cy - d), (cx, cy + d)]
    tris = [(n, n + 1, n + 2)]

    def circum(t):
        (ax, ay), (bx, by), (qx, qy) = pts[t[0]], pts[t[1]], pts[t[2]]
        dd = 2 * (ax * (by - qy) + bx * (qy - ay) + qx * (ay - by))
        if abs(dd) < 1e-12:
            return (0.0, 0.0, float("inf"))
        ux = ((ax**2 + ay**2) * (by - qy) + (bx**2 + by**2) * (qy - ay) + (qx**2 + qy**2) * (ay - by)) / dd
        uy = ((ax**2 + ay**2) * (qx - bx) + (bx**2 + by**2) * (ax - qx) + (qx**2 + qy**2) * (bx - ax)) / dd
        return (ux, uy, (ax - ux) ** 2 + (ay - uy) ** 2)

    for i in range(n):
        px, py = pts[i]
        bad = []
        for t in tris:
            ux, uy, r2 = circum(t)
            if (px - ux) ** 2 + (py - uy) ** 2 < r2:
                bad.append(t)
        edges = {}
        for t in bad:
            for e in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])):
                k = tuple(sorted(e))
                edges[k] = edges.get(k, 0) + 1
        tris = [t for t in tris if t not in bad]
        for (a, b), c in edges.items():
            if c == 1:
                tris.append((a, b, i))
    return [t for t in tris if max(t) < n]


# ----------------------------------------------------------------------------
# Warp
# ----------------------------------------------------------------------------
def _affine(src_tri: np.ndarray, dst_tri: np.ndarray) -> np.ndarray:
    """2x3 matrise som mapper dst-punkter -> src-punkter."""
    A = np.hstack([dst_tri, np.ones((3, 1))])
    return np.linalg.solve(A, src_tri).T  # (2,3)


def _bilinear(img: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    x = np.clip(x, 0, w - 1.001)
    y = np.clip(y, 0, h - 1.001)
    x0, y0 = x.astype(int), y.astype(int)
    fx, fy = (x - x0)[:, None], (y - y0)[:, None]
    a = img[y0, x0]
    b = img[y0, x0 + 1]
    c = img[y0 + 1, x0]
    d = img[y0 + 1, x0 + 1]
    return a * (1 - fx) * (1 - fy) + b * fx * (1 - fy) + c * (1 - fx) * fy + d * fx * fy


def warp_piecewise(src: np.ndarray, src_pts: np.ndarray, dst_pts: np.ndarray,
                   out_size: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """Warper src (H,W,3 float) slik at src_pts havner pa dst_pts.
    Returnerer (bilde, dekningsmaske 0/1) i out_size (w,h)."""
    w, h = out_size
    out = np.zeros((h, w, src.shape[2]), dtype=np.float32)
    cover = np.zeros((h, w), dtype=np.float32)
    for tri in delaunay(dst_pts):
        d = dst_pts[list(tri)].astype(np.float64)
        s = src_pts[list(tri)].astype(np.float64)
        x0, y0 = np.floor(d.min(0)).astype(int)
        x1, y1 = np.ceil(d.max(0)).astype(int)
        x0, y0 = max(x0, 0), max(y0, 0)
        x1, y1 = min(x1, w - 1), min(y1, h - 1)
        if x1 < x0 or y1 < y0:
            continue
        ys, xs = np.mgrid[y0:y1 + 1, x0:x1 + 1]
        xs, ys = xs.ravel() + 0.5, ys.ravel() + 0.5
        # barysentrisk test
        T = np.array([[d[0, 0] - d[2, 0], d[1, 0] - d[2, 0]],
                      [d[0, 1] - d[2, 1], d[1, 1] - d[2, 1]]])
        if abs(np.linalg.det(T)) < 1e-9:
            continue
        Ti = np.linalg.inv(T)
        l12 = Ti @ np.vstack([xs - d[2, 0], ys - d[2, 1]])
        l3 = 1 - l12.sum(0)
        inside = (l12[0] >= -1e-6) & (l12[1] >= -1e-6) & (l3 >= -1e-6)
        if not inside.any():
            continue
        xs, ys = xs[inside], ys[inside]
        M = _affine(s, d)
        sx = M[0, 0] * xs + M[0, 1] * ys + M[0, 2]
        sy = M[1, 0] * xs + M[1, 1] * ys + M[1, 2]
        ix, iy = (xs - 0.5).astype(int), (ys - 0.5).astype(int)
        out[iy, ix] = _bilinear(src, sx, sy)
        cover[iy, ix] = 1.0
    return out, cover


# ----------------------------------------------------------------------------
# Farge og maske
# ----------------------------------------------------------------------------
def _to_lab_like(rgb: np.ndarray) -> np.ndarray:
    """Enkel dekorrelert fargerom (YCbCr) - holder for hudtone-matching."""
    m = np.array([[0.299, 0.587, 0.114],
                  [-0.168736, -0.331264, 0.5],
                  [0.5, -0.418688, -0.081312]])
    return rgb @ m.T


def _from_lab_like(ycc: np.ndarray) -> np.ndarray:
    m = np.array([[1.0, 0.0, 1.402],
                  [1.0, -0.344136, -0.714136],
                  [1.0, 1.772, 0.0]])
    return ycc @ m.T


def color_transfer(img: np.ndarray, ref: np.ndarray, mask_img: np.ndarray,
                   mask_ref: np.ndarray, amount: float = 1.0) -> np.ndarray:
    """Flytter img sin fargefordeling (innenfor mask_img) mot ref (innenfor mask_ref)."""
    a = _to_lab_like(img)
    b = _to_lab_like(ref)
    mi, mr = mask_img > 0.5, mask_ref > 0.5
    if mi.sum() < 10 or mr.sum() < 10:
        return img
    out = a.copy()
    for c in range(3):
        ma, sa = a[..., c][mi].mean(), a[..., c][mi].std() + 1e-6
        mb, sb = b[..., c][mr].mean(), b[..., c][mr].std() + 1e-6
        # begrens kontrastendring sa detaljer (oyne, munn) ikke viskes ut
        ratio = float(np.clip(sb / sa, 0.8, 1.25))
        moved = (a[..., c] - ma) * ratio + mb
        out[..., c] = a[..., c] * (1 - amount) + moved * amount
    return np.clip(_from_lab_like(out), 0, 1)


def soft_mask(cover: np.ndarray, shrink_px: int, feather_px: int) -> np.ndarray:
    im = Image.fromarray((cover * 255).astype(np.uint8), "L")
    if shrink_px > 0:
        im = im.filter(ImageFilter.MinFilter(shrink_px * 2 + 1))
    if feather_px > 0:
        im = im.filter(ImageFilter.GaussianBlur(feather_px))
    m = np.asarray(im, dtype=np.float32) / 255.0
    # bare innenfor dekket omrade (ellers blandes svarte piksler inn i kanten)
    m = np.clip(2.0 * m - 1.0, 0, 1) * cover
    return m * m * (3 - 2 * m)  # smoothstep


def _blur(arr: np.ndarray, r: float) -> np.ndarray:
    """Rask, myk lavpass: krymp (BOX) og forstorr igjen (BICUBIC), per kanal."""
    chans = arr if arr.ndim == 3 else arr[..., None]
    h, w = chans.shape[:2]
    f = max(1.0, r / 2.0)
    sw, sh = max(2, int(w / f)), max(2, int(h / f))
    out = []
    for c in np.moveaxis(chans, -1, 0):
        im = Image.fromarray(np.ascontiguousarray(c, dtype=np.float32), "F")
        out.append(np.asarray(im.resize((sw, sh), Image.BOX).resize((w, h), Image.BICUBIC)))
    res = np.stack(out, -1)
    return res if arr.ndim == 3 else res[..., 0]


def edge_correction(warped, base, cover, mask, radius=30.0, amount=0.8):
    """Lavfrekvent fargekorreksjon: nær kanten folger fotoet bakgrunnens farge,
    mens detaljene (porer, skjegg ...) beholdes. Fjerner synlig skjot."""
    c = cover[..., None]
    wsum = _blur(cover, radius)[..., None] + 1e-4
    low_w = _blur(warped * c, radius) / wsum
    low_b = _blur(base * c, radius) / wsum
    weight = np.clip(2.0 * (1.0 - mask), 0, 1)[..., None] * amount
    return np.clip(warped + (low_b - low_w) * weight, 0, 1)


def neutralize(rgb: np.ndarray, alpha: np.ndarray, amount: float) -> np.ndarray:
    """Fjerner mellomstore former i malens hud (folder, dobbelthake, rynker, skygger),
    men beholder fine detaljer (porer) og den jevne fargen. Haret (alfa) beholdes."""
    h = rgb.shape[0]
    fine = rgb - _blur(rgb, max(2.0, h / 400))          # porer og fine detaljer
    smooth = _blur(rgb, h / 25)                          # bare jevn fargeflate
    flat = np.clip(smooth + fine, 0, 1)
    k = (amount * (1.0 - alpha))[..., None]
    return rgb * (1 - k) + flat * k


def remove_beard(rgb: np.ndarray, alpha: np.ndarray, template_pts, amount: float):
    """Fjerner skjegg/bart fra malen. Spillet farger alfa-omradet (har-masken) med
    harfargen, sa skjegg i malens alfa blir synlig selv om fotoet dekker huden.
    Alt under oyelinja tas bort (brynene og haret over ligger hoyere)."""
    p = np.asarray(template_pts, dtype=np.float32)
    h = rgb.shape[0]
    eye_y = p[3:7, 1].mean()
    mouth_y = p[13, 1]
    d = max(mouth_y - eye_y, h * 0.05)
    y = np.arange(h, dtype=np.float32)[:, None]
    t = np.clip((y - (eye_y + 0.30 * d)) / (0.30 * d), 0, 1)
    # bare mellom kjevepunktene (16, 17), sa haret bak orene/i nakken beholdes
    x = np.arange(rgb.shape[1], dtype=np.float32)[None, :]
    xl, xr = min(p[16, 0], p[17, 0]), max(p[16, 0], p[17, 0])
    u = np.clip(1 - np.maximum(xl - x, x - xr) / (0.3 * d), 0, 1)
    zone = (t * t * (3 - 2 * t)) * (u * u * (3 - 2 * u))
    r = np.clip(alpha * zone * amount, 0, 1)
    w = np.clip((1.0 - alpha) * (1.0 - 0.9 * zone) + 1e-4, 0, 1)
    skin = _blur(rgb * w[..., None], h / 20) / (_blur(w, h / 20)[..., None] + 1e-6)
    fine = rgb - _blur(rgb, max(2.0, h / 400))
    skin = np.clip(skin + fine * 0.5, 0, 1)
    return rgb * (1 - r[..., None]) + skin * r[..., None], alpha * (1 - r)


def adjust(img: np.ndarray, brightness=0.0, contrast=1.0, saturation=1.0) -> np.ndarray:
    ycc = _to_lab_like(img)
    ycc[..., 0] = (ycc[..., 0] - 0.5) * contrast + 0.5 + brightness
    ycc[..., 1:] *= saturation
    return np.clip(_from_lab_like(ycc), 0, 1)


# ----------------------------------------------------------------------------
# Hovedfunksjon
# ----------------------------------------------------------------------------
@dataclass
class Settings:
    blend: float = 1.0           # 0..1 hvor mye av fotoet som brukes
    feather: int = 35            # myk kant, px (i templatens oppløsning)
    shrink: int = 6              # krymp maske innover, px
    color_mode: str = "photo_to_template"  # / "template_to_photo" / "none"
    color_amount: float = 0.85
    brightness: float = 0.0
    contrast: float = 1.0
    saturation: float = 1.0
    keep_template_alpha: bool = True
    edge_fix: float = 0.8        # 0..1 jevner ut fargeovergangen mot kanten
    neutralize: float = 0.5      # 0..1 fjerner malens egne rynker/folder/skygger utenfor fotoet
    remove_beard: float = 1.0    # 0..1 fjerner malens skjegg/bart (alfa + farge) under oyelinja


@dataclass
class Project:
    photo_path: str = ""
    template_path: str = ""
    photo_pts: list = field(default_factory=list)     # [[x,y], ...] i foto-pikselkoord
    template_pts: list = field(default_factory=list)  # [[x,y], ...] i template-pikselkoord
    player_id: str = "000000"
    settings: Settings = field(default_factory=Settings)
    side_path: str = ""
    side_pts: list = field(default_factory=list)       # profilpunkter (shape.PROFILE_LANDMARKS)
    shape: dict = field(default_factory=dict)          # shape.ShapeSettings som dict
    photo_rotation: int = 0                            # kvart-omdreininger mot klokka
    side_rotation: int = 0
    hair_color: list = None                            # [r, g, b] eller None

    def save(self, path: str | Path):
        Path(path).write_text(json.dumps(asdict(self), indent=2, ensure_ascii=False), encoding="utf-8")

    @staticmethod
    def load(path: str | Path) -> "Project":
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        s = Settings(**d.pop("settings", {}))
        return Project(settings=s, **d)


def save_template_points(path, pts):
    Path(path).write_text(json.dumps({"template_pts": pts}, indent=2), encoding="utf-8")


def load_template_points(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))["template_pts"]


def pad_template_points(pts):
    """Eldre punktfiler (18 punkter) fylles ut med standardpunkter for oyelokkene."""
    pts = [list(p) for p in pts]
    if len(pts) < N_LANDMARKS:
        default = load_template_points(Path(__file__).with_name("default_template_points_pes21.json"))
        pts += default[len(pts):N_LANDMARKS]
    return pts


def augment_points(pts) -> np.ndarray:
    """Legger til avledede punkter (samme regel i foto og template):
    - ekstra punkter langs oyelokkene, sa oyekurven folges (ikke rette streker)
    - en ytre ring litt utenfor ansiktet, sa kinn og panne ogsa dekkes"""
    p = np.array(pts, float)
    extra = []
    if len(p) >= 22:
        for outer, inner, up, low in ((3, 4, 18, 19), (6, 5, 20, 21)):
            a, b = p[outer], p[inner]
            mid = (a + b) / 2
            for lid in (up, low):
                off = p[lid] - mid
                for t in (0.25, 0.75):
                    extra.append(a + (b - a) * t + off * 4 * t * (1 - t))
    c = p[[3, 4, 5, 6, 8, 13, 14]].mean(0)
    ring = [(p[0], 1.0), (p[1], 1.12), (p[2], 1.12), (p[16], 1.1), (p[17], 1.1), (p[15], 1.04),
            ((p[1] + p[16]) / 2, 1.12), ((p[2] + p[17]) / 2, 1.12),
            ((p[16] + p[15]) / 2, 1.08), ((p[17] + p[15]) / 2, 1.08),
            ((p[0] + p[1]) / 2, 1.06), ((p[0] + p[2]) / 2, 1.06)]
    for q, k in ring:
        extra.append(c + (q - c) * k)
    return np.vstack([p, np.array(extra)]) if extra else p


MAX_TEX = 2048   # storre maler (4096) skaleres ned - fotoet har uansett ikke mer detalj


def load_rgba(path: str) -> Image.Image:
    if str(path).lower().endswith(".ftex"):
        from ftex import ftex_to_image
        img = ftex_to_image(path)
    else:
        img = Image.open(path).convert("RGBA")
    if max(img.size) > MAX_TEX:
        f = MAX_TEX / max(img.size)
        size = (max(4, int(img.width * f)), max(4, int(img.height * f)))
        rgb = img.convert("RGB").resize(size, Image.LANCZOS)
        a = img.getchannel("A").resize(size, Image.LANCZOS)
        img = Image.merge("RGBA", (*rgb.split(), a))
    return img


def fill_holes(img: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Fyller piksler uten data (utenfor modellens trekanter) med naboenes farge."""
    out = img.copy()
    v = valid.astype(np.float32)
    h = img.shape[0]
    filled = valid.copy()
    for r in (h / 256, h / 64, h / 16, h / 4):
        num = _blur(img * v[..., None], r)
        den = _blur(v, r)[..., None]
        ok = (den[..., 0] > 0.05) & ~filled
        out[ok] = (num / np.maximum(den, 1e-6))[ok]
        filled |= ok
    return out


def skin_tone_spread(photo: np.ndarray, base: np.ndarray, mask: np.ndarray, amount: float) -> np.ndarray:
    """Lavfrekvent forskjell (foto - mal) inne i fotoomradet, utvidet jevnt til hele hodet."""
    h = photo.shape[0]
    w = (np.clip(mask, 0, 1) > 0.6).astype(np.float32)
    if w.sum() < 100:
        return np.zeros_like(base)
    d = photo - base
    out = np.zeros_like(base)
    acc = np.zeros(base.shape[:2], np.float32)
    # flere skalaer: naer fotoet folger korreksjonen lokalt, langt unna blir den et snitt
    for r, wt in ((h / 16, 1.0), (h / 6, 1.0), (h / 2, 1.0)):
        num = _blur(d * w[..., None], r)
        den = _blur(w, r)[..., None]
        conf = np.clip(den / 0.25, 0, 1)
        out += (num / np.maximum(den, 1e-4)) * conf * wt
        acc += conf[..., 0] * wt
    out /= np.maximum(acc, 1e-4)[..., None]
    gmean = (d * w[..., None]).sum((0, 1)) / w.sum()
    far = np.clip(1 - acc / 1.0, 0, 1)[..., None]
    out = out * (1 - far) + gmean * far
    return out * amount * (1 - mask[..., None])


def dense_mask(cover: np.ndarray, feather_px: int) -> np.ndarray:
    """Maske for presis modus: tetter sma hull (innsiden av leppene, neseborene),
    og myker opp kanten litt."""
    im = Image.fromarray((np.clip(cover, 0, 1) * 255).astype(np.uint8), "L")
    size = im.size
    small = im.resize((512, 512), Image.BILINEAR)   # raskt ogsa for 2048-teksturer
    closed = small.filter(ImageFilter.MaxFilter(13)).filter(ImageFilter.MinFilter(13)).resize(size, Image.BILINEAR)
    m = np.maximum(np.asarray(closed, np.float32) / 255.0, cover)
    if feather_px > 0:
        m = np.asarray(Image.fromarray((m * 255).astype(np.uint8), "L").filter(
            ImageFilter.GaussianBlur(max(1.0, feather_px * 0.25 * cover.shape[0] / 1024))), np.float32) / 255.0
    return m * m * (3 - 2 * m)


def build_face(photo: Image.Image, template: Image.Image, photo_pts, template_pts,
               s: Settings, projected=None) -> tuple[Image.Image, Image.Image]:
    """Returnerer (ferdig tekstur RGBA, maske L).
    projected = (foto pa UV HxWx3, dekning HxW) fra dense.Fit.project_texture (presis modus)."""
    if projected is None and (len(photo_pts) != N_LANDMARKS or len(template_pts) != N_LANDMARKS):
        raise ValueError(f"Trenger {N_LANDMARKS} punkter i begge bildene.")
    tw, th = template.size
    tmpl = np.asarray(template, dtype=np.float32) / 255.0
    t_rgb, t_a = tmpl[..., :3], tmpl[..., 3]
    no_mask = float(t_a.min()) > 0.98   # malen har ingen har-maske i alfa (f.eks. DXT1)
    if no_mask:
        t_a = np.zeros_like(t_a)
    if s.remove_beard > 0:
        t_rgb, t_a = remove_beard(t_rgb, t_a, template_pts, s.remove_beard)
    ph = np.asarray(photo.convert("RGB"), dtype=np.float32) / 255.0

    if projected is not None:
        warped, cover = projected
        warped = fill_holes(warped, warped.sum(-1) > 1e-6)
        warped = adjust(warped, s.brightness, s.contrast, s.saturation)
        mask = dense_mask(cover, s.feather) * s.blend
        cover = (mask > 0.02).astype(np.float32)
    else:
        warped, cover = warp_piecewise(ph, augment_points(photo_pts), augment_points(template_pts), (tw, th))
        warped = adjust(warped, s.brightness, s.contrast, s.saturation)
        mask = soft_mask(cover, s.shrink, s.feather) * s.blend

    base = t_rgb
    if s.color_mode == "photo_to_template":
        warped = color_transfer(warped, t_rgb, cover, cover, s.color_amount)
    elif s.color_mode == "template_to_photo":
        # farg hele templaten (hals, orer ...) mot spillerens hudtone
        # alfakanalen i face_bsm_alp er har/skjegg/bryn-maske (hvit = har):
        # farg bare huden, la haret beholde sin farge
        skin = 1.0 - t_a[..., None]
        base = color_transfer(t_rgb, warped, cover, cover, s.color_amount) * skin + t_rgb * (1 - skin)
        # hudtonen i fotoet (lav frekvens) spres utover hals, orer og bakhode,
        # slik at overgangen mellom foto og mal forsvinner
        base = base + skin_tone_spread(warped, base, mask, s.color_amount) * skin
        base = np.clip(base, 0, 1)

    if s.neutralize > 0:
        base = neutralize(base, t_a, s.neutralize)
    if s.edge_fix > 0:
        warped = edge_correction(warped, base, cover, mask / max(s.blend, 1e-3), amount=s.edge_fix)
    out = base * (1 - mask[..., None]) + warped * mask[..., None]
    alpha = t_a if (s.keep_template_alpha and not no_mask) else np.ones_like(t_a)
    rgba = np.dstack([out, alpha])
    img = Image.fromarray((np.clip(rgba, 0, 1) * 255 + 0.5).astype(np.uint8), "RGBA")
    return img, Image.fromarray((mask * 255).astype(np.uint8), "L")


def dds_with_mips(img: Image.Image) -> bytes:
    """DXT5-DDS med full mipmap-kjede (som spillets egne filer)."""
    import io
    import struct
    levels, w, h = [], *img.size
    cur = img
    while True:
        b = io.BytesIO()
        cur.save(b, "DDS", pixel_format="DXT5")
        data = b.getvalue()
        if not levels:
            header = bytearray(data[:128])
        levels.append(data[128:])
        if w == 1 and h == 1:
            break
        w, h = max(1, w // 2), max(1, h // 2)
        # RGB og alfa skaleres hver for seg: Pillow premultipliserer RGBA ved resize,
        # og da forsvinner fargen der alfa = 0 (hele huden i face_bsm_alp!)
        rgb = img.convert("RGB").resize((w, h), Image.LANCZOS)
        a = img.getchannel("A").resize((w, h), Image.LANCZOS)
        cur = Image.merge("RGBA", (*rgb.split(), a))
    struct.pack_into("<I", header, 8, struct.unpack_from("<I", header, 8)[0] | 0x20000)   # MIPMAPCOUNT
    struct.pack_into("<I", header, 28, len(levels))
    struct.pack_into("<I", header, 108, struct.unpack_from("<I", header, 108)[0] | 0x400008)  # COMPLEX|MIPMAP
    return bytes(header) + b"".join(levels)


def export(face: Image.Image, out_dir: str | Path, player_id: str,
           template_ftex: str | None = None, tex_name: str = "face_bsm_alp") -> dict:
    """Lagrer i FL27-struktur (bekreftet mot brukerens filer):
      <ID>/sourceimages/#windx11/face_bsm_alp.ftex  (det spillet leser)
      <ID>/sourceimages/#windx11/face_bsm_alp.dds   (for redigering)
      <ID>/face_bsm_alp_preview.png
    .ftex lages bare hvis template_ftex (original face_bsm_alp.ftex) er oppgitt.
    face.fpk (form/har) kopieres ikke - bruk den fra template-spilleren."""
    from ftex import dds_to_ftex
    base = Path(out_dir) / player_id
    tex_dir = base / "sourceimages" / "#windx11"
    tex_dir.mkdir(parents=True, exist_ok=True)
    png = base / f"{tex_name}_preview.png"
    dds = tex_dir / f"{tex_name}.dds"
    face.save(png)
    dds.write_bytes(dds_with_mips(face))
    files = {"png": str(png), "dds": str(dds)}
    if template_ftex and Path(template_ftex).exists():
        ft = tex_dir / f"{tex_name}.ftex"
        dds_to_ftex(dds, template_ftex, ft)
        files["ftex"] = str(ft)
    return files


# ----------------------------------------------------------------------------
# Komplett spillermappe (tekstur + hodeform + kopier av ovrige filer)
# ----------------------------------------------------------------------------
def template_player_dir(template_tex_path: str) -> Path | None:
    """.../<ID>/sourceimages/#windx11/face_bsm_alp.dds -> .../<ID>"""
    p = Path(template_tex_path).resolve()
    if p.parent.name.lower() == "#windx11" and p.parent.parent.name.lower() == "sourceimages":
        return p.parent.parent.parent
    return None


# ----------------------------------------------------------------------------
# Harfarge
# ----------------------------------------------------------------------------
def _patch_mean(img: Image.Image, cx, cy, r) -> np.ndarray | None:
    box = (int(cx - r), int(cy - r), int(cx + r), int(cy + r))
    box = (max(box[0], 0), max(box[1], 0), min(box[2], img.width), min(box[3], img.height))
    if box[2] <= box[0] or box[3] <= box[1]:
        return None
    return np.median(np.asarray(img.convert("RGB").crop(box)).reshape(-1, 3).astype(np.float32), axis=0)


def sample_hair_color_own(photo: Image.Image, front_pts) -> tuple[int, int, int] | None:
    """Harfarge fra fotoet uten justering mot malen (Eget hode: huden kommer fra fotoet).
    Ser pa et belte over harfestet og bruker bare piksler med farge (ikke hvit vegg/skygge)."""
    if not front_pts or len(front_pts) < 9:
        return None
    p = np.array(front_pts, float)
    eye_w = np.linalg.norm(p[6] - p[3])
    x0, y0 = p[0]
    box = (int(x0 - 0.9 * eye_w), int(y0 - 0.9 * eye_w), int(x0 + 0.9 * eye_w), int(y0 - 0.25 * eye_w))
    box = (max(box[0], 0), max(box[1], 0), min(box[2], photo.width), min(box[3], photo.height))
    if box[2] <= box[0] or box[3] <= box[1]:
        return None
    a = np.asarray(photo.convert("RGB").crop(box)).reshape(-1, 3).astype(np.float32)
    mx, mn = a.max(1), a.min(1)
    sat = (mx - mn) / np.maximum(mx, 1)
    ok = (sat > 0.18) & (mx > 40)
    if ok.sum() < 50:
        return None
    a = a[ok]
    lum = a @ np.array([0.299, 0.587, 0.114], np.float32)
    c = np.median(a[lum >= np.median(lum)], axis=0)   # lyse halvdel (ikke skyggene mellom harene)
    # spillets harskygge gjor haret morkere enn i fotoet: litt lysere farge gir riktig inntrykk
    import colorsys
    h, sv, v = colorsys.rgb_to_hsv(*(c / 255.0))
    sv = min(sv * 2.0, 0.6)
    v = min(v * 1.2, 0.96)
    c = np.array(colorsys.hsv_to_rgb(h, sv, v)) * 255.0
    return tuple(int(v) for v in np.clip(c, 0, 255))


def sample_hair_color(photo: Image.Image, front_pts, template: Image.Image | None = None,
                      template_pts=None) -> tuple[int, int, int] | None:
    """Henter harfargen fra fotoet (felt over harfestet). Hvis templaten er gitt,
    justeres lysstyrken etter forskjellen i hudlysstyrke mellom foto og template,
    sa et morkt innendorsbilde ikke gir for mork harfarge."""
    if not front_pts or len(front_pts) < 9:
        return None
    p = np.array(front_pts, float)
    eye_w = np.linalg.norm(p[6] - p[3])
    hair = _patch_mean(photo, p[0, 0], p[0, 1] - 0.45 * eye_w, 0.18 * eye_w)
    if hair is None:
        return None
    if template is not None and template_pts is not None and len(template_pts) >= 9:
        t = np.array(template_pts, float)
        # kinn: mellom ytre oyekrok og nesetupp
        cheek_p = (p[3] + p[8]) / 2
        cheek_t = (t[3] + t[8]) / 2
        sp = _patch_mean(photo, cheek_p[0], cheek_p[1], 0.08 * eye_w)
        st = _patch_mean(template, cheek_t[0], cheek_t[1], 0.08 * np.linalg.norm(t[6] - t[3]))
        if sp is not None and st is not None:
            ratio = float(np.clip(st.mean() / max(sp.mean(), 1.0), 0.6, 1.8))
            hair = hair * ratio
    return tuple(int(v) for v in np.clip(hair, 0, 255))


def recolor(img_rgb: np.ndarray, target_rgb, weight: np.ndarray | None = None, strength=1.0,
            max_rel=1.6) -> np.ndarray:
    """Farger om (0..1 float RGB) til target, men beholder lys/skygge-detaljene."""
    t = np.array(target_rgb, np.float32) / 255.0
    lum = img_rgb @ np.array([0.299, 0.587, 0.114], np.float32)
    w = np.ones(lum.shape, np.float32) if weight is None else weight
    ref = (lum * w).sum() / max(w.sum(), 1e-6)
    rel = np.clip(lum / max(ref, 1e-4), 0.0, max_rel)
    out = np.clip(t[None, None, :] * rel[..., None], 0, 1)
    k = (w * strength)[..., None]
    return img_rgb * (1 - k) + out * k


def recolor_face_hair(face: Image.Image, target_rgb, photo_mask: np.ndarray | None = None,
                      template_pts=None) -> Image.Image:
    """Farger haret som er malt pa ansiktsteksturen (der alfa = har), men ikke fotoets omrade
    og ikke skjegg (bare over oyenbrynene, svakere ned mot orene)."""
    a = np.asarray(face, dtype=np.float32) / 255.0
    w = a[..., 3].copy()
    h = w.shape[0]
    tp = np.array(template_pts if template_pts else
                  load_template_points(Path(__file__).with_name("default_template_points_pes21.json")), float)
    y_full = tp[[1, 2], 1].mean()          # oyenbryn
    y_zero = tp[[16, 17], 1].mean()        # kjeve under oret
    ys = np.arange(h, dtype=np.float32)[:, None]
    t = np.clip((ys - y_full) / max(y_zero - y_full, 1.0), 0, 1)
    w *= 1.0 - t * t * (3 - 2 * t)
    if photo_mask is not None:
        w *= 1.0 - np.clip(photo_mask, 0, 1)
    rgb = recolor(a[..., :3], target_rgb, w, max_rel=1.1)   # aldri hvite flekker
    return Image.fromarray((np.dstack([rgb, a[..., 3]]) * 255 + 0.5).astype(np.uint8), "RGBA")


def recolor_hair_texture(img: Image.Image, target_rgb) -> Image.Image:
    a = np.asarray(img.convert("RGBA"), dtype=np.float32) / 255.0
    rgb = recolor(a[..., :3], target_rgb)
    return Image.fromarray((np.dstack([rgb, a[..., 3]]) * 255 + 0.5).astype(np.uint8), "RGBA")


def retarget_textures(fm, player_id: str) -> set:
    """Bytter /Assets/.../face/real/<gammel ID>/sourceimages/ til ny ID i modellen.
    Returnerer de gamle ID-ene."""
    import re
    old_ids = set()
    pat = re.compile(r"^(/Assets/.*/face/real/)([^/]+)(/sourceimages/)$")

    def fn(st):
        m = pat.match(st)
        if not m:
            return None
        old_ids.add(m.group(2))
        return f"{m.group(1)}{player_id}{m.group(3)}"
    fm.replace_strings(fn)
    return old_ids


def export_player(face: Image.Image, template_tex_path: str, out_dir, player_id: str,
                  front_pts=None, side_pts=None, shape_settings=None, template_pts=None,
                  hair_color=None, photo_mask=None, field=None, hide_beard=False,
                  recolor_face=True) -> dict:
    """Lager en ferdig mappe <out_dir>/<ID>/ som kan legges i livecpk.
    - face_bsm_alp (.ftex/.dds) fra fotoet
    - ovrige teksturer kopieres fra template-spilleren
    - #Win/face.fpk med endret face_high.fmdl og hair_high.fmdl (hvis front_pts er gitt)
    - preview/face.obj for 3D-visning (Windows 3D Viewer / Blender)"""
    import shutil
    import fmdl as fmdl_mod
    import shape as shape_mod

    src = template_player_dir(template_tex_path)
    tex_src = Path(template_tex_path).parent
    ft = tex_src / "face_bsm_alp.ftex"
    if hair_color and recolor_face:
        face = recolor_face_hair(face, hair_color, photo_mask, template_pts)
    files = export(face, out_dir, player_id, str(ft) if ft.exists() else None)
    dst = Path(out_dir) / player_id
    dst_tex = dst / "sourceimages" / "#windx11"
    # ovrige teksturer (bare .ftex - det er dem spillet leser)
    for f in tex_src.glob("*.ftex"):
        if f.stem != "face_bsm_alp":
            shutil.copy2(f, dst_tex / f.name)
    if hair_color:
        # alle fargeteksturer for haret (noen maler bruker hair_parts_bsm, andre
        # hair_parts_bsm_alp eller hair_bsm_alp) - ellers ser man ingen endring i spillet
        from ftex import dds_to_ftex, ftex_to_image
        done = []
        for hair_tex in sorted(tex_src.glob("hair*_bsm*.ftex")):
            img = recolor_hair_texture(ftex_to_image(hair_tex), hair_color)
            tmp_dds = dst_tex / (hair_tex.stem + ".dds")
            tmp_dds.write_bytes(dds_with_mips(img))
            dds_to_ftex(tmp_dds, hair_tex, dst_tex / hair_tex.name)
            tmp_dds.unlink()
            done.append(hair_tex.name)
        if done:
            files["har"] = ", ".join(done)
    if src is None or not (src / "#Win" / "face.fpk").exists():
        files["advarsel"] = "Fant ikke #Win/face.fpk ved templaten - hodeform ikke laget."
        return files
    fpk_in = src / "#Win" / "face.fpk"
    (dst / "#Win").mkdir(parents=True, exist_ok=True)
    fpk_out = dst / "#Win" / "face.fpk"
    if (src / "#Win" / "face.fpkd").exists():
        shutil.copy2(src / "#Win" / "face.fpkd", dst / "#Win" / "face.fpkd")
    files["fpk"] = str(fpk_out)
    s = shape_settings or shape_mod.ShapeSettings()
    tp = template_pts or shape_mod.load_template_pts()
    if template_pts:
        # 3D-oppslag bruker 1024-skala uansett teksturstorrelse
        tp = [[x * 1024.0 / face.width, y * 1024.0 / face.height] for x, y in template_pts]
    face_fm = fmdl_mod.Fmdl(fmdl_mod.fpk_read(fpk_in, "face_high.fmdl"))
    try:
        hair = fmdl_mod.Fmdl(fmdl_mod.fpk_read(fpk_in, "hair_high.fmdl"))
    except KeyError:
        hair = None
    make_shape = field is not None or (front_pts and len(front_pts) >= 18)
    if hide_beard:
        import dense
        beard_lm = dense.beard_reference(face_fm, tp)
        for label, fm_ in (("face", face_fm), ("har", hair)):
            if fm_ is None:
                continue
            bm = dense.beard_meshes(fm_, beard_lm, skip=None if fm_ is face_fm else ())
            dense.hide_meshes(fm_, bm)
            if bm:
                files[f"skjegg skjult ({label})"] = ", ".join(map(str, bm))
    if make_shape:
        if field is None:
            field, _, _ = shape_mod.build_field(face_fm, tp, front_pts, side_pts, s)
        shape_mod.apply_field(face_fm, field, shape_mod.rigid_meshes(face_fm))
        if hair is not None and s.affect_hair:
            shape_mod.apply_field(hair, field)
    # VIKTIG: modellen peker pa teksturmappa til en bestemt spiller-ID. Uten denne
    # endringen bruker spillet malens (eller en annen spillers) teksturer i stedet for vare.
    ref_ids = retarget_textures(face_fm, player_id)
    if hair is not None:
        ref_ids |= retarget_textures(hair, player_id)
    repl = {"face_high.fmdl": bytes(face_fm.data)}
    if hair is not None:
        repl["hair_high.fmdl"] = bytes(hair.data)
    fmdl_mod.fpk_rebuild(fpk_in, repl, fpk_out)
    # teksturer modellen trenger, men som mangler i malmappa: hent fra mappa den pekte pa
    needed = {Path(n).stem for fm_ in (face_fm, hair) if fm_ is not None
              for n, pth in fm_.texture_refs() if "/face/real/" in pth}
    missing = []
    for stem in sorted(needed):
        if (dst_tex / f"{stem}.ftex").exists():
            continue
        found = None
        for rid in ref_ids:
            c = src.parent / rid / "sourceimages" / "#windx11" / f"{stem}.ftex"
            if c.exists():
                found = c
                break
        if found:
            shutil.copy2(found, dst_tex / found.name)
        else:
            missing.append(stem)
    if missing:
        files["advarsel"] = "Fant ikke disse teksturene: " + ", ".join(missing)
    if not make_shape:
        return files
    prev = dst / "preview"
    prev.mkdir(exist_ok=True)
    face.convert("RGB").save(prev / "face_bsm_alp.png")
    shape_mod.export_obj(face_fm, prev / "face.obj", "face_bsm_alp.png", meshes=set(shape_mod.skin_meshes(face_fm)))
    files["obj"] = str(prev / "face.obj")
    return files
