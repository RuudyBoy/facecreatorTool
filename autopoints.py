"""
autopoints.py - setter punktene automatisk.

Forfra: MediaPipe Face Landmarker (gratis, Apache 2.0, kjorer lokalt).
  Modellfila (ca. 3,7 MB) lastes ned forste gang til models/face_landmarker.task.
  pip install mediapipe
Fra siden: MediaPipe finner ikke ansikter rett fra siden, sa her brukes
  silhuetten mot veggen (ansiktets kontur) til a finne panne, neserot,
  nesetupp, lepper og hake. Ytre oyekrok anslas ut fra neserot og nesetupp.

Alle punkter kan justeres etterpa i programmet.
"""
from __future__ import annotations

import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/face_landmarker/"
             "face_landmarker/float16/1/face_landmarker.task")
MODEL_PATH = Path(__file__).with_name("models") / "face_landmarker.task"

# MediaPipe-indekser for facecore.LANDMARKS (samme rekkefolge).
# "venstre" = venstre slik du ser bildet (personens hoyre side).
MP_INDEX = [
    10,        # panne (justeres opp til harfestet etterpa)
    70, 300,   # ytre ende oyenbryn
    33, 133,   # venstre oye ytre / indre krok
    362, 263,  # hoyre oye indre / ytre krok
    168,       # neserot
    4,         # nesetupp
    79, 309,   # neseborr
    61, 291,   # munnviker
    0, 17,     # overleppe / underleppe midt
    152,       # hakebunn
    132, 361,  # kjeve under oret
    159, 145,  # venstre oye over-/underlokk
    386, 374,  # hoyre oye over-/underlokk
]


def mediapipe_available() -> bool:
    try:
        import mediapipe  # noqa: F401  (sjekker bare at den er installert)
        return True
    except Exception:  # noqa: BLE001
        return False


def ensure_model() -> Path:
    if not MODEL_PATH.exists():
        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        tmp = MODEL_PATH.with_suffix(".part")
        urllib.request.urlretrieve(MODEL_URL, tmp)
        tmp.replace(MODEL_PATH)
    return MODEL_PATH


def _mesh(img: Image.Image):
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision
    opts = vision.FaceLandmarkerOptions(base_options=BaseOptions(model_asset_path=str(ensure_model())),
                                        num_faces=1)
    with vision.FaceLandmarker.create_from_options(opts) as det:
        r = det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(np.asarray(img.convert("RGB")))))
    if not r.face_landmarks:
        return None
    w, h = img.size
    return np.array([[p.x * w, p.y * h, p.z * w] for p in r.face_landmarks[0]])


def _saturation(a: np.ndarray) -> np.ndarray:
    a = a.astype(np.float32)
    return (a[..., 0] - a[..., 2]) / np.maximum(a[..., 0], 1.0)


def find_hairline(img: Image.Image, start, nasion) -> list[float]:
    """Gar rett opp fra punkt 10 (midt i pannen) til fargen endrer seg til har."""
    a = np.asarray(img.convert("RGB")).astype(np.float32)
    x0, y0 = float(start[0]), float(start[1])
    step_dir = np.array(start[:2], float) - np.array(nasion[:2], float)
    length = np.linalg.norm(step_dir)
    if length < 1:
        return [x0, y0]
    step_dir /= length
    r = max(3, int(length * 0.04))

    def patch(x, y):
        x, y = int(round(x)), int(round(y))
        if y - r < 0 or x - r < 0 or y + r >= a.shape[0] or x + r >= a.shape[1]:
            return None
        return a[y - r:y + r, x - r:x + r].reshape(-1, 3).mean(0)

    skin = patch(x0, y0)
    if skin is None:
        return [x0, y0]
    best = [x0, y0]
    for k in range(1, int(length * 1.2)):
        x, y = x0 + step_dir[0] * k, y0 + step_dir[1] * k
        p = patch(x, y)
        if p is None:
            break
        # har: annen farge/lysstyrke enn huden
        if np.linalg.norm(p - skin) > 38:
            break
        best = [x, y]
    return best


def detect_front_full(img: Image.Image):
    """Returnerer (22 punkter, alle 478 MediaPipe-punkter) eller (None, None)."""
    mesh = _mesh(img)
    if mesh is None:
        return None, None
    pts = [[float(mesh[i, 0]), float(mesh[i, 1])] for i in MP_INDEX]
    pts[0] = find_hairline(img, mesh[10], mesh[168])
    return pts, mesh


def detect_front(img: Image.Image) -> list[list[float]] | None:
    return detect_front_full(img)[0]


def dense_front(img: Image.Image):
    """Alle 478 punkter (x, y, z i piksler) eller None."""
    return _mesh(img)


# ---------------------------------------------------------------------------
# Profil
# ---------------------------------------------------------------------------
def _contour(img: Image.Image, work=1600):
    """Forreste punkt pa hodet per rad (mot den siden ansiktet vender)."""
    scale = work / max(img.size)
    small = img.convert("RGB").resize((int(img.width * scale), int(img.height * scale)))
    sat = _saturation(np.asarray(small))
    fg = Image.fromarray(((sat > 0.27) * 255).astype(np.uint8)).filter(ImageFilter.MedianFilter(5))
    fg = np.asarray(fg) > 127
    h, w = fg.shape

    def edge(from_right: bool):
        xs = np.full(h, np.nan)
        for y in range(h):
            row = fg[y]
            idx = np.nonzero(row)[0]
            if len(idx) < w * 0.05:
                continue
            xs[y] = idx.max() if from_right else idx.min()
        return xs

    return edge(True), edge(False), fg, scale


def _nose_score(xs: np.ndarray, sign: int) -> tuple[float, int]:
    v = xs * sign
    best, by = -1.0, -1
    win = max(5, len(v) // 25)
    for y in range(win, len(v) - win):
        if np.isnan(v[y]):
            continue
        above = v[y - win:y]
        below = v[y + 1:y + win + 1]
        if np.isnan(above).any() or np.isnan(below).any():
            continue
        s = v[y] - max(above.min(), below.min())
        if s > best and v[y] >= np.nanmax(v[y - win:y + win + 1]):
            best, by = s, y
    return best, by


def detect_profile(img: Image.Image) -> list[list[float]] | None:
    right, left, fg, scale = _contour(img)
    sr, yr = _nose_score(right, 1)
    sl, yl = _nose_score(left, -1)
    if max(sr, sl) <= 0:
        return None
    sign, xs, tip_y = (1, right, yr) if sr >= sl else (-1, left, yl)
    v = xs * sign  # "fremover" = storre
    rows = np.nonzero(~np.isnan(v))[0]
    top = rows.min()
    H = tip_y - top
    if H < 20:
        return None

    def arg(fn, a, b):
        a, b = int(max(a, 0)), int(min(b, len(v) - 1))
        seg = v[a:b + 1]
        if b <= a or np.all(np.isnan(seg)):
            return None
        return a + int(fn(np.nan_to_num(seg, nan=-1e9 if fn is np.nanargmax else 1e9)))

    # neserot: dypeste punkt under linja fra nesetupp opp til pannen
    y_top = int(tip_y - 0.45 * H)
    best, nasion = -1e9, None
    for y in range(y_top + 1, int(tip_y - 0.08 * H)):
        if np.isnan(v[y]) or np.isnan(v[y_top]):
            continue
        t = (y - y_top) / (tip_y - y_top)
        chord = v[y_top] + t * (v[tip_y] - v[y_top])
        if chord - v[y] > best:
            best, nasion = chord - v[y], y
    if nasion is None:
        return None
    N = tip_y - nasion
    subnasale = arg(np.argmin, tip_y + 0.1 * N, tip_y + 0.6 * N)
    if subnasale is None:
        return None
    # munnlinja (stomion): morkeste stripe like innenfor konturen under nesen
    small = np.asarray(img.convert("RGB").resize((fg.shape[1], fg.shape[0]))).astype(np.float32)
    lum = small.mean(-1)
    best, stomion = 1e9, None
    for y in range(int(tip_y + 0.5 * N), int(min(len(v) - 2, tip_y + 1.4 * N))):
        if np.isnan(xs[y]):
            continue
        x_in0 = int(xs[y] - sign * 0.06 * N)
        x_in1 = int(xs[y] - sign * 0.35 * N)
        lo, hi = sorted((x_in0, x_in1))
        val = lum[y - 1:y + 2, max(lo, 0):max(hi, 1)].mean()
        if val < best:
            best, stomion = val, y
    if stomion is None:
        return None
    upper = arg(np.argmax, stomion - 0.35 * N, stomion)
    lower = arg(np.argmax, stomion + 1, stomion + 0.35 * N)
    pogonion = arg(np.argmax, stomion + 0.4 * N, stomion + 1.6 * N)
    if None in (upper, lower, pogonion):
        return None
    # hakebunn: der konturen svinger kraftig bakover under haka
    menton = pogonion
    for y in range(pogonion + 1, min(len(v) - 1, pogonion + int(1.2 * N))):
        if np.isnan(v[y]) or v[y - 1] - v[y] > 0.08 * N or v[pogonion] - v[y] > 0.3 * N:
            break
        menton = y
    # harfeste: over oyenbrynene, der fargen like innenfor konturen blir har
    hair = nasion - int(1.45 * N)
    try:
        inside = int(max(3, 0.08 * N))
        start = nasion - int(0.9 * N)
        ref = None
        for y in range(start, max(top, nasion - int(2.5 * N)), -1):
            if np.isnan(xs[y]):
                break
            x = int(xs[y] - sign * inside)
            px = small[max(0, y - 2):y + 3, max(0, x - 2):x + 3].reshape(-1, 3).mean(0)
            if ref is None:
                ref = px
                continue
            if np.linalg.norm(px - ref) > 40:
                hair = y
                break
    except Exception:  # noqa: BLE001
        pass

    def P(y):
        return [float(xs[y]) / scale, float(y) / scale]

    nas, tip = P(nasion), P(tip_y)
    eye = [nas[0] - sign * 0.8 * abs(tip[0] - nas[0]), nas[1] + 0.07 * (tip[1] - nas[1])]
    # rekkefolge som shape.PROFILE_LANDMARKS
    return [P(hair), nas, tip, P(upper), P(lower), P(menton), eye]
