"""Skarpere/storre foto med Real-ESRGAN (realesr-general-x4v3, BSD-3, xinntao) i ren numpy.

Brukes bare nar ansiktet er lite i bildet (smal bredde i piksler) - da far teksturen
mer detalj (porer, oyne, lepper) og mindre stoy/JPEG-kladd. Kjores pa ansiktsutsnittet,
i biter, sa minnebruken er lav. Tar typisk 10-60 sekunder uten skjermkort.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

NPZ = Path(__file__).with_name("upscale_x4v3.npz")
_W = None


def available() -> bool:
    return NPZ.exists()


def _weights():
    global _W
    if _W is None:
        z = np.load(NPZ)
        _W = {k: z[k].astype(np.float32) for k in z.files}
    return _W


def _conv3(x, w, b):
    """x: H,W,C ; w: O,C,3,3 -> H,W,O (padding 1)."""
    H, W_, C = x.shape
    p = np.pad(x, ((1, 1), (1, 1), (0, 0)))
    out = np.zeros((H, W_, w.shape[0]), np.float32)
    for dy in range(3):
        for dx in range(3):
            out += p[dy:dy + H, dx:dx + W_, :] @ w[:, :, dy, dx].T
    return out + b


def _prelu(x, a):
    return np.where(x >= 0, x, x * a)


def _net(x):
    w = _weights()
    i = 0
    h = x
    while f"body_{i}_weight" in w:
        k = w[f"body_{i}_weight"]
        if k.ndim == 4:
            h = _conv3(h, k, w[f"body_{i}_bias"])
        else:
            h = _prelu(h, k)
        i += 1
    # pixel shuffle x4: 48 kanaler = 3 * 4 * 4
    H, W_, _ = h.shape
    h = h.reshape(H, W_, 3, 4, 4).transpose(0, 3, 1, 4, 2).reshape(H * 4, W_ * 4, 3)
    base = np.repeat(np.repeat(x, 4, 0), 4, 1)
    return h + base


def upscale4(img: np.ndarray, tile: int = 128, pad: int = 10) -> np.ndarray:
    """img: H,W,3 float 0..1 -> 4H,4W,3."""
    H, W_ = img.shape[:2]
    out = np.zeros((H * 4, W_ * 4, 3), np.float32)
    for y0 in range(0, H, tile):
        for x0 in range(0, W_, tile):
            y1, x1 = min(y0 + tile, H), min(x0 + tile, W_)
            ya, xa = max(y0 - pad, 0), max(x0 - pad, 0)
            yb, xb = min(y1 + pad, H), min(x1 + pad, W_)
            r = _net(img[ya:yb, xa:xb])
            out[y0 * 4:y1 * 4, x0 * 4:x1 * 4] = r[(y0 - ya) * 4:(y0 - ya + y1 - y0) * 4,
                                                  (x0 - xa) * 4:(x0 - xa + x1 - x0) * 4]
    return np.clip(out, 0, 1)


def enhance_photo(photo: Image.Image, face_box, target_face_px: int = 900, log=None) -> Image.Image:
    """Hvis ansiktet er smalere enn target_face_px: skalerer HELE bildet slik at ansiktet
    blir ca. target_face_px bredt, og ansiktsutsnittet lages med Real-ESRGAN (resten med
    vanlig skalering). Returnerer nytt bilde (samme utsnitt, storre). face_box: x0,y0,x1,y1."""
    x0, y0, x1, y1 = [float(v) for v in face_box]
    fw = x1 - x0
    if not available() or fw <= 0 or fw >= target_face_px * 0.8:
        return photo
    s = min(4.0, target_face_px / fw)
    W, H = photo.size
    big = photo.convert("RGB").resize((int(W * s), int(H * s)), Image.BICUBIC)
    # ansiktsutsnitt med margin (har, orer, hake)
    m = 0.45 * fw
    cx0, cy0 = int(max(x0 - m, 0)), int(max(y0 - 1.2 * m, 0))
    cx1, cy1 = int(min(x1 + m, W)), int(min(y1 + 0.6 * m, H))
    crop = np.asarray(photo.convert("RGB").crop((cx0, cy0, cx1, cy1)), np.float32) / 255.0
    if log:
        log(f"Gjor bildet skarpere med AI (ansiktet er {fw:.0f} piksler bredt) ...")
    up = upscale4(crop)
    up_img = Image.fromarray((up * 255 + 0.5).astype(np.uint8))
    tw, th = int((cx1 - cx0) * s), int((cy1 - cy0) * s)
    up_img = up_img.resize((tw, th), Image.LANCZOS)
    # myk kant inn mot resten av bildet
    mask = Image.new("L", (tw, th), 0)
    from PIL import ImageDraw, ImageFilter
    e = max(4, int(min(tw, th) * 0.04))
    ImageDraw.Draw(mask).rectangle([e, e, tw - e, th - e], fill=255)
    mask = mask.filter(ImageFilter.GaussianBlur(e / 2))
    big.paste(up_img, (int(cx0 * s), int(cy0 * s)), mask)
    return big


def auto_enhance(photo: Image.Image, log=None, target_face_px: int = 900) -> Image.Image:
    """Finner ansiktet og gjor bildet skarpere med AI bare hvis ansiktet er lite i bildet."""
    try:
        import autopoints
        lm = autopoints.dense_front(photo)
        if lm is None:
            return photo
        box = (lm[:, 0].min(), lm[:, 1].min(), lm[:, 0].max(), lm[:, 1].max())
        return enhance_photo(photo, box, target_face_px, log)
    except Exception as e:  # noqa: BLE001
        if log:
            log(f"AI-skarphet feilet ({e}) - bruker originalbildet.")
        return photo
