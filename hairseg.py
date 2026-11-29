"""Finner haret i fotoet med MediaPipe Selfie Multiclass (gratis, Apache 2.0, lokalt).

Klasser: 0 bakgrunn, 1 har, 2 hud (kropp), 3 ansiktshud, 4 klaer, 5 annet.
Modellfila (ca. 16 MB) lastes ned forste gang til models/selfie_multiclass.tflite.
"""
from __future__ import annotations

import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image

MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/image_segmenter/"
             "selfie_multiclass_256x256/float32/latest/selfie_multiclass_256x256.tflite")
MODEL_PATH = Path(__file__).with_name("models") / "selfie_multiclass.tflite"


def ensure_model() -> Path:
    if not MODEL_PATH.exists():
        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        tmp = MODEL_PATH.with_suffix(".part")
        urllib.request.urlretrieve(MODEL_URL, tmp)
        tmp.replace(MODEL_PATH)
    return MODEL_PATH


def segment(img: Image.Image) -> dict:
    """{'hair': (H,W) 0..1, 'face': (H,W) 0..1} i fotoets storrelse."""
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision
    opts = vision.ImageSegmenterOptions(base_options=BaseOptions(model_asset_path=str(ensure_model())),
                                        output_confidence_masks=True, output_category_mask=False)
    rgb = np.ascontiguousarray(np.asarray(img.convert("RGB")))
    with vision.ImageSegmenter.create_from_options(opts) as seg:
        r = seg.segment(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
    cm = [np.squeeze(m.numpy_view()).astype(np.float32) for m in r.confidence_masks]
    def full(a):
        if a.shape != rgb.shape[:2]:
            a = np.asarray(Image.fromarray(a, "F").resize((rgb.shape[1], rgb.shape[0]), Image.BILINEAR))
        return np.clip(a, 0, 1)
    return {"hair": full(cm[1]), "face": full(cm[3])}


def hair_color(img: Image.Image, hair: np.ndarray) -> tuple | None:
    """Typisk harfarge: median av sikre harpiksler (litt lysere enn snittet, som i spillet)."""
    from PIL import ImageFilter
    a = np.asarray(img.convert("RGB"), np.float32)
    k = max(3, int(min(a.shape[:2]) / 150) | 1)
    core = np.asarray(Image.fromarray((hair * 255).astype(np.uint8)).filter(ImageFilter.MinFilter(k)), np.float32) / 255
    sel = core > 0.9
    if sel.sum() < 200:
        return None
    px = a[sel]
    lum = px @ np.array([0.299, 0.587, 0.114])
    keep = (lum > np.percentile(lum, 55)) & (lum < np.percentile(lum, 98))   # den lyse delen, uten glans
    c = np.median(px[keep], 0)
    # spillets harteksturer har morke rotter/skygger: malet er litt lysere enn bildet
    c = c * 1.1
    return tuple(int(v) for v in np.clip(c, 0, 255))
