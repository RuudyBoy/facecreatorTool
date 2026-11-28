"""
render3d.py - enkel programvare-rasterisering (numpy) av face_high-meshen.
Brukes til a finne ansiktspunkter pa selve 3D-modellen og til a projisere
fotoet rett pa modellen.
"""
from __future__ import annotations

import numpy as np


def rasterize(xy: np.ndarray, depth: np.ndarray, faces: np.ndarray, attrs: np.ndarray,
              size: tuple[int, int], cull_back: bool = False):
    """xy: (N,2) pikselkoordinater, depth: (N,) storre = naermere kameraet.
    attrs: (N,K) interpoleres. Returnerer (attr-bilde HxWxK, dybde HxW, dekket HxW bool)."""
    W, H = size
    K = attrs.shape[1]
    out = np.zeros((H, W, K), np.float32)
    zbuf = np.full((H, W), -np.inf, np.float32)
    tri = xy[faces]                       # (F,3,2)
    x0 = np.floor(tri[..., 0].min(1)).astype(int).clip(0, W - 1)
    x1 = np.ceil(tri[..., 0].max(1)).astype(int).clip(0, W - 1)
    y0 = np.floor(tri[..., 1].min(1)).astype(int).clip(0, H - 1)
    y1 = np.ceil(tri[..., 1].max(1)).astype(int).clip(0, H - 1)
    a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
    area = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
    for f in range(len(faces)):
        if abs(area[f]) < 1e-12 or x1[f] < x0[f] or y1[f] < y0[f]:
            continue
        if cull_back and area[f] > 0:
            continue
        ys, xs = np.mgrid[y0[f]:y1[f] + 1, x0[f]:x1[f] + 1]
        px, py = xs + 0.5, ys + 0.5
        A, B, C = a[f], b[f], c[f]
        w0 = ((B[0] - px) * (C[1] - py) - (B[1] - py) * (C[0] - px)) / area[f]
        w1 = ((C[0] - px) * (A[1] - py) - (C[1] - py) * (A[0] - px)) / area[f]
        w2 = 1 - w0 - w1
        inside = (w0 >= -1e-6) & (w1 >= -1e-6) & (w2 >= -1e-6)
        if not inside.any():
            continue
        i0, i1, i2 = faces[f]
        z = w0 * depth[i0] + w1 * depth[i1] + w2 * depth[i2]
        yy, xx = ys[inside], xs[inside]
        z = z[inside]
        closer = z > zbuf[yy, xx]
        if not closer.any():
            continue
        yy, xx, z = yy[closer], xx[closer], z[closer]
        ww = np.stack([w0[inside][closer], w1[inside][closer], w2[inside][closer]], 1)
        zbuf[yy, xx] = z
        out[yy, xx] = ww @ attrs[[i0, i1, i2]]
    return out, zbuf, np.isfinite(zbuf)


def sample(img: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Bilinear oppslag i img (HxWxC float) i punktene (x, y)."""
    H, W = img.shape[:2]
    x = np.clip(x, 0, W - 1.001)
    y = np.clip(y, 0, H - 1.001)
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    fx, fy = (x - x0)[..., None], (y - y0)[..., None]
    p00, p01 = img[y0, x0], img[y0, x0 + 1]
    p10, p11 = img[y0 + 1, x0], img[y0 + 1, x0 + 1]
    return (p00 * (1 - fx) + p01 * fx) * (1 - fy) + (p10 * (1 - fx) + p11 * fx) * fy
