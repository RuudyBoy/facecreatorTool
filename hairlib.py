"""Frisyrekatalog: leser frisyrene (hair_high) i face-mappene dine og velger den som
ligner mest pa haret i fotoet.

Hver frisyre far en "silhuett" forfra (hvor haret er, sett rett forfra, i forhold til
toppen av hodet). Fotoet far samme silhuett fra har-segmenteringen (hairseg.py).
Likheten males med IoU (overlapp / union), med ekstra vekt pa panna (harfestet).
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

GRID = 48
U0, U1 = -1.5, 1.5        # x / 0.1 m fra midten av hodet
V0, V1 = -1.5, 0.35       # (y - topp) / 0.1 m  (ca. -1.1 = oyne)
CATALOG = Path(__file__).with_name("frisyrekatalog.npz")


def _grid():
    u = np.linspace(U0, U1, GRID)
    v = np.linspace(V1, V0, GRID)       # rad 0 = overst
    return np.meshgrid(u, v)


def _head_ref(face, hair=None) -> tuple[float, float]:
    import ownhead
    P = ownhead._head_points(face, hair)
    c = ownhead._head_center(P)
    return float(c[0]), float(P[:, 1].max())


def hair_silhouette(hair, face) -> np.ndarray:
    """(GRID,GRID) 0/1: haret sett rett forfra, i forhold til hodet (face_high)."""
    import ownhead
    import render3d
    import shape
    cx, top = _head_ref(face, hair)
    skin = set(ownhead.hair_skin_meshes(hair))
    mask = np.zeros((GRID, GRID), np.float32)
    S = 2   # finere rutenett for z-sammenligning, skaleres ned til slutt
    G2 = GRID * S

    def to_grid(p):
        u = (p[:, 0] - cx) / 0.1
        v = (p[:, 1] - top) / 0.1
        return np.column_stack([(u - U0) / (U1 - U0) * (G2 - 1), (V1 - v) / (V1 - V0) * (G2 - 1)]).astype(np.float32)
    # ansiktet/hodet (hud) forfra: haret teller bare der det ligger foran huden
    fz = np.full((G2, G2), -np.inf, np.float32)
    for mi in shape.skin_meshes(face):
        m = face.meshes[mi]
        p = face.positions(m)
        _, zb, cov = render3d.rasterize(to_grid(p), p[:, 2].astype(np.float32), np.asarray(face.faces(m)),
                                        np.zeros((len(p), 1), np.float32), (G2, G2))
        fz = np.where(cov, np.maximum(fz, zb), fz)
    for mi in skin:
        m = hair.meshes[mi]
        p = hair.positions(m)
        _, zb, cov = render3d.rasterize(to_grid(p), p[:, 2].astype(np.float32), np.asarray(hair.faces(m)),
                                        np.zeros((len(p), 1), np.float32), (G2, G2))
        fz = np.where(cov, np.maximum(fz, zb), fz)
    hz = np.full((G2, G2), -np.inf, np.float32)
    for m in hair.meshes:
        if m.index in skin or m.vertex_count < 10 or m.pos_offset is None:
            continue
        p = hair.positions(m)
        if len(np.unique(p.round(4), axis=0)) <= 1:
            continue          # skjult/kollapset
        _, zb, cov = render3d.rasterize(to_grid(p), p[:, 2].astype(np.float32), np.asarray(hair.faces(m)),
                                        np.zeros((len(p), 1), np.float32), (G2, G2))
        hz = np.where(cov, np.maximum(hz, zb), hz)
    vis = (hz > fz - 0.002) & np.isfinite(hz)
    mask = vis.reshape(GRID, S, GRID, S).mean((1, 3)).astype(np.float32)
    return mask


def photo_silhouette(fit, hair_mask: np.ndarray) -> np.ndarray:
    """Harmasken fra fotoet flyttet til samme rutenett (via fit.photo_to_model)."""
    import render3d
    import shape
    sc, R, t = fit.photo_to_model
    P0, _UV, _F, _ids = shape.skin_geometry(fit.fm)
    P = P0 + fit.field(P0)
    top = float(P[:, 1].max())
    c = np.median(P[np.abs(P[:, 1] - (top - 0.11)) < 0.03], 0)
    U, V = _grid()
    mx = U * 0.1 + c[0]
    my = V * 0.1 + top
    m = np.stack([mx.ravel(), my.ravel()], 1)
    q2 = (np.linalg.inv(R) @ ((m - t) / sc).T).T          # = [px, -py]
    px, py = q2[:, 0], -q2[:, 1]
    vals = render3d.sample(hair_mask[..., None].astype(np.float32), px, py)[:, 0]
    inside = (px >= 0) & (py >= 0) & (px < hair_mask.shape[1]) & (py < hair_mask.shape[0])
    return np.where(inside, vals, 0).reshape(GRID, GRID)


def _weights():
    U, V = _grid()
    w = np.ones_like(U)
    w[(V > -0.9) & (V < -0.2) & (np.abs(U) < 0.8)] = 3.0    # panna/harfestet teller mest
    return w


def score(photo_sil: np.ndarray, hair_sil: np.ndarray) -> float:
    w = _weights()
    a, b = np.clip(photo_sil, 0, 1), np.clip(hair_sil, 0, 1)
    inter = (np.minimum(a, b) * w).sum()
    union = (np.maximum(a, b) * w).sum()
    return float(inter / max(union, 1e-6))


# ---------------------------------------------------------------------------
def build_catalog(roots, log=print, max_faces=5000) -> dict:
    """Leser alle face-mapper (med #Win/face.fpk) under roots og lagrer silhuettene."""
    from fmdl import Fmdl, fpk_read
    names, sils, paths = [], [], []
    seen = set()
    for root in roots:
        if not root or not Path(root).exists():
            continue
        for dirpath, dirnames, _files in os.walk(root):
            if "#Win" in dirnames:
                fpk = Path(dirpath) / "#Win" / "face.fpk"
                if fpk.exists() and str(fpk) not in seen:
                    seen.add(str(fpk))
                    try:
                        hair = Fmdl(fpk_read(fpk, "hair_high.fmdl"))
                        face = Fmdl(fpk_read(fpk, "face_high.fmdl"))
                        s = hair_silhouette(hair, face)
                        if s.sum() > 20:
                            names.append(Path(dirpath).name)
                            sils.append(s.astype(np.uint8))
                            paths.append(str(Path(dirpath)))
                    except Exception as e:  # noqa: BLE001
                        log(f"  hoppet over {dirpath}: {e}")
                    if len(names) >= max_faces:
                        break
                dirnames.remove("#Win")
        if len(names) >= max_faces:
            break
    if names:
        np.savez_compressed(CATALOG, sils=np.array(sils), names=np.array(names), paths=np.array(paths))
    log(f"Frisyrekatalog: {len(names)} frisyrer.")
    return {"names": names, "paths": paths, "sils": sils}


def load_catalog() -> dict | None:
    if not CATALOG.exists():
        return None
    z = np.load(CATALOG)
    return {"names": list(z["names"]), "paths": list(z["paths"]), "sils": z["sils"].astype(np.float32)}


MIN_SCORE = 0.45   # under dette ligner ingen frisyre godt nok til a anbefales


def best_hair(fit, photo, cat=None, top=5, extra_photos=None):
    """[(likhet 0-1, navn, mappe)] - de beste frisyrene for fotoet."""
    import hairseg
    cat = cat or load_catalog()
    if not cat or not cat["names"]:
        return []
    seg = hairseg.segment(photo)
    ps = photo_silhouette(fit, seg["hair"])
    res = [(score(ps, s), n, p) for s, n, p in zip(cat["sils"], cat["names"], cat["paths"])]
    res.sort(key=lambda r: -r[0])
    return res[:top]
