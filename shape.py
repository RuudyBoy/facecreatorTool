"""
shape.py - endrer hodeformen i face_high.fmdl (+ hair_high.fmdl) ut fra
landemerker klikket i et foto forfra og et foto fra siden.

Fremgangsmate:
  1. 3D-landemerker pa modellen finnes automatisk via UV-ene: template-punktene
     pa teksturen (default_template_points_pes21.json) slas opp i ansiktsmeshens
     UV-trekanter, og vi far tilhorende 3D-punkt.
  2. Foto forfra gir (x, y), foto fra siden gir (z, y). Hvert foto tilpasses
     modellen med en likeformethetstransform (skala, rotasjon, flytting), slik at
     hodestorrelsen beholdes, mens proporsjonene folger fotoene.
  3. Forskyvningene i landemerkene spres jevnt til alle vertekser med RBF
     (gaussisk), med faste ankerpunkter pa hals og bakhode.
  4. Oyeepler flyttes stivt (ikke deformert). Haret folger samme felt.

Koordinater i modellen (malt): meter, Y opp, Z fremover, -X = venstre side
slik du ser bildet.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from fmdl import Fmdl

# Landemerker i profilbildet -> indeks i facecore.LANDMARKS (samme 3D-punkt)
PROFILE_LANDMARKS = [
    ("Panne midt (ved harfestet)", 0),
    ("Neserot (mellom oynene)", 7),
    ("Nesetupp", 8),
    ("Overleppe midt", 13),
    ("Underleppe midt", 14),
    ("Hakespiss", 15),
    ("Ytre oyekrok (synlig side)", 3),
    ("Kjeve under oret (synlig side)", 16),
]
N_PROFILE = len(PROFILE_LANDMARKS)
FACE_MESH = 2          # hudmeshen i face_high.fmdl (UV 0.1-0.9)
RIGID_MESHES = {1, 3}  # oyeepler


@dataclass
class ShapeSettings:
    strength: float = 1.0      # 0..1.5 hvor mye av forskjellen som brukes
    radius: float = 0.035      # RBF-radius i meter (storre = mykere)
    use_side: bool = True
    affect_hair: bool = True


# ---------------------------------------------------------------------------
def uv_to_3d(fm: Fmdl, mesh_index: int, uv_pts: np.ndarray) -> np.ndarray:
    """Slar opp UV-punkter (0..1, v nedover som i bildet) i meshens trekanter."""
    m = fm.meshes[mesh_index]
    pos, uv, faces = fm.positions(m), fm.uvs(m), fm.faces(m)
    out = []
    for q in uv_pts:
        a, b, c = uv[faces[:, 0]], uv[faces[:, 1]], uv[faces[:, 2]]
        v0, v1, v2 = b - a, c - a, q - a
        d00 = (v0 * v0).sum(1); d01 = (v0 * v1).sum(1); d11 = (v1 * v1).sum(1)
        d20 = (v2 * v0).sum(1); d21 = (v2 * v1).sum(1)
        den = d00 * d11 - d01 * d01
        den[np.abs(den) < 1e-14] = 1e-14
        l1 = (d11 * d20 - d01 * d21) / den
        l2 = (d00 * d21 - d01 * d20) / den
        l0 = 1 - l1 - l2
        inside = (l0 >= -1e-4) & (l1 >= -1e-4) & (l2 >= -1e-4)
        if inside.any():
            t = np.argmax(inside)
            f = faces[t]
            out.append(l0[t] * pos[f[0]] + l1[t] * pos[f[1]] + l2[t] * pos[f[2]])
        else:  # utenfor alle trekanter: naermeste verteks
            out.append(pos[np.argmin(((uv - q) ** 2).sum(1))])
    return np.array(out)


def model_landmarks(fm: Fmdl, template_pts_px, tex_size=(1024, 1024)) -> np.ndarray:
    uvp = np.array(template_pts_px, float) / np.array(tex_size, float)
    return uv_to_3d(fm, FACE_MESH, uvp)


def fit_similarity(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """2D Umeyama: returnerer src transformert til best mulig match med dst."""
    ms, md = src.mean(0), dst.mean(0)
    s0, d0 = src - ms, dst - md
    U, S, Vt = np.linalg.svd(d0.T @ s0)
    D = np.eye(2)
    if np.linalg.det(U @ Vt) < 0:
        D[1, 1] = -1
    R = U @ D @ Vt
    scale = (S * np.diag(D)).sum() / (s0 ** 2).sum()
    return (scale * (R @ s0.T)).T + md


def target_landmarks(model_lm: np.ndarray, front_px, side_px=None) -> tuple[np.ndarray, np.ndarray]:
    """Returnerer (malpunkter 3D, maske for hvilke koordinater som er kjent)."""
    tgt = model_lm.copy()
    known = np.zeros_like(tgt, dtype=bool)
    # Foto forfra: bildets y gar nedover, modellens y oppover
    f = np.array(front_px, float) * [1, -1]
    tgt[:, :2] = fit_similarity(f, model_lm[:, :2])
    known[:, :2] = True
    if side_px is not None and len(side_px) == N_PROFILE:
        idx = [i for _, i in PROFILE_LANDMARKS]
        s = np.array(side_px, float) * [1, -1]
        # hvilken vei ser personen? nesetupp vs kjeve
        if s[2, 0] < s[7, 0]:
            s[:, 0] *= -1
        zy_model = model_lm[idx][:, [2, 1]]
        zy = fit_similarity(s, zy_model)
        tgt[idx, 2] = zy[:, 0]
        tgt[idx, 1] = 0.5 * (tgt[idx, 1] + zy[:, 1])
        known[idx, 2] = True
        # punkter uten profilinfo: z-forskyvning interpoleres fra naboer
        dz = tgt[idx, 2] - model_lm[idx, 2]
        for i in range(len(tgt)):
            if not known[i, 2]:
                xy = model_lm[i, :2].copy()
                xy[0] = -abs(xy[0])  # speil til synlig side (symmetri)
                ref = model_lm[idx, :2].copy()
                ref[:, 0] = -np.abs(ref[:, 0])
                w = 1.0 / (np.linalg.norm(ref - xy, axis=1) + 0.005) ** 2
                tgt[i, 2] = model_lm[i, 2] + (w * dz).sum() / w.sum()
    return tgt, known


class RBF:
    def __init__(self, centers: np.ndarray, disp: np.ndarray, radius: float, reg=1e-6):
        self.c, self.r = centers, radius
        phi = self._k(centers)
        self.w = np.linalg.solve(phi + reg * np.eye(len(centers)), disp)

    def _k(self, p):
        d2 = ((p[:, None, :] - self.c[None, :, :]) ** 2).sum(-1)
        return np.exp(-d2 / (self.r ** 2))

    def __call__(self, p):
        return self._k(p) @ self.w


def anchors(fm: Fmdl, model_lm: np.ndarray, n=60) -> np.ndarray:
    """Faste punkter: hals (under haka) og bakhodet. Holder overgangen til kroppen."""
    pts = np.vstack([fm.positions(m) for m in fm.meshes if m.vertex_count > 0])
    chin_y = model_lm[15, 1]
    back_z = model_lm[:, 2].min() - 0.06
    sel = pts[(pts[:, 1] < chin_y - 0.045) | (pts[:, 2] < back_z)]
    if len(sel) > n:
        sel = sel[np.linspace(0, len(sel) - 1, n).astype(int)]
    return sel


def build_field(fm_face: Fmdl, template_pts_px, front_px, side_px, s: ShapeSettings):
    lm = model_landmarks(fm_face, template_pts_px)
    tgt, _ = target_landmarks(lm, front_px, side_px if s.use_side else None)
    disp = (tgt - lm) * s.strength
    anc = anchors(fm_face, lm)
    centers = np.vstack([lm, anc])
    d = np.vstack([disp, np.zeros_like(anc)])
    return RBF(centers, d, s.radius), lm, tgt


def apply_field(fm: Fmdl, field: RBF, rigid=frozenset()):
    for m in fm.meshes:
        if m.vertex_count == 0 or m.pos_offset is None:
            continue
        old = fm.positions(m)
        if len(np.unique(old.round(5), axis=0)) <= 1:
            continue  # skjult/kollapset mesh
        d = field(old)
        if m.index in rigid:
            d = np.repeat(d.mean(0, keepdims=True), len(old), 0)
        new = old + d
        fm.set_positions(m, new)
        if m.index not in rigid:
            fm.recompute_normals(m, old, new)


def export_obj(fm: Fmdl, path, texture_name="face_bsm_alp.png", meshes=None):
    """Enkel OBJ for forhandsvisning (Windows 3D Viewer / Blender, gratis)."""
    path = Path(path)
    lines = [f"mtllib {path.stem}.mtl", "usemtl face"]
    vo = 1
    for m in fm.meshes:
        if meshes is not None and m.index not in meshes:
            continue
        if m.vertex_count == 0:
            continue
        p, uv, f = fm.positions(m), fm.uvs(m), fm.faces(m)
        lines += [f"v {x:.5f} {y:.5f} {z:.5f}" for x, y, z in p]
        if uv is not None:
            lines += [f"vt {u:.5f} {1 - v:.5f}" for u, v in uv]
        lines += [f"f {a + vo}/{a + vo} {b + vo}/{b + vo} {c + vo}/{c + vo}" for a, b, c in f]
        vo += len(p)
    path.write_text("\n".join(lines) + "\n")
    path.with_suffix(".mtl").write_text(f"newmtl face\nmap_Kd {texture_name}\n")


def load_template_pts(app_dir=None):
    p = Path(app_dir or Path(__file__).parent) / "default_template_points_pes21.json"
    return json.loads(p.read_text())["template_pts"]
