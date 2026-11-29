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
    ("Hakebunn (nederste punkt pa haka)", 15),
    ("Ytre oyekrok (synlig side)", 3),
]
N_PROFILE = len(PROFILE_LANDMARKS)
FACE_MESH = 2          # hudmeshen i face_high.fmdl (UV 0.1-0.9)
RIGID_MESHES = {1, 3}  # oyeepler (i 14083-oppbygningen)


def face_mesh(fm) -> int:
    """Indeks til hudmeshen (ikke alltid 2 - avhenger av hvordan modellen er laget)."""
    idx = getattr(fm, "_skin_idx", None)
    if idx is None:
        try:
            idx = fm.skin_mesh_index()
        except Exception:  # noqa: BLE001
            idx = FACE_MESH
        fm._skin_idx = idx
    return idx


def skin_meshes(fm) -> list[int]:
    """Alle synlige mesher som bruker face_bsm_alp (huden kan vaere delt i flere mesher)."""
    out = []
    for m in fm.meshes:
        if m.pos_offset is None or m.vertex_count < 10 or fm.uvs(m) is None:
            continue
        try:
            tex = fm.mesh_textures(m).get("Base_Tex_SRGB", "")
        except Exception:  # noqa: BLE001
            tex = ""
        if tex.lower().startswith("face_bsm") and len(np.unique(fm.positions(m).round(4), axis=0)) > 1:
            out.append(m.index)
    main = face_mesh(fm)
    return out if main in out else [main] + out


def skin_geometry(fm):
    """(posisjoner, uv, trekanter, mesh-nr per verteks) for alle hudmeshene samlet."""
    Ps, UVs, Fs, ids = [], [], [], []
    o = 0
    for i in skin_meshes(fm):
        m = fm.meshes[i]
        P = fm.positions(m)
        Ps.append(P); UVs.append(fm.uvs(m)); Fs.append(fm.faces(m) + o); ids.append(np.full(len(P), i))
        o += len(P)
    return np.vstack(Ps), np.vstack(UVs), np.vstack(Fs), np.concatenate(ids)


def vertex_normals(P, F, ids=None):
    """Verteksnormaler som peker utover (snus per mesh hvis vindingen er motsatt)."""
    n = np.zeros_like(P)
    fn = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]])
    for k in range(3):
        np.add.at(n, F[:, k], fn)
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    groups = [np.ones(len(P), bool)] if ids is None else [ids == i for i in np.unique(ids)]
    c = P.mean(0)
    for g in groups:
        # utover = bort fra hodets sentrum
        if ((P[g] - c) * n[g]).sum() < 0:
            n[g] = -n[g]
    return n


def rigid_meshes(fm) -> set:
    """Sma mesher rundt oynene (oyeepler/oyelinjer) flyttes stivt."""
    skin = face_mesh(fm)
    out = set()
    for m in fm.meshes:
        if m.index == skin or m.pos_offset is None or m.vertex_count > 200:
            continue
        p = fm.positions(m)
        if np.ptp(p[:, 0]) > 0.035:  # spenner over begge oynene: folg feltet mykt
            continue
        tex = fm.mesh_textures(m).get("Base_Tex_SRGB", "")
        if not tex.lower().startswith("face_bsm"):
            out.add(m.index)
    return out


# Speilpar (venstre, hoyre) og midtpunkter i facecore.LANDMARKS
MIRROR_PAIRS = [(1, 2), (3, 6), (4, 5), (9, 10), (11, 12), (16, 17)]
MIDLINE = [0, 7, 8, 13, 14, 15]


@dataclass
class ShapeSettings:
    strength: float = 0.7      # 0..1.5 hvor mye av forskjellen som brukes
    radius: float = 0.035      # RBF-radius i meter (storre = mykere)
    use_side: bool = True
    affect_hair: bool = True
    symmetric: bool = True     # gjor ansiktet symmetrisk (fjerner mye klikk-stoy)
    smoothing: float = 0.4     # 0..1 glatting (0 = treffer punktene eksakt, men kan bule ut)
    max_move_mm: float = 12.0  # sikkerhetsgrense per landemerke
    sculpt: dict = None        # {navn: mm}, se SCULPT


# Sculpt: navn -> (visningsnavn, [(landemerke, akse, faktor)]).  akse 0=x 1=y 2=z (mm).
# +x = mot hoyre slik du ser bildet, +y = opp, +z = frem.
SCULPT = {
    "nose_forward": ("Nese frem/tilbake", [(8, 2, 1.0), (9, 2, 0.5), (10, 2, 0.5), (7, 2, 0.3)]),
    "nose_down": ("Nesetupp opp/ned", [(8, 1, -1.0), (9, 1, -0.6), (10, 1, -0.6)]),
    "nose_width": ("Nesebredde", [(9, 0, -0.5), (10, 0, 0.5)]),
    "eye_spacing": ("Avstand mellom oynene", [(3, 0, -0.5), (4, 0, -0.5), (5, 0, 0.5), (6, 0, 0.5)]),
    "brow_forward": ("Bryn frem", [(1, 2, 1.0), (2, 2, 1.0), (7, 2, 0.4)]),
    "mouth_width": ("Munnbredde", [(11, 0, -0.5), (12, 0, 0.5)]),
    "lips_forward": ("Lepper frem", [(13, 2, 1.0), (14, 2, 1.0), (11, 2, 0.4), (12, 2, 0.4)]),
    "chin_forward": ("Hake frem", [(15, 2, 1.0), (14, 2, 0.3)]),
    "chin_down": ("Hake lengre ned", [(15, 1, -1.0), (14, 1, -0.3)]),
    "jaw_width": ("Kjevebredde", [(16, 0, -0.5), (17, 0, 0.5)]),
    "forehead_up": ("Panne hoyere", [(0, 1, 1.0)]),
    "forehead_forward": ("Panne frem", [(0, 2, 1.0), (1, 2, 0.4), (2, 2, 0.4)]),
}


def sculpt_disp(n_landmarks: int, sculpt: dict | None) -> np.ndarray:
    d = np.zeros((n_landmarks, 3))
    for key, mm in (sculpt or {}).items():
        if key not in SCULPT or not mm:
            continue
        for idx, axis, f in SCULPT[key][1]:
            if idx < n_landmarks:
                d[idx, axis] += mm * f / 1000.0
    return d


# ---------------------------------------------------------------------------
def uv_to_3d(fm: Fmdl, mesh_index: int, uv_pts: np.ndarray) -> np.ndarray:
    """Slar opp UV-punkter (0..1, v nedover som i bildet) i meshens trekanter."""
    if mesh_index is None:
        pos, uv, faces, _ = skin_geometry(fm)
    else:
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


SHAPE_LANDMARKS = 18  # oyelokk-punktene (18-21) brukes bare til teksturen


def model_landmarks(fm: Fmdl, template_pts_px, tex_size=(1024, 1024)) -> np.ndarray:
    uvp = np.array(template_pts_px, float)[:SHAPE_LANDMARKS] / np.array(tex_size, float)
    return uv_to_3d(fm, None, uvp)


def eye_balance(fm: Fmdl, template_pts) -> float:
    """Hvor ulikt oyeomradene er bygd (1.0 = likt). Noen modder har ett oye "malt" pa
    huden (trekanter over oyet) og et hull for det andre - det gir et skjevt oye i spillet.
    Maler andel av et rutenett over hver oyeapning som dekkes av hudtrekanter."""
    import render3d
    lm = model_landmarks(fm, template_pts)
    m = fm.meshes[face_mesh(fm)]
    P, F = fm.positions(m), fm.faces(m)
    fracs = []
    for a, b in ((3, 4), (5, 6)):
        c = (lm[a] + lm[b]) / 2
        w = abs(lm[a, 0] - lm[b, 0])
        x0, y0 = c[0] - 0.4 * w, c[1] + 0.2 * w
        S = 40
        sc = S / (0.8 * w)
        xy = np.stack([(P[:, 0] - x0) * sc, (y0 - P[:, 1]) * sc], 1)
        keep = (P[F][:, :, 2].mean(1) > c[2] - 0.015)
        _, _, cov = render3d.rasterize(xy, P[:, 2], F[keep], np.zeros((len(P), 1), np.float32),
                                       (S, int(0.4 * w * sc)))
        fracs.append(cov.mean())
    # normal modell: begge ca. like (hull der oyeeplet er). 14083: 1.0 mot 0.63
    return float(1.0 + 5.0 * abs(fracs[0] - fracs[1]))


def fit_similarity(src: np.ndarray, dst: np.ndarray, use=None) -> np.ndarray:
    """2D Umeyama: returnerer src transformert til best mulig match med dst.
    use = indekser som brukes til tilpasningen (alle punkter transformeres)."""
    if use is not None:
        src_all = src
        src, dst = src[use], dst[use]
    else:
        src_all = src
    ms, md = src.mean(0), dst.mean(0)
    s0, d0 = src - ms, dst - md
    U, S, Vt = np.linalg.svd(d0.T @ s0)
    D = np.eye(2)
    if np.linalg.det(U @ Vt) < 0:
        D[1, 1] = -1
    R = U @ D @ Vt
    scale = (S * np.diag(D)).sum() / (s0 ** 2).sum()
    return (scale * (R @ (src_all - ms).T)).T + md


def target_landmarks(model_lm: np.ndarray, front_px, side_px=None) -> tuple[np.ndarray, np.ndarray]:
    """Returnerer (malpunkter 3D, maske for hvilke koordinater som er kjent)."""
    tgt = model_lm.copy()
    known = np.zeros_like(tgt, dtype=bool)
    # Foto forfra: bildets y gar nedover, modellens y oppover
    f = np.array(front_px, float) * [1, -1]
    # kjevepunktene (16, 17) er vanskelige a plassere likt - de styrer ikke tilpasningen,
    # og bidrar bare med bredde (x), ikke hoyde
    core = [i for i in range(len(f)) if i not in (16, 17)]
    tgt[:, :2] = fit_similarity(f, model_lm[:, :2], use=core)
    tgt[[16, 17], 1] = model_lm[[16, 17], 1]
    known[:, :2] = True
    if side_px is not None and len(side_px) == N_PROFILE:
        idx = [i for _, i in PROFILE_LANDMARKS]
        s = np.array(side_px, float) * [1, -1]
        # hvilken vei ser personen? nesetupp vs kjeve
        if s[2, 0] < s[6, 0]:  # nesetuppen skal vaere foran oyekroken
            s[:, 0] *= -1
        zy_model = model_lm[idx][:, [2, 1]]
        zy = fit_similarity(s, zy_model)
        tgt[idx, 2] = zy[:, 0]
        tgt[idx, 1] = 0.5 * (tgt[idx, 1] + zy[:, 1])
        known[idx, 2] = True
        # punkter uten profilinfo: z-forskyvning interpoleres fra naboer
        dz = tgt[idx, 2] - model_lm[idx, 2]
        for i in range(len(tgt)):
            if i in (16, 17):
                continue  # kjeven: dybde kan ikke males sikkert, behold modellens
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


def symmetrize(disp: np.ndarray) -> np.ndarray:
    d = disp.copy()
    for a, b in MIRROR_PAIRS:
        mx = 0.5 * (d[a, 0] - d[b, 0])
        myz = 0.5 * (d[a, 1:] + d[b, 1:])
        d[a, 0], d[b, 0] = mx, -mx
        d[a, 1:], d[b, 1:] = myz, myz
    d[MIDLINE, 0] = 0.0
    return d


def clamp_disp(disp: np.ndarray, max_m: float) -> np.ndarray:
    n = np.linalg.norm(disp, axis=1, keepdims=True)
    return disp * np.minimum(1.0, max_m / (n + 1e-12))


def build_field(fm_face: Fmdl, template_pts_px, front_px, side_px, s: ShapeSettings):
    lm = model_landmarks(fm_face, template_pts_px)
    tgt, _ = target_landmarks(lm, list(front_px)[:SHAPE_LANDMARKS], side_px if s.use_side else None)
    disp = tgt - lm
    if s.symmetric:
        disp = symmetrize(disp)
    disp = clamp_disp(disp * s.strength, s.max_move_mm / 1000.0)
    anc = anchors(fm_face, lm)
    centers = np.vstack([lm, anc])
    d = np.vstack([disp, np.zeros_like(anc)])
    # regularisering: glatter i stedet for a tvinge feltet gjennom hvert punkt
    reg = 1e-6 + 2.0 * s.smoothing
    field = RBF(centers, d, s.radius, reg=reg)
    # siste sikkerhetsnett: feltet skal aldri flytte noe mer enn grensen
    probe = np.vstack([fm_face.positions(m) for m in fm_face.meshes if m.vertex_count > 0])
    peak = np.linalg.norm(field(probe), axis=1).max()
    limit = s.max_move_mm / 1000.0
    if peak > limit:
        field.w *= limit / peak
    sd = sculpt_disp(len(lm), s.sculpt)
    if np.abs(sd).sum() > 0:
        # sculpt er bevisste valg: treffer verdiene (nesten) eksakt
        sculpt_field = RBF(centers, np.vstack([sd, np.zeros_like(anc)]), s.radius, reg=1e-3)
        return SumField(field, sculpt_field), lm, lm + d[:len(lm)] + sd
    return field, lm, lm + d[:len(lm)]


class SumField:
    def __init__(self, *fields):
        self.fields = fields

    def __call__(self, p):
        return sum(f(p) for f in self.fields)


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
    """Enkel OBJ for forhandsvisning (Windows 3D Viewer / Blender, gratis).
    Med glatte normaler (sveiset over sommene), sa hodet ikke ser kantete ut."""
    path = Path(path)
    sel = [m for m in fm.meshes if (meshes is None or m.index in meshes) and m.vertex_count > 0]
    Ps = [fm.positions(m) for m in sel]
    Fs, o = [], 0
    for m, p in zip(sel, Ps):
        Fs.append(fm.faces(m) + o)
        o += len(p)
    P = np.vstack(Ps)
    F = np.vstack(Fs) if Fs else np.zeros((0, 3), int)
    key = np.round(P / 1e-5).astype(np.int64)
    _, weld = np.unique(key, axis=0, return_inverse=True)
    weld = weld.reshape(-1)
    fn = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]])
    nw = np.zeros((weld.max() + 1, 3))
    for k in range(3):
        np.add.at(nw, weld[F[:, k]], fn)
    N = nw[weld]
    N /= np.linalg.norm(N, axis=1, keepdims=True) + 1e-12
    if ((P - P.mean(0)) * N).sum() < 0:
        N = -N
    lines = [f"mtllib {path.stem}.mtl", "usemtl face"]
    lines += [f"v {x:.5f} {y:.5f} {z:.5f}" for x, y, z in P]
    lines += [f"vn {x:.4f} {y:.4f} {z:.4f}" for x, y, z in N]
    vo = 1
    for m, p, f in zip(sel, Ps, Fs):
        uv = fm.uvs(m)
        if uv is not None:
            lines += [f"vt {u:.5f} {1 - v:.5f}" for u, v in uv]
        else:
            lines += ["vt 0 0"] * len(p)
        lines += [f"f {a + 1}/{a + 1}/{a + 1} {b + 1}/{b + 1}/{b + 1} {c + 1}/{c + 1}/{c + 1}" for a, b, c in f]
        vo += len(p)
    path.write_text("\n".join(lines) + "\n")
    path.with_suffix(".mtl").write_text(f"newmtl face\nKd 1 1 1\nmap_Kd {texture_name}\n")


def load_template_pts(app_dir=None):
    p = Path(app_dir or Path(__file__).parent) / "default_template_points_pes21.json"
    return json.loads(p.read_text())["template_pts"]


def preview_image(fm_face: Fmdl, field: RBF, size=440):
    """Ny form forfra og fra siden, farget etter hvor mye den er flyttet
    (bla = uendret, rod = 10 mm eller mer). Gra strek = original kontur."""
    from PIL import Image, ImageDraw
    m = fm_face.meshes[face_mesh(fm_face)]
    p0 = fm_face.positions(m)
    dv = field(p0)
    p1 = p0 + dv
    mag = np.linalg.norm(dv, axis=1) * 1000.0
    faces = fm_face.faces(m)
    im = Image.new("RGB", (size, size), "white")
    d = ImageDraw.Draw(im)
    half = size // 2
    cy = (p0[:, 1].min() + p0[:, 1].max()) / 2
    zc = (p0[:, 2].min() + p0[:, 2].max()) / 2
    sc = min(size * 0.85 / (p0[:, 1].max() - p0[:, 1].min()),
             half * 0.85 / (p0[:, 2].max() - p0[:, 2].min()),
             half * 0.85 / (p0[:, 0].max() - p0[:, 0].min()))
    views = ((0, 0.0, half / 2, 2), (2, zc, half + half / 2, 0))  # (akse, senter, x-offset, dybdeakse)
    for ax, c0, ox, depth_ax in views:
        def proj(pts):
            return (pts[:, ax] - c0) * sc + ox, size / 2 - (pts[:, 1] - cy) * sc
        xs, ys = proj(p1)
        # tegn bakerst forst
        depth = p1[faces, depth_ax].mean(1) * (1 if ax == 0 else 1)
        if ax == 2:
            depth = -np.abs(p1[faces, 0].mean(1))  # fra siden: midten sist
        for fi in np.argsort(depth):
            f = faces[fi]
            t = min(1.0, mag[f].mean() / 10.0)
            col = (int(60 + 195 * t), int(110 * (1 - t) + 40), int(220 * (1 - t) + 30))
            d.polygon([(xs[i], ys[i]) for i in f], fill=col)
        # original kontur (kanter som bare har en trekant) i gratt
        xs0, ys0 = proj(p0)
        edges = {}
        for f in faces:
            for e in ((f[0], f[1]), (f[1], f[2]), (f[2], f[0])):
                k = tuple(sorted(e))
                edges[k] = edges.get(k, 0) + 1
        for (i, j), c in edges.items():
            if c == 1:
                d.line([(xs0[i], ys0[i]), (xs0[j], ys0[j])], fill=(90, 90, 90), width=1)
    d.text((8, 6), "Forfra", fill="black")
    d.text((half + 8, 6), "Fra siden", fill="black")
    d.text((8, size - 30), f"Storste flytting: {mag.max():.1f} mm", fill="black")
    d.text((8, size - 16), "bla = uendret, rod = 10 mm+", fill="black")
    return im


# Sjekk av klikkede punkter -------------------------------------------------
def check_front_points(pts) -> list[str]:
    """Enkle tester som fanger de vanligste klikkfeilene (feil rekkefolge / side)."""
    p = np.array(pts, float)
    warn = []
    def left(a, b, what):
        if not p[a, 0] < p[b, 0]:
            warn.append(f"{what}: punkt {a + 1} skal vaere til venstre for punkt {b + 1}.")
    def above(a, b, what):
        if not p[a, 1] < p[b, 1]:
            warn.append(f"{what}: punkt {a + 1} skal vaere over punkt {b + 1}.")
    left(1, 2, "Oyenbryn"); left(3, 4, "Venstre oye"); left(4, 5, "Oyne"); left(5, 6, "Hoyre oye")
    left(9, 10, "Neseborr"); left(11, 12, "Munnviker"); left(16, 17, "Kjeve")
    above(0, 7, "Panne/neserot"); above(7, 8, "Neserot/nesetupp"); above(8, 13, "Nese/overleppe")
    above(13, 14, "Lepper"); above(14, 15, "Underleppe/hake")
    for a in (3, 6):
        above(1 if a == 3 else 2, a, "Bryn over oye")
    if len(p) >= 22:
        above(18, 19, "Venstre oyelokk"); above(20, 21, "Hoyre oyelokk")
        above(1, 18, "Bryn over overlokk"); above(2, 20, "Bryn over overlokk")
    eye_w = np.linalg.norm(p[6] - p[3])
    if eye_w > 0:
        # ansikt rett forfra: nesetuppen omtrent midt mellom oynene
        mid = (p[4, 0] + p[5, 0]) / 2
        if abs(p[8, 0] - mid) > 0.18 * eye_w:
            warn.append("Nesetuppen er langt fra midten - er bildet tatt rett forfra?")
        if abs(p[3, 1] - p[6, 1]) > 0.25 * eye_w:
            warn.append("Oynene er pa veldig ulik hoyde - hodet er kanskje skjevt.")
    return warn


def check_side_points(pts) -> list[str]:
    p = np.array(pts, float)
    warn = []
    order = [0, 1, 2, 3, 4, 5]  # panne, neserot, nesetupp, overleppe, underleppe, hake: ovenfra og ned
    for a, b in zip(order, order[1:]):
        if not p[a, 1] < p[b, 1]:
            warn.append(f"Profil: punkt {a + 1} skal vaere over punkt {b + 1}.")
    facing = np.sign(p[2, 0] - p[6, 0])
    if facing == 0 or np.sign(p[2, 0] - p[1, 0]) != facing:
        warn.append("Profil: nesetuppen skal stikke lengst frem (punkt 3).")
    return warn
