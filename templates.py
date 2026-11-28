"""
templates.py - malbibliotek: finner face-mapper, lager en indeks og
foreslar malen som passer best til bildene.

En "mal" er en vanlig PES 2021 face-mappe:
    <ID>/#Win/face.fpk  og  <ID>/sourceimages/#windx11/face_bsm_alp.ftex (eller .dds)

For hver mal lagres (i templates_index.json, sa neste skanning gar fort):
  - 18 landemerker i 3D (fra face_high.fmdl via UV, samme metode som shape.py)
  - hudfarge (median av kinnene pa teksturen)
Poeng for en mal = forskjell i ansiktsproporsjoner (forfra + profil, uten
storrelse/rotasjon) + litt forskjell i hudfarge. Lavest er best.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

import fmdl
import shape
from ftex import ftex_mip_image

APP_DIR = Path(__file__).parent
INDEX_PATH = APP_DIR / "templates_index.json"
OWN_TEMPLATES = APP_DIR / "templates"
INDEX_VERSION = 2
EYE_LIMIT = 1.8   # over dette: ujevne oyne i modellen


@dataclass
class Candidate:
    player_dir: str
    tex_path: str          # face_bsm_alp.ftex/.dds
    landmarks: list        # 18 x 3 (meter)
    skin: list             # RGB
    eye_balance: float = 1.0
    score: float = 0.0
    shape_err: float = 0.0
    skin_err: float = 0.0

    @property
    def name(self):
        p = Path(self.player_dir)
        return f"{p.name}  ({p.parent.parent.parent.parent.parent.name if len(p.parts) > 6 else p.parent.name})"


def find_face_dirs(root) -> list[Path]:
    """Alle mapper under root som har #Win/face.fpk og en face_bsm_alp-tekstur."""
    out = []
    for dirpath, dirnames, filenames in os.walk(root):
        d = Path(dirpath)
        if d.name.lower() == "#win" and "face.fpk" in [f.lower() for f in filenames]:
            player = d.parent
            tex_dir = player / "sourceimages" / "#windx11"
            for name in ("face_bsm_alp.ftex", "face_bsm_alp.dds"):
                if (tex_dir / name).exists():
                    out.append(player)
                    break
    return sorted(set(out))


def _tex_path(player: Path) -> Path:
    tex_dir = player / "sourceimages" / "#windx11"
    ft = tex_dir / "face_bsm_alp.ftex"
    return ft if ft.exists() else tex_dir / "face_bsm_alp.dds"


def _small_texture(tex: Path) -> Image.Image:
    if tex.suffix.lower() == ".ftex":
        return ftex_mip_image(tex, 2)
    return Image.open(tex).convert("RGB").resize((256, 256))


def _skin_color(small: Image.Image, template_pts) -> list:
    t = np.array(template_pts, float) * (small.width / 1024.0)
    a = np.asarray(small.convert("RGB")).astype(np.float32)
    vals = []
    for c in ((t[3] + t[8]) / 2, (t[6] + t[8]) / 2):
        x, y, r = int(c[0]), int(c[1]), max(2, int(small.width * 0.02))
        vals.append(a[y - r:y + r, x - r:x + r].reshape(-1, 3))
    return np.median(np.vstack(vals), axis=0).round(1).tolist()


def analyse(player: Path, template_pts) -> Candidate | None:
    try:
        fm = fmdl.Fmdl(fmdl.fpk_read(player / "#Win" / "face.fpk", "face_high.fmdl"))
        if len(fm.meshes) <= shape.FACE_MESH:
            return None
        lm = shape.model_landmarks(fm, template_pts)
        eb = shape.eye_balance(fm, template_pts)
        tex = _tex_path(player)
        skin = _skin_color(_small_texture(tex), template_pts)
    except Exception:  # noqa: BLE001 - odelagte/ukjente filer hoppes over
        return None
    return Candidate(str(player), str(tex), lm.round(5).tolist(), skin, eye_balance=round(eb, 2))


def load_index() -> dict:
    try:
        d = json.loads(INDEX_PATH.read_text(encoding="utf-8"))
        if d.get("version") == INDEX_VERSION:
            return d
    except Exception:  # noqa: BLE001
        pass
    return {"version": INDEX_VERSION, "items": {}}


def save_index(d: dict):
    try:
        INDEX_PATH.write_text(json.dumps(d), encoding="utf-8")
    except Exception:  # noqa: BLE001
        pass


def scan(roots, template_pts=None, progress=None) -> list[Candidate]:
    """Skanner mappene (bruker indeksen for uendrede mapper)."""
    template_pts = template_pts or shape.load_template_pts()
    idx = load_index()
    items = idx["items"]
    dirs = []
    for r in roots:
        if r and Path(r).exists():
            dirs += find_face_dirs(r)
    out = []
    for i, player in enumerate(dirs):
        key = str(player)
        try:
            mtime = (player / "#Win" / "face.fpk").stat().st_mtime + _tex_path(player).stat().st_mtime
        except OSError:
            continue
        it = items.get(key)
        if it and abs(it.get("mtime", 0) - mtime) < 1e-3:
            c = Candidate(key, it["tex"], it["lm"], it["skin"], eye_balance=it.get("eyes", 1.0))
        else:
            c = analyse(player, template_pts)
            if c is None:
                continue
            items[key] = {"mtime": mtime, "tex": c.tex_path, "lm": c.landmarks, "skin": c.skin,
                          "eyes": c.eye_balance}
        out.append(c)
        if progress and (i % 10 == 0 or i == len(dirs) - 1):
            progress(i + 1, len(dirs))
    save_index(idx)
    return out


# ---------------------------------------------------------------------------
def _procrustes_err(a: np.ndarray, b: np.ndarray) -> float:
    """Restfeil etter beste likeformethetstilpasning (uten storrelse). 0 = like proporsjoner."""
    a = a - a.mean(0)
    b = b - b.mean(0)
    a /= np.linalg.norm(a) + 1e-12
    b /= np.linalg.norm(b) + 1e-12
    U, S, Vt = np.linalg.svd(b.T @ a)
    return float(max(0.0, 1.0 - S.sum() ** 2) ** 0.5)


CORE = [i for i in range(18) if i not in (16, 17)]


def rank(cands: list[Candidate], front_pts, side_pts=None, photo_skin=None,
         skin_weight=0.35) -> list[Candidate]:
    f = np.array(front_pts, float)[:18] * [1, -1]
    s_idx = [i for _, i in shape.PROFILE_LANDMARKS]
    if side_pts is not None and len(side_pts) == len(s_idx):
        s = np.array(side_pts, float) * [1, -1]
        if s[2, 0] < s[6, 0]:
            s[:, 0] *= -1
    else:
        s = None
    for c in cands:
        lm = np.array(c.landmarks, float)
        err = _procrustes_err(f[CORE], lm[CORE][:, :2])
        # kjevebredde i forhold til oyebredde (kjeven er ikke med i tilpasningen over)
        jw_f = abs(f[17, 0] - f[16, 0]) / (abs(f[6, 0] - f[3, 0]) + 1e-9)
        jw_m = abs(lm[17, 0] - lm[16, 0]) / (abs(lm[6, 0] - lm[3, 0]) + 1e-9)
        err += 0.08 * abs(np.log(jw_f / jw_m))
        if s is not None:
            err = 0.6 * err + 0.4 * _procrustes_err(s, lm[s_idx][:, [2, 1]])
        c.shape_err = err
        if photo_skin is not None:
            a = np.array(photo_skin, float)
            b = np.array(c.skin, float)
            # sammenlign fargetone (uavhengig av lysstyrke) og litt lysstyrke
            ca, cb = a / (a.sum() + 1e-6), b / (b.sum() + 1e-6)
            c.skin_err = float(np.linalg.norm(ca - cb) * 10 + abs(a.mean() - b.mean()) / 255 * 0.5)
        else:
            c.skin_err = 0.0
        c.score = c.shape_err + skin_weight * c.skin_err * 0.1
        if c.eye_balance > EYE_LIMIT:
            c.score += 1.0  # skjeve oyne i modellen: sorter bakerst
    return sorted(cands, key=lambda c: c.score)


def photo_skin_color(photo: Image.Image, front_pts) -> list | None:
    p = np.array(front_pts, float)
    if len(p) < 9:
        return None
    eye_w = np.linalg.norm(p[6] - p[3])
    a = np.asarray(photo.convert("RGB")).astype(np.float32)
    vals = []
    for c in ((p[3] + p[8]) / 2, (p[6] + p[8]) / 2):
        x, y, r = int(c[0]), int(c[1]), max(2, int(eye_w * 0.08))
        vals.append(a[max(0, y - r):y + r, max(0, x - r):x + r].reshape(-1, 3))
    return np.median(np.vstack(vals), axis=0).tolist()


def thumbnail(c: Candidate, size=140) -> Image.Image:
    img = _small_texture(Path(c.tex_path)).convert("RGB")
    w = img.width
    return img.crop((int(w * 0.12), int(w * 0.08), int(w * 0.88), int(w * 0.84))).resize((size, size))
