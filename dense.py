"""
dense.py - "presis modus": 478 ansiktspunkter (MediaPipe) bade i fotoet og pa
selve 3D-modellen, og fotoet projiseres rett pa den nye hodeformen.

1. Modellens punkter: face_high-meshen rendres forfra med malens tekstur, og
   MediaPipe kjores pa bildet. Hvert punkt slas opp i dybdebufferet -> 3D-punkt
   pa modellen. (Caches per mal.)
2. Hodeform: fotoets 478 punkter tilpasses modellen (skala/rotasjon/flytting),
   forskjellen spres til hele hodet med RBF (symmetrisk, glattet, begrenset).
3. Tekstur: hver piksel i UV-kartet slas opp pa det nye 3D-hodet, projiseres
   inn i fotoet og hentes derfra. En liten restkorreksjon sorger for at oyne,
   nese og munn i teksturen treffer noyaktig samme punkter som i fotoet.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

import render3d
import shape
from fmdl import Fmdl

CACHE_PATH = Path(__file__).with_name("dense_cache.json")
CACHE_VERSION = 1

FACE_OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377,
             152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]
IRIS = list(range(468, 478))
# Punkter i ansiktskanten er usikre (avhenger av har/bakgrunn) - brukes ikke til tilpasning
UNSTABLE = set(FACE_OVAL) | set(IRIS)
# MediaPipe-indekser for nesetupp, haka og oyne (til sjekk/forhandsvisning)
NOSE_TIP, CHIN, NASION = 4, 152, 168


# ---------------------------------------------------------------------------
# 1. punkter pa modellen
def _render_front(fm: Fmdl, tex: np.ndarray, size=800):
    m = fm.meshes[shape.face_mesh(fm)]
    P, UV, F = fm.positions(m), fm.uvs(m), fm.faces(m)
    c = P.mean(0)
    sc = size * 0.8 / (P[:, 1].max() - P[:, 1].min())
    xy = np.stack([(P[:, 0] - c[0]) * sc + size / 2, size / 2 - (P[:, 1] - c[1]) * sc], 1)
    att, _, cov = render3d.rasterize(xy, P[:, 2], F, np.hstack([UV, P]).astype(np.float32), (size, size))
    th, tw = tex.shape[:2]
    col = render3d.sample(tex, att[..., 0] * (tw - 1), att[..., 1] * (th - 1))
    # oyehullene (oyeeplene er egne mesher) fylles med lys gra
    img = np.where(cov[..., None], col, 0.75)
    # bakgrunn utenfor hodet: mork gra
    return img, att[..., 2:5], cov


def model_landmarks(fm: Fmdl, tex_img: Image.Image) -> np.ndarray | None:
    import autopoints
    tex = np.asarray(tex_img.convert("RGB"), dtype=np.float32) / 255.0
    img, pos, cov = _render_front(fm, tex)
    mesh = autopoints._mesh(Image.fromarray((img * 255).astype(np.uint8)))
    if mesh is None:
        return None
    out = np.full((len(mesh), 3), np.nan)
    H, W = cov.shape
    for i, (x, y, _) in enumerate(mesh):
        xi, yi = int(round(x)), int(round(y))
        if 0 <= xi < W and 0 <= yi < H and cov[yi, xi] and i not in IRIS:
            out[i] = pos[yi, xi]
    return out


def cached_model_landmarks(fpk_path, fm: Fmdl, tex_img: Image.Image, tex_path) -> np.ndarray | None:
    key = f"{Path(fpk_path).resolve()}|{Path(tex_path).resolve()}"
    try:
        mt = Path(fpk_path).stat().st_mtime + Path(tex_path).stat().st_mtime
    except OSError:
        mt = 0
    try:
        cache = json.loads(CACHE_PATH.read_text(encoding="utf-8"))
        if cache.get("version") != CACHE_VERSION:
            cache = {"version": CACHE_VERSION, "items": {}}
    except Exception:  # noqa: BLE001
        cache = {"version": CACHE_VERSION, "items": {}}
    it = cache["items"].get(key)
    if it and abs(it["mtime"] - mt) < 1e-3:
        return np.array(it["lm"], dtype=float)
    lm = model_landmarks(fm, tex_img)
    if lm is None:
        return None
    cache["items"][key] = {"mtime": mt, "lm": np.where(np.isnan(lm), None, lm.round(6)).tolist()}
    try:
        CACHE_PATH.write_text(json.dumps(cache), encoding="utf-8")
    except Exception:  # noqa: BLE001
        pass
    return np.array(cache["items"][key]["lm"], dtype=float)


# ---------------------------------------------------------------------------
# 2. hodeform
def _similarity(src: np.ndarray, dst: np.ndarray):
    """Returnerer (s, R, t) slik at s*R@src + t ~ dst (2D)."""
    ms, md = src.mean(0), dst.mean(0)
    s0, d0 = src - ms, dst - md
    U, S, Vt = np.linalg.svd(d0.T @ s0)
    D = np.eye(2)
    if np.linalg.det(U @ Vt) < 0:
        D[1, 1] = -1
    R = U @ D @ Vt
    s = (S * np.diag(D)).sum() / (s0 ** 2).sum()
    return s, R, md - s * R @ ms


def mirror_pairs(lm: np.ndarray, tol=0.006) -> np.ndarray:
    """For hvert punkt: indeksen til speilpunktet (eller -1)."""
    out = np.full(len(lm), -1)
    ok = ~np.isnan(lm[:, 0])
    idx = np.where(ok)[0]
    for i in idx:
        q = lm[i] * [-1, 1, 1]
        d = np.linalg.norm(lm[idx] - q, axis=1)
        j = idx[np.argmin(d)]
        if d.min() < tol:
            out[i] = j
    return out


class Fit:
    """Alt som trengs for a lage hodeform og tekstur fra fotoets 478 punkter."""

    def __init__(self, fm: Fmdl, model_lm: np.ndarray, photo_lm: np.ndarray, s: shape.ShapeSettings,
                 template_pts=None, side_pts=None, z_weight=0.5):
        self.fm = fm
        valid = ~np.isnan(model_lm[:, 0])
        valid[len(photo_lm):] = False
        self.valid = np.where(valid)[0]
        if len(self.valid) < 150:
            raise ValueError(f"Fant bare {len(self.valid)} ansiktspunkter pa malens 3D-modell. "
                             "Prov en annen mal, eller ta av Presis modus.")
        L = model_lm[self.valid]
        Q = photo_lm[self.valid]
        stable = np.array([i not in UNSTABLE for i in self.valid])
        # foto (x, y ned) -> modell (x, y opp): flipp y, tilpass 2D-likeformethet
        q2 = Q[:, :2] * [1, -1]
        sc, R, t = _similarity(q2[stable], L[stable, :2])
        self.photo_to_model = (sc, R, t)
        txy = (sc * (R @ q2.T)).T + t
        # dybde fra MediaPipe (usikker): bare delvis vekt
        qz = -Q[:, 2] * sc
        qz += (L[stable, 2] - qz[stable]).mean()
        tz = L[:, 2] + z_weight * (qz - L[:, 2])
        disp = np.column_stack([txy, tz]) - L
        if side_pts is not None and template_pts is not None and len(side_pts) == shape.N_PROFILE:
            disp[:, 2] += self._profile_dz(L, disp, template_pts, photo_lm, side_pts)
        if s.symmetric:
            pairs = mirror_pairs(L)
            d2 = disp.copy()
            for i, j in enumerate(pairs):
                if j >= 0:
                    d2[i] = 0.5 * (disp[i] + disp[j] * [-1, 1, 1])
            mid = np.abs(L[:, 0]) < 0.002
            d2[mid, 0] = 0.0
            disp = d2
        disp = shape.clamp_disp(disp * s.strength, s.max_move_mm / 1000.0)
        # faste punkter pa hals og bakhode
        pts = np.vstack([fm.positions(m) for m in fm.meshes if m.vertex_count > 0])
        chin_y = L[:, 1].min()
        back_z = L[:, 2].min() - 0.05
        anc = pts[(pts[:, 1] < chin_y - 0.035) | (pts[:, 2] < back_z)]
        if len(anc) > 80:
            anc = anc[np.linspace(0, len(anc) - 1, 80).astype(int)]
        centers = np.vstack([L, anc])
        d = np.vstack([disp, np.zeros_like(anc)])
        reg = 1e-3 + 0.5 * s.smoothing
        self.field = shape.RBF(centers, d, s.radius * 0.75, reg=reg)
        peak = np.linalg.norm(self.field(pts), axis=1).max()
        if peak > s.max_move_mm / 1000.0:
            self.field.w *= (s.max_move_mm / 1000.0) / peak
        if s.sculpt and template_pts is not None:
            lm18 = shape.model_landmarks(fm, template_pts)
            sd = shape.sculpt_disp(len(lm18), s.sculpt)
            if np.abs(sd).sum() > 0:
                c2 = np.vstack([lm18, anc])
                self.field = shape.SumField(self.field, shape.RBF(c2, np.vstack([sd, np.zeros_like(anc)]),
                                                                  s.radius, reg=1e-3))
        self.L, self.Q = L, Q
        self.photo_full = np.asarray(photo_lm, float)

    def _profile_dz(self, L, disp, template_pts, photo_lm, side_pts):
        """Bruker profilbildet til dybde (nese, lepper, hake, panne) - som i shape.py."""
        import autopoints
        lm18 = shape.model_landmarks(self.fm, template_pts)
        front18 = [[float(photo_lm[i, 0]), float(photo_lm[i, 1])] for i in autopoints.MP_INDEX[:18]]
        tgt, known = shape.target_landmarks(lm18, front18, side_pts)
        idx = [i for _, i in shape.PROFILE_LANDMARKS]
        dz18 = tgt[idx, 2] - lm18[idx, 2]
        # trekk fra det MediaPipe allerede ga i de samme punktene
        ref = lm18[idx]
        w_near = np.exp(-((L[:, None, :] - ref[None]) ** 2).sum(-1) / 0.012 ** 2)  # (M,7)
        mp_dz = np.array([(w_near[:, k] * disp[:, 2]).sum() / (w_near[:, k].sum() + 1e-9) for k in range(len(idx))])
        corr = dz18 - mp_dz
        # spre korreksjonen mykt, speilet til begge sider
        Lm = L.copy()
        Lm[:, 0] = -np.abs(Lm[:, 0])
        rm = ref.copy()
        rm[:, 0] = -np.abs(rm[:, 0])
        w = 1.0 / (np.linalg.norm(Lm[:, None, :] - rm[None], axis=2) + 0.008) ** 2
        return (w * corr).sum(1) / w.sum(1)

    # ---- tekstur ----
    def project_texture(self, photo: Image.Image, tex_size, template_pts=None, hairline_px=None):
        """Returnerer (foto lagt pa UV-kartet HxWx3, dekning HxW 0..1)."""
        fm = self.fm
        m = fm.meshes[shape.face_mesh(fm)]
        P0, UV, F = fm.positions(m), fm.uvs(m), fm.faces(m)
        P1 = P0 + self.field(P0)
        sc, R, t = self.photo_to_model
        Rinv = R.T

        def to_photo(xyz):
            xy = (Rinv @ ((xyz[:, :2] - t).T)).T / sc
            return xy * [1, -1]
        # restkorreksjon: punktene pa det nye hodet skal treffe fotoets punkter
        L1 = self.L + self.field(self.L)
        res = self.Q[:, :2] - to_photo(L1)
        stable = np.array([i not in IRIS for i in self.valid])
        res_field = shape.RBF(self.L[stable], res[stable], 0.012, reg=1e-3)

        # normaler pa det nye hodet (for synlighet)
        n = np.zeros_like(P1)
        fn = np.cross(P1[F[:, 1]] - P1[F[:, 0]], P1[F[:, 2]] - P1[F[:, 0]])
        for k in range(3):
            np.add.at(n, F[:, k], fn)
        n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
        if np.median(n[:, 2]) < 0:
            n = -n
        W, H = tex_size
        uvpx = UV * [W - 1, H - 1]
        # alt regnes per verteks og interpoleres over trekantene (raskt)
        vxy = to_photo(P1) + res_field(P0)
        nz_v = n[:, 2]
        attrs = np.column_stack([vxy, nz_v, P1[:, 2]]).astype(np.float32)
        att, _, cov = render3d.rasterize(uvpx, P1[:, 2], F, attrs, (W, H))  # overlapp i UV: fremste vinner
        sel = cov
        xy, nz, pz = att[sel][:, 0:2], att[sel][:, 2], att[sel][:, 3]
        ph = np.asarray(photo.convert("RGB"), dtype=np.float32) / 255.0
        cols = render3d.sample(ph, xy[:, 0], xy[:, 1])
        # synlighet: vender mot kameraet + ikke skjult bak nesa
        facing = np.clip((nz - 0.12) / 0.33, 0, 1)
        facing = facing * facing * (3 - 2 * facing)
        occl = self._occlusion(P1, F, to_photo, res_field(P0), xy, pz)
        # ansiktsomradet i fotoet (ansiktsoval, forlenget opp til harfestet)
        region = self._face_region(photo.size, hairline_px)
        inreg = render3d.sample(region[..., None], xy[:, 0], xy[:, 1])[:, 0]
        cover_vals = facing * occl * inreg
        warped = np.zeros((H, W, 3), np.float32)
        cover = np.zeros((H, W), np.float32)
        warped[sel] = cols
        cover[sel] = cover_vals
        return warped, cover

    def _occlusion(self, P1, F, to_photo, res_v, xy_texels, pz_texels):
        lo = xy_texels.min(0) - 5
        hi = xy_texels.max(0) + 5
        size = 512
        k = size / max(hi - lo)
        vxy = (to_photo(P1) + res_v - lo) * k
        zb_att, zb, cov = render3d.rasterize(vxy, P1[:, 2], F, P1[:, 2:3].astype(np.float32), (size, size))
        zb = np.where(cov, zb, -np.inf)
        txy = (xy_texels - lo) * k
        xi = np.clip(txy[:, 0].astype(int), 0, size - 1)
        yi = np.clip(txy[:, 1].astype(int), 0, size - 1)
        front = zb[yi, xi]
        behind = front - pz_texels
        return np.clip(1.0 - (behind - 0.002) / 0.004, 0, 1)

    def _face_region(self, photo_size, hairline_px):
        from PIL import ImageDraw, ImageFilter
        Wp, Hp = photo_size
        full = self.photo_full[:, :2]   # alle fotopunkter, ogsa de som ikke fantes pa modellen
        oval = np.array([full[i] for i in FACE_OVAL if not np.isnan(full[i, 0])])
        top = full[10]
        eye_y = np.nanmean(full[[33, 263], 1])
        if hairline_px is not None and not np.isnan(top[0]):
            lift = max(0.0, top[1] - hairline_px[1]) * 0.9
            cx = np.nanmean(oval[:, 0])
            half = (oval[:, 0].max() - oval[:, 0].min()) / 2
            above = oval[:, 1] < eye_y
            k = np.clip(1 - np.abs(oval[:, 0] - cx) / half, 0, 1) ** 0.5
            oval[above, 1] -= lift * k[above] * np.clip((eye_y - oval[above, 1]) / (eye_y - top[1] + 1e-6), 0, 1)
        # krymp litt inn mot midten (kanten er ofte bakgrunn/har)
        c = oval.mean(0)
        oval = c + (oval - c) * 0.97
        im = Image.new("L", (Wp, Hp), 0)
        ImageDraw.Draw(im).polygon([tuple(p) for p in oval], fill=255)
        face_w = oval[:, 0].max() - oval[:, 0].min()
        im = im.filter(ImageFilter.GaussianBlur(float(max(2.0, face_w * 0.03))))
        return np.asarray(im, np.float32) / 255.0


# ---------------------------------------------------------------------------
# skjegg-mesher
def beard_reference(fm: Fmdl, template_pts) -> dict:
    """Nesetupp, hakebunn og ansiktsdybde fra de 18 UV-landemerkene."""
    lm = shape.model_landmarks(fm, template_pts)
    return {"nose_y": float(lm[8, 1]), "chin": lm[15], "face_z": float(np.median(lm[:, 2]))}


def beard_meshes(fm: Fmdl, ref: dict, skip=None) -> list[int]:
    """Mesher som stort sett ligger rundt munn/hake/kjeve foran i ansiktet (skjegg/bart)."""
    nose_y, chin, face_z = ref["nose_y"], ref["chin"], ref["face_z"]
    if skip is None:
        skip = {shape.face_mesh(fm), *shape.rigid_meshes(fm)}
    out = []
    for m in fm.meshes:
        if m.index in skip or m.vertex_count < 10 or m.pos_offset is None:
            continue
        p = fm.positions(m)
        if len(np.unique(p.round(4), axis=0)) <= 1:
            continue
        zone = (p[:, 1] < nose_y + 0.005) & (p[:, 1] > chin[1] - 0.03) & (p[:, 2] > face_z - 0.045)
        if zone.mean() > 0.6:
            out.append(m.index)
    return out


def hide_meshes(fm: Fmdl, indices):
    """Skjuler mesher ved a samle alle verteksene i ett punkt (samme triks som i spillets egne filer)."""
    for i in indices:
        m = fm.meshes[i]
        p = fm.positions(m)
        c = p.mean(0) - [0, 0, 0.03]
        fm.set_positions(m, np.repeat(c[None], len(p), 0).astype(np.float32))


def prepare(template_tex_path, template_img: Image.Image, photo_lm, s: shape.ShapeSettings,
            template_pts=None, side_pts=None) -> "Fit | None":
    """Lager Fit for malen (None hvis malen ikke ligger i en face-mappe med face.fpk)."""
    from fmdl import fpk_read
    import facecore
    pdir = facecore.template_player_dir(template_tex_path)
    if pdir is None or not (pdir / "#Win" / "face.fpk").exists():
        return None
    fpk = pdir / "#Win" / "face.fpk"
    fm = Fmdl(fpk_read(fpk, "face_high.fmdl"))
    mlm = cached_model_landmarks(fpk, fm, template_img, template_tex_path)
    if mlm is None:
        return None
    return Fit(fm, mlm, np.asarray(photo_lm, float), s, template_pts, side_pts if s.use_side else None)


def preview_render(fit: Fit, texture: Image.Image, size=440) -> Image.Image:
    """Det nye hodet med ferdig tekstur: forfra og skratt fra siden (med litt lys)."""
    from PIL import ImageDraw
    fm = fit.fm
    T = np.asarray(texture.convert("RGB"), np.float32) / 255.0
    th, tw = T.shape[:2]
    out = Image.new("RGB", (size, size), (45, 45, 45))
    half = size // 2
    m = fm.meshes[shape.face_mesh(fm)]
    P0, UV, F = fm.positions(m), fm.uvs(m), fm.faces(m)
    P = P0 + fit.field(P0)
    n = np.zeros_like(P)
    fn = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]])
    for k in range(3):
        np.add.at(n, F[:, k], fn)
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    if np.median(n[:, 2]) < 0:
        n = -n
    c = np.array([0.0, P[:, 1].mean(), P[:, 2].mean()])
    sc = half * 0.95 / (P[:, 1].max() - P[:, 1].min())
    for i, yaw in enumerate((0, 35)):
        a = np.radians(yaw)
        R = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
        Q = (P - c) @ R.T
        nn = n @ R.T
        light = np.clip(0.55 + 0.45 * (nn @ np.array([0.3, 0.4, 0.86])), 0.3, 1.1)
        xy = np.stack([Q[:, 0] * sc + half / 2, size / 2 - Q[:, 1] * sc], 1)
        att, _, cov = render3d.rasterize(xy, Q[:, 2], F, np.column_stack([UV, light]).astype(np.float32),
                                         (half, size))
        col = render3d.sample(T, att[..., 0] * (tw - 1), att[..., 1] * (th - 1)) * att[..., 2:3]
        img = np.where(cov[..., None], np.clip(col, 0, 1), 45 / 255)
        out.paste(Image.fromarray((img * 255).astype(np.uint8)), (i * half, 0))
    d = ImageDraw.Draw(out)
    mag = np.linalg.norm(fit.field(P0), axis=1).max() * 1000
    d.text((8, 6), "Forfra", fill="white")
    d.text((half + 8, 6), "Fra siden", fill="white")
    d.text((8, size - 30), f"Presis modus - storste flytting {mag:.1f} mm", fill="white")
    d.text((8, size - 16), "(oyeeplene vises ikke her, men er med i spillet)", fill="white")
    return out
