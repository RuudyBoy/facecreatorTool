"""
eget_hode.py - lager en ferdig spillermappe med «Eget hode» uten GUI.

Bruk (Windows, i app-mappa):
  .venv\\Scripts\\python.exe eget_hode.py --forfra foto.jpg --profil side.jpg ^
      --basis "D:\\...\\face\\real\\108402" --id 123456 --ut out

--basis er en face-mappe (<ID> med #Win\\face.fpk og sourceimages\\#windx11).
Den gir bare «nettet» spillet trenger; formen og teksturen kommer fra bildene.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from PIL import Image, ImageOps

import autopoints
import facecore as fc
import ownhead
import shape


def open_photo(p) -> Image.Image:
    return ImageOps.exif_transpose(Image.open(p)).convert("RGB")


def find_texture(basis: Path) -> Path:
    d = basis / "sourceimages" / "#windx11"
    for name in ("face_bsm_alp.ftex", "face_bsm_alp.dds", "face_bsm_alp.png"):
        if (d / name).exists():
            return d / name
    raise SystemExit(f"Fant ikke face_bsm_alp i {d}")


def run(front_path, side_path, basis, player_id, out, settings=None, log=print):
    s = settings or ownhead.OwnHeadSettings()
    front = open_photo(front_path)
    side = open_photo(side_path) if side_path else None
    log("Finner 478 ansiktspunkter forfra ...")
    pts22, mesh = autopoints.detect_front_full(front)
    if mesh is None:
        raise SystemExit("Fant ikke ansiktet i fotoet forfra.")
    side_pts = None
    if side is not None:
        log("Leser profilkurven fra sidebildet ...")
        side_pts = autopoints.detect_profile(side)
        if side_pts is None:
            log("  Fant ikke profilen - bruker bare fotoet forfra.")
    tex_path = find_texture(Path(basis))
    tmpl = fc.load_rgba(str(tex_path))
    log("Bygger ditt eget hode og legger basismodellen over ...")
    fit = ownhead.prepare(str(tex_path), tmpl, mesh, s, side, side_pts)
    if fit is None:
        raise SystemExit("Basismappa mangler #Win/face.fpk, eller ansiktet ble ikke funnet pa modellen.")
    log("Lager tekstur fra begge bildene ...")
    projected = fit.project_texture(front, tmpl.size, hairline_px=pts22[0])
    tpts = shape.load_template_pts()
    tpts = [[x * tmpl.width / 1024.0, y * tmpl.height / 1024.0] for x, y in tpts]
    face, mask = fc.build_face(front, tmpl, pts22, tpts, fc.Settings(color_mode="template_to_photo"),
                               projected=projected)
    log("Eksporterer spillermappe ...")
    files = fc.export_player(face, str(tex_path), out, player_id, front_pts=pts22, side_pts=side_pts,
                             template_pts=tpts, field=fit.field, hide_beard=True)
    prev = Path(out) / player_id / "preview"
    prev.mkdir(parents=True, exist_ok=True)
    ownhead.preview_render(fit, face, 520).save(prev / "eget_hode.png")
    files["forhandsvisning"] = str(prev / "eget_hode.png")
    return files, fit, face


def main(argv=None):
    ap = argparse.ArgumentParser(description="Eget hode fra foto forfra + profil")
    ap.add_argument("--forfra", required=True)
    ap.add_argument("--profil")
    ap.add_argument("--basis", required=True, help="face-mappe som gir nettet (f.eks. ...\\real\\108402)")
    ap.add_argument("--id", required=True, help="spiller-ID (= mappenavn i spillet)")
    ap.add_argument("--ut", default="out")
    ap.add_argument("--detaljer", type=float, default=0.35, help="0 = bare ditt ansikt, 1 = mer av basisens smadetaljer")
    ap.add_argument("--dybde", type=float, default=1.0, help="skala pa dybden (nese/hake fremover)")
    ap.add_argument("--usymmetrisk", action="store_true")
    a = ap.parse_args(argv)
    s = ownhead.OwnHeadSettings(symmetric=not a.usymmetrisk, detail=a.detaljer, depth_scale=a.dybde)
    files, _, _ = run(a.forfra, a.profil, a.basis, a.id, a.ut, s)
    for k, v in files.items():
        print(f"{k}: {v}")


if __name__ == "__main__":
    sys.exit(main())
