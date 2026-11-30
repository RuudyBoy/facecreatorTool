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


def upscale_template(tmpl: Image.Image, size=2048) -> Image.Image:
    """Malen skaleres opp til 2048, sa fotoet far plass til mer detalj (spillet tar 2048)."""
    if tmpl.width >= size:
        return tmpl
    rgb = tmpl.convert("RGB").resize((size, size), Image.LANCZOS)
    a = tmpl.getchannel("A").resize((size, size), Image.LANCZOS)
    return Image.merge("RGBA", (*rgb.split(), a))


def run(front_path, side_path, basis, player_id, out, settings=None, log=print, extra_paths=None):
    s = settings or ownhead.OwnHeadSettings()
    front = open_photo(front_path)
    if getattr(s, "enhance", True):
        import upscale
        front = upscale.auto_enhance(front, log)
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
    extra = [open_photo(p) for p in (extra_paths or [])]
    fit = ownhead.prepare(str(tex_path), tmpl, mesh, s, side, side_pts, front_img=front, extra_imgs=extra, log=log)
    if fit is None:
        raise SystemExit("Basismappa mangler #Win/face.fpk, eller ansiktet ble ikke funnet pa modellen.")
    tmpl = upscale_template(tmpl)
    tpts = shape.load_template_pts()
    tpts = [[x * tmpl.width / 1024.0, y * tmpl.height / 1024.0] for x, y in tpts]
    settings_tex = fc.Settings(color_mode="template_to_photo", color_amount=1.0)
    log("Lager tekstur (%dx%d) fra begge bildene og kontrollerer den mot 3D-hodet ..." % tmpl.size)
    face, _proj, report = ownhead.auto_correct(
        fit, front, tmpl.size, lambda pr: fc.build_face(front, tmpl, pts22, tpts, settings_tex, projected=pr)[0],
        hairline_px=pts22[0], log=log)
    _f2, face_mask = fc.build_face(front, tmpl, pts22, tpts, settings_tex, projected=_proj)
    log(ownhead.report_text(report))
    log(ownhead.shape_report(fit))
    pq = ownhead.profile_quality(fit)
    if pq:
        log("ADVARSEL: " + pq)
    for w in ownhead.photo_quality(fit, front):
        log("Om bildet: " + w)
    log("Eksporterer spillermappe ...")
    files = fc.export_player(face, str(tex_path), out, player_id, front_pts=pts22, side_pts=side_pts,
                             template_pts=tpts, field=fit.field, hide_beard=True)
    nrm = ownhead.write_detail_normal(Path(out) / player_id, tex_path.parent, face, face_mask)
    if nrm:
        files["normalkart"] = nrm
    prev = Path(out) / player_id / "preview"
    prev.mkdir(parents=True, exist_ok=True)
    ownhead.preview_render(fit, face, 520).save(prev / "eget_hode.png")
    files["forhandsvisning"] = str(prev / "eget_hode.png")
    (prev / "kontroll.txt").write_text(ownhead.report_text(report) + "\n" + ownhead.shape_report(fit)
                                           + ("\n" + pq if pq else ""), encoding="utf-8")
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
    ap.add_argument("--form", type=float, default=0.4, help="0 = behold basisens hode (bare tekstur), 1 = full form fra bildene")
    ap.add_argument("--bredde", type=float, default=1.0, help=">1 = bredere/tykkere ansikt (f.eks. 1.08)")
    ap.add_argument("--lengde", type=float, default=1.0, help="<1 = kortere ansikt (f.eks. 0.93)")
    ap.add_argument("--ekstra", nargs="*", default=[], help="flere bilder av personen (litt skjevt/fra flere vinkler)")
    ap.add_argument("--uten-skarphet", action="store_true", help="ikke gjor sma bilder skarpere med AI")
    ap.add_argument("--uten-3d", action="store_true", help="ikke bruk 3D-modellen (3DDFA) for dybden")
    ap.add_argument("--uten-mica", action="store_true", help="bruk 3DDFA i stedet for MICA for hodeformen")
    ap.add_argument("--skallet", action="store_true", help="ingen frisyre, harbunnen males som hud med litt stubb")
    a = ap.parse_args(argv)
    s = ownhead.OwnHeadSettings(symmetric=not a.usymmetrisk, detail=a.detaljer, depth_scale=a.dybde,
                                  shape_amount=a.form, width_scale=a.bredde, length_scale=a.lengde,
                                  depth_3d=0.0 if a.uten_3d else 1.0,
                                  enhance=not a.uten_skarphet, mica=not a.uten_mica)
    files, _, _ = run(a.forfra, a.profil, a.basis, a.id, a.ut, s, extra_paths=a.ekstra)
    if a.skallet:
        files.update(ownhead.make_bald(Path(a.ut) / a.id, a.id))
    for k, v in files.items():
        print(f"{k}: {v}")


if __name__ == "__main__":
    sys.exit(main())
