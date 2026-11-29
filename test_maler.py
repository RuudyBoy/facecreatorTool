"""
test_maler.py - kjorer mange maler gjennom hele programmet (presis modus,
tekstur og eksport til en midlertidig mappe) og skriver en rapport.

Bruk:  dobbeltklikk test_maler.bat, eller
       python test_maler.py prosjekt.json [antall maler] [mappe ...]

Rapporten (maltest_rapport.txt) kan sendes til utvikleren - den inneholder
bare mal-ID-er og feilmeldinger, ingen bilder.
"""
from __future__ import annotations

import json
import random
import shutil
import sys
import tempfile
import time
import traceback
from pathlib import Path

import numpy as np

import autopoints
import dense
import facecore as fc
import shape
import templates
from PIL import Image, ImageOps

APP_DIR = Path(__file__).parent
REPORT = APP_DIR / "maltest_rapport.txt"


def default_roots():
    try:
        cfg = json.loads((APP_DIR / "facecreator_config.json").read_text(encoding="utf-8"))
        if cfg.get("template_roots"):
            return cfg["template_roots"]
    except Exception:  # noqa: BLE001
        pass
    return [r"D:\SP Football Life 2027\SiderAddons\livecpk", str(templates.OWN_TEMPLATES)]


def test_one(player: Path, photo, photo_dense, pts22, side_pts, tmp: Path) -> tuple[str, str]:
    tex_path = templates._tex_path(player)
    t0 = time.time()
    img = fc.load_rgba(str(tex_path))
    w, h = img.size
    tp_px = [[x * w / 1024.0, y * h / 1024.0] for x, y in shape.load_template_pts()]
    tp1024 = shape.load_template_pts()
    s = shape.ShapeSettings()
    fit = dense.prepare(str(tex_path), img, photo_dense, s, tp1024, side_pts)
    if fit is None:
        return "ADVARSEL", "presis modus ikke mulig (fant ikke ansikt pa 3D-modellen)"
    proj = fit.project_texture(photo, img.size, hairline_px=pts22[0])
    face, mask = fc.build_face(photo, img, pts22, tp_px, fc.Settings(color_mode="template_to_photo"),
                               projected=proj)
    files = fc.export_player(face, str(tex_path), str(tmp), "999999", front_pts=pts22, side_pts=side_pts,
                             shape_settings=s, template_pts=tp_px,
                             photo_mask=np.asarray(mask, np.float32) / 255.0, field=fit.field, hide_beard=True)
    from ftex import ftex_to_image
    chk = ftex_to_image(str(tmp / "999999" / "sourceimages" / "#windx11" / "face_bsm_alp.ftex"))
    diff = np.abs(np.asarray(chk, np.float32) - np.asarray(face, np.float32)).mean()
    shutil.rmtree(tmp / "999999", ignore_errors=True)
    if diff > 12:
        return "FEIL", f"ftex-fila ble feil (avvik {diff:.0f})"
    info = [f"{w}x{h}", f"hudmesh {shape.face_mesh(fit.fm)}", f"{len(fit.valid)} pkt",
            f"oyne {shape.eye_balance(fit.fm, tp1024):.1f}", f"{time.time() - t0:.1f}s"]
    if "advarsel" in files:
        return "ADVARSEL", files["advarsel"] + "  | " + ", ".join(info)
    return "OK", ", ".join(info)


def main():
    args = sys.argv[1:]
    if not args:
        from tkinter import Tk, filedialog
        Tk().withdraw()
        p = filedialog.askopenfilename(title="Velg prosjektfila di (.json)", filetypes=[("Prosjekt", "*.json")])
        if not p:
            return
        args = [p]
    proj = fc.Project.load(args[0])
    n_max = int(args[1]) if len(args) > 1 else 40
    roots = args[2:] or default_roots()
    photo_path = Path(proj.photo_path)
    if not photo_path.exists():
        photo_path = Path(args[0]).parent / photo_path.name
    photo = ImageOps.exif_transpose(Image.open(photo_path)).convert("RGB")
    if proj.photo_rotation:
        photo = photo.rotate(90 * proj.photo_rotation, expand=True)
    print("Finner ansikt i fotoet ...")
    pts22, photo_dense = autopoints.detect_front_full(photo)
    if photo_dense is None:
        print("Fant ikke ansikt i fotoet.")
        return
    side_pts = proj.side_pts if len(proj.side_pts or []) == shape.N_PROFILE else None
    dirs = []
    for r in roots:
        if r and Path(r).exists():
            print("Leter i", r)
            dirs += templates.find_face_dirs(r)
    print(f"Fant {len(dirs)} face-mapper")
    random.seed(1)
    if len(dirs) > n_max:
        dirs = random.sample(dirs, n_max)
    lines = [f"Maltest {time.strftime('%Y-%m-%d %H:%M')}  ({len(dirs)} maler)", ""]
    counts = {}
    with tempfile.TemporaryDirectory() as td:
        for i, d in enumerate(dirs, 1):
            try:
                status, msg = test_one(d, photo, photo_dense, pts22, side_pts, Path(td))
            except Exception as e:  # noqa: BLE001
                tb = traceback.extract_tb(e.__traceback__)
                where = " <- ".join(f"{Path(f.filename).name}:{f.lineno}" for f in reversed(tb[-4:]))
                status, msg = "FEIL", f"{type(e).__name__}: {e}  [{where}]"
            counts[status] = counts.get(status, 0) + 1
            line = f"{status:9s} {d.name:12s} {msg}"
            print(f"[{i}/{len(dirs)}] {line}")
            lines.append(line)
    lines += ["", "Sum: " + ", ".join(f"{k} {v}" for k, v in sorted(counts.items()))]
    REPORT.write_text("\n".join(lines), encoding="utf-8")
    print("\nRapport lagret:", REPORT)


if __name__ == "__main__":
    main()
