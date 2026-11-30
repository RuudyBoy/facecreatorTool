"""
facecreator_gui.py - Windows-vennlig GUI (Tkinter, folger med Python).

Start:  dobbeltklikk start.bat   (eller: python facecreator_gui.py)
Krever: pip install pillow numpy
"""
from __future__ import annotations

import json
import os
import tkinter as tk
from dataclasses import asdict
from pathlib import Path
from tkinter import colorchooser, filedialog, messagebox, ttk

import numpy as np
from PIL import Image, ImageOps, ImageTk

import autopoints
import dense
import facecore as fc
import ownhead
import shape
import templates
import hairlib

BALD = "__skallet__"   # frisyrevalg: ingen frisyre, harbunnen males som hud

VIEW = 440  # storrelse pa hvert lerret i piksler


def open_photo(path) -> Image.Image:
    """Apner foto og retter opp rotasjon fra mobilkamera (EXIF)."""
    img = Image.open(path)
    try:
        img = ImageOps.exif_transpose(img)
    except Exception:  # noqa: BLE001
        pass
    return img.convert("RGB")


class Panel:
    """Et lerret som viser et bilde og lar deg klikke/dra landemerker.

    Mus: venstreklikk = sett punkt / dra punkt, hjul = zoom,
    hoyre knapp + dra = flytt bildet, hoyreklikk (uten a dra) = angre siste punkt.
    """

    def __init__(self, app, parent, title, color, names, rotatable=False, auto_cmd=None):
        self.app, self.color, self.names = app, color, names
        frame = ttk.LabelFrame(parent, text=title)
        frame.pack(side=tk.LEFT, padx=4, pady=4)
        self.canvas = tk.Canvas(frame, width=VIEW, height=VIEW, bg="#222", cursor="crosshair")
        self.canvas.pack()
        self.rotation = 0  # antall kvart-omdreininger mot klokka
        bar = ttk.Frame(frame)
        bar.pack(fill=tk.X)
        ttk.Button(bar, text="+", width=3, command=lambda: self.zoom_at(VIEW / 2, VIEW / 2, 1.5)).pack(side=tk.LEFT)
        ttk.Button(bar, text="-", width=3, command=lambda: self.zoom_at(VIEW / 2, VIEW / 2, 1 / 1.5)).pack(side=tk.LEFT)
        ttk.Button(bar, text="Hele", width=5, command=self.fit).pack(side=tk.LEFT, padx=2)
        ttk.Button(bar, text="Angre", width=6, command=self.undo).pack(side=tk.LEFT, padx=2)
        if rotatable:
            ttk.Button(bar, text="Roter V", command=lambda: self.rotate(1)).pack(side=tk.LEFT, padx=2)
            ttk.Button(bar, text="Roter H", command=lambda: self.rotate(-1)).pack(side=tk.LEFT, padx=2)
        if auto_cmd:
            ttk.Button(bar, text="Auto-punkter", command=auto_cmd).pack(side=tk.LEFT, padx=2)
        self.img: Image.Image | None = None
        self.base = 1.0      # skala nar hele bildet vises
        self.zoom = 1.0
        self.off = [0.0, 0.0]  # bildekoordinat i ovre venstre hjorne
        self.pts: list[list[float]] = []
        self.highlight: int | None = None  # punkt som skal markeres (veiledning)
        self.show_pts = True
        self.drag = None
        self._pan = None
        c = self.canvas
        c.bind("<Button-1>", self.on_click)
        c.bind("<B1-Motion>", self.on_drag)
        c.bind("<ButtonRelease-1>", lambda e: setattr(self, "drag", None))
        c.bind("<Button-3>", self.on_right_down)
        c.bind("<B3-Motion>", self.on_right_drag)
        c.bind("<ButtonRelease-3>", self.on_right_up)
        c.bind("<Button-2>", self.on_right_down)
        c.bind("<B2-Motion>", self.on_right_drag)
        c.bind("<MouseWheel>", lambda e: self.zoom_at(e.x, e.y, 1.25 if e.delta > 0 else 0.8))
        c.bind("<Button-4>", lambda e: self.zoom_at(e.x, e.y, 1.25))   # Linux
        c.bind("<Button-5>", lambda e: self.zoom_at(e.x, e.y, 0.8))

    # ---- koordinater ----
    @property
    def scale(self):
        return self.base * self.zoom

    def to_canvas(self, x, y):
        return (x - self.off[0]) * self.scale, (y - self.off[1]) * self.scale

    def to_image(self, cx, cy):
        return cx / self.scale + self.off[0], cy / self.scale + self.off[1]

    def fit(self):
        if self.img is None:
            return
        self.base = VIEW / max(self.img.size)
        self.zoom = 1.0
        self.off = [0.0, 0.0]
        self.redraw()

    def zoom_at(self, cx, cy, factor):
        if self.img is None:
            return
        ix, iy = self.to_image(cx, cy)
        self.zoom = min(20.0, max(1.0, self.zoom * factor))
        self.off = [ix - cx / self.scale, iy - cy / self.scale]
        self._clamp()
        self.redraw()

    def _clamp(self):
        w, h = self.img.size
        vis = VIEW / self.scale
        self.off[0] = min(max(self.off[0], 0.0), max(0.0, w - vis))
        self.off[1] = min(max(self.off[1], 0.0), max(0.0, h - vis))

    def rotate(self, quarter_turns):
        if self.img is None:
            return
        self.rotation = (self.rotation + quarter_turns) % 4
        self.pts = []
        if self is getattr(self.app, "photo", None):
            self.app.photo_dense = None
        self.set_image(self.img.rotate(90 * quarter_turns, expand=True))
        self.app.update_hint()

    @property
    def done(self):
        return len(self.pts) >= len(self.names)

    def set_image(self, img: Image.Image):
        self.img = img
        self.fit()

    def redraw(self):
        c = self.canvas
        c.delete("all")
        if self.img is None:
            c.create_text(VIEW / 2, VIEW / 2, text="Ingen bilde lastet", fill="#aaa")
            return
        vis = VIEW / self.scale
        box = (int(self.off[0]), int(self.off[1]),
               int(min(self.img.width, self.off[0] + vis + 1)), int(min(self.img.height, self.off[1] + vis + 1)))
        crop = self.img.crop(box).convert("RGB")
        sx0, sy0 = self.to_canvas(box[0], box[1])
        size = (max(1, int((box[2] - box[0]) * self.scale)), max(1, int((box[3] - box[1]) * self.scale)))
        self._tk = ImageTk.PhotoImage(crop.resize(size, Image.BILINEAR if self.zoom > 2 else Image.LANCZOS))
        c.create_image(sx0, sy0, anchor="nw", image=self._tk)
        r = 4 + min(4, self.zoom / 2)
        for i, (x, y) in enumerate(self.pts if self.show_pts else []):
            sx, sy = self.to_canvas(x, y)
            c.create_line(sx - r - 3, sy, sx + r + 3, sy, fill="white")
            c.create_line(sx, sy - r - 3, sx, sy + r + 3, fill="white")
            c.create_oval(sx - r, sy - r, sx + r, sy + r, outline=self.color, width=2)
            c.create_text(sx + r + 6, sy - r - 4, text=str(i + 1), fill="yellow", font=("Arial", 9, "bold"))
        if self.show_pts and self.highlight is not None and self.highlight < len(self.pts):
            sx, sy = self.to_canvas(*self.pts[self.highlight])
            c.create_oval(sx - 16, sy - 16, sx + 16, sy + 16, outline="#ff0", width=3)
            c.create_text(sx, sy - 26, text="her", fill="#ff0", font=("Arial", 10, "bold"))
        if self.zoom > 1.01:
            c.create_text(6, VIEW - 8, anchor="w", text=f"zoom {self.zoom:.1f}x", fill="#ff0")

    def _nearest(self, ex, ey):
        best, bd = None, 12 ** 2
        for i, (x, y) in enumerate(self.pts):
            sx, sy = self.to_canvas(x, y)
            d = (sx - ex) ** 2 + (sy - ey) ** 2
            if d < bd:
                best, bd = i, d
        return best

    def on_click(self, e):
        if self.img is None:
            return
        i = self._nearest(e.x, e.y)
        if i is not None:
            self.drag = i
            return
        if not self.done:
            self.pts.append(list(self.to_image(e.x, e.y)))
            self.redraw()
            self.app.update_hint()

    def on_drag(self, e):
        if self.drag is not None:
            self.pts[self.drag] = list(self.to_image(e.x, e.y))
            self.redraw()

    def on_right_down(self, e):
        self._pan = (e.x, e.y, list(self.off), False)

    def on_right_drag(self, e):
        if self._pan is None or self.img is None:
            return
        x0, y0, off0, _ = self._pan
        if abs(e.x - x0) + abs(e.y - y0) > 4:
            self._pan = (x0, y0, off0, True)
            self.off = [off0[0] - (e.x - x0) / self.scale, off0[1] - (e.y - y0) / self.scale]
            self._clamp()
            self.redraw()

    def on_right_up(self, _e):
        moved = self._pan[3] if self._pan else False
        self._pan = None
        if not moved:
            self.undo()

    def undo(self):
        if self.pts:
            self.pts.pop()
            self.redraw()
            self.app.update_hint()


class App:
    def __init__(self, root):
        self.root = root
        root.title("Facecreator - Football Life 27 (eget bruk)")
        self.result: Image.Image | None = None
        self.photo_path = self.side_path = self.template_path = ""
        self.template_img = None
        self.photo_dense = None   # MediaPipe 478 punkter i fotoet forfra
        self.fit = None           # dense.Fit fra siste forhandsvisning

        top = ttk.Frame(root)
        top.pack(fill=tk.X, padx=6, pady=4)
        # Bare det som er testet i spillet og virker, vises (Christian 2026-11-29).
        for txt, cmd in [("1. Foto forfra", self.load_photo),
                         ("2. Foto fra siden (valgfritt)", self.load_side),
                         ("+ Flere bilder (valgfritt)...", self.load_extra),
                         ("3. Velg basis (beste velges ut fra bildet)...", self.pick_recommended_base)]:
            ttk.Button(top, text=txt, command=cmd).pack(side=tk.LEFT, padx=2)

        self.hint = tk.StringVar()
        ttk.Label(root, textvariable=self.hint, font=("Arial", 11, "bold")).pack(anchor="w", padx=8)

        mid = ttk.Frame(root)
        mid.pack()
        self.photo = Panel(self, mid, "Foto forfra", "#e33", fc.LANDMARKS, rotatable=True,
                           auto_cmd=self.auto_front)
        self.side = Panel(self, mid, "Foto fra siden (profil)", "#3c3", [n for n, _ in shape.PROFILE_LANDMARKS],
                          rotatable=True, auto_cmd=self.auto_side)
        self.tmpl = Panel(self, mid, "Template / resultat", "#3af", fc.LANDMARKS)

        # innstillinger - tekstur
        opts = ttk.LabelFrame(root, text="Tekstur")   # skjult: Eget hode styrer farge/tekstur selv
        self.vars = {}
        sliders = [("blend", "Blanding", 0, 1, 1.0), ("feather", "Myk kant", 0, 80, 35),
                   ("shrink", "Krymp maske", 0, 40, 6), ("color_amount", "Fargematch", 0, 1, 0.85),
                   ("brightness", "Lysstyrke", -0.3, 0.3, 0.0), ("contrast", "Kontrast", 0.5, 1.5, 1.0),
                   ("saturation", "Metning", 0, 2, 1.0), ("edge_fix", "Kant-utjevning", 0, 1, 0.8),
                   ("neutralize", "Noytraliser mal", 0, 1, 0.5), ("remove_beard", "Fjern skjegg fra mal", 0, 1, 1.0)]
        for i, (key, label, lo, hi, val) in enumerate(sliders):
            v = tk.DoubleVar(value=val)
            self.vars[key] = v
            ttk.Label(opts, text=label).grid(row=i // 4, column=(i % 4) * 2, sticky="e", padx=4)
            ttk.Scale(opts, from_=lo, to=hi, variable=v, length=150).grid(row=i // 4, column=(i % 4) * 2 + 1)
        self.color_mode = tk.StringVar(value="template_to_photo")
        cm = ttk.Frame(opts)
        cm.grid(row=3, column=0, columnspan=8, sticky="w")
        for txt, val in [("Template -> foto-hudtone (hals/orer folger med)", "template_to_photo"),
                         ("Foto -> template-hudtone", "photo_to_template"),
                         ("Ingen fargematch", "none")]:
            ttk.Radiobutton(cm, text=txt, value=val, variable=self.color_mode).pack(side=tk.LEFT, padx=4)

        # innstillinger - hodeform
        so = ttk.LabelFrame(root, text="Hodeform")    # skjult: gammel metode, erstattet av Eget hode
        d = shape.ShapeSettings()
        self.shape_strength = tk.DoubleVar(value=d.strength)
        self.shape_radius = tk.DoubleVar(value=d.radius)
        self.shape_smoothing = tk.DoubleVar(value=d.smoothing)
        self.shape_max = tk.DoubleVar(value=d.max_move_mm)
        self.make_shape = tk.BooleanVar(value=True)
        self.affect_hair = tk.BooleanVar(value=True)
        self.symmetric = tk.BooleanVar(value=d.symmetric)
        ttk.Checkbutton(so, text="Endre hodeform", variable=self.make_shape).pack(side=tk.LEFT, padx=4)
        self.precise = tk.BooleanVar(value=True)
        ttk.Checkbutton(so, text="Presis modus (478 punkter)", variable=self.precise).pack(side=tk.LEFT, padx=4)
        for label, var, lo, hi in (("Styrke", self.shape_strength, 0, 1.5), ("Mykhet", self.shape_radius, 0.02, 0.06),
                                   ("Glatting", self.shape_smoothing, 0, 1), ("Maks mm", self.shape_max, 3, 20)):
            ttk.Label(so, text=label).pack(side=tk.LEFT)
            ttk.Scale(so, from_=lo, to=hi, variable=var, length=110).pack(side=tk.LEFT, padx=4)
        ttk.Checkbutton(so, text="Symmetrisk", variable=self.symmetric).pack(side=tk.LEFT, padx=4)
        ttk.Checkbutton(so, text="Haret folger hodet", variable=self.affect_hair).pack(side=tk.LEFT, padx=4)
        ttk.Button(so, text="Sculpt...", command=self.open_sculpt).pack(side=tk.LEFT, padx=6)
        ttk.Button(so, text="Forhandsvis hodeform", command=self.preview_shape).pack(side=tk.LEFT, padx=6)
        self.sculpt_vars = {k: tk.DoubleVar(value=0.0) for k in shape.SCULPT}

        # NY: eget hode fra bildene (malen gir bare nettet)
        oh = ttk.LabelFrame(root, text="Hode")
        oh.pack(fill=tk.X, padx=6, pady=2)
        od = ownhead.OwnHeadSettings()
        self.own_head = tk.BooleanVar(value=True)
        self.own_depth = tk.DoubleVar(value=od.depth_scale)
        self.own_detail = tk.DoubleVar(value=od.detail)
        self.own_side_tex = tk.BooleanVar(value=od.side_texture)
        self.own_form = tk.DoubleVar(value=0.4)
        ttk.Label(oh, text="Form fra bildene").pack(side=tk.LEFT, padx=4)
        ttk.Scale(oh, from_=0.0, to=0.6, variable=self.own_form, length=160).pack(side=tk.LEFT, padx=4)
        ttk.Label(oh, text="(0 = basisens hode, 0,4 = anbefalt; hoyere kan gi feil munn i spillet)").pack(side=tk.LEFT)
        ttk.Button(oh, text="Vis 3D (forfra/skratt/side)", command=self.show_own_head).pack(side=tk.LEFT, padx=6)
        self.hair_donor = ""
        oh2 = ttk.Frame(root)
        oh2.pack(fill=tk.X, padx=12, pady=0)
        self.own_width = tk.DoubleVar(value=1.0)
        self.own_length = tk.DoubleVar(value=1.0)
        ttk.Label(oh2, text="Bredere/tykkere ansikt").pack(side=tk.LEFT, padx=4)
        ttk.Scale(oh2, from_=0.9, to=1.15, variable=self.own_width, length=130).pack(side=tk.LEFT, padx=4)
        ttk.Label(oh2, text="Lengde (venstre = kortere)").pack(side=tk.LEFT, padx=12)
        ttk.Scale(oh2, from_=0.88, to=1.1, variable=self.own_length, length=130).pack(side=tk.LEFT, padx=4)
        ttk.Button(oh2, text="Nullstill", command=lambda: (self.own_width.set(1.0), self.own_length.set(1.0))).pack(side=tk.LEFT, padx=6)
        ttk.Label(oh2, text="(oyne og munn star fast)").pack(side=tk.LEFT)
        self.own_enhance = tk.BooleanVar(value=True)
        ttk.Checkbutton(oh2, text="Sma bilder: skarpere med AI", variable=self.own_enhance).pack(side=tk.LEFT, padx=8)
        self.own_3d = tk.BooleanVar(value=True)
        ttk.Checkbutton(oh2, text="3D-modell for dybden (kinn, kjeve, nese)", variable=self.own_3d).pack(side=tk.LEFT, padx=12)

        # har
        hf = ttk.LabelFrame(root, text="Har")
        hf.pack(fill=tk.X, padx=6, pady=2)
        self.hair_on = tk.BooleanVar(value=False)
        self.hair_color = None
        ttk.Checkbutton(hf, text="Endre harfarge", variable=self.hair_on).pack(side=tk.LEFT, padx=4)
        ttk.Button(hf, text="Hent fra fotoet", command=self.hair_from_photo).pack(side=tk.LEFT, padx=4)
        ttk.Button(hf, text="Velg farge...", command=self.pick_hair).pack(side=tk.LEFT, padx=4)
        self.hair_swatch = tk.Label(hf, text="      ", bg="#808080", relief="sunken")
        self.hair_swatch.pack(side=tk.LEFT, padx=4)
        ttk.Button(hf, text="Frisyre...", command=self.pick_library_hair).pack(side=tk.LEFT, padx=8)
        self.hair_donor_lbl = tk.StringVar(value="Frisyre: fra basis")
        ttk.Label(hf, textvariable=self.hair_donor_lbl).pack(side=tk.LEFT)

        bottom = ttk.Frame(root)
        bottom.pack(fill=tk.X, padx=6, pady=6)
        ttk.Label(bottom, text="Spiller-ID:").pack(side=tk.LEFT)
        self.pid = tk.StringVar(value="000000")
        ttk.Entry(bottom, textvariable=self.pid, width=10).pack(side=tk.LEFT, padx=4)
        ttk.Button(bottom, text="4. Forhandsvis tekstur", command=self.preview).pack(side=tk.LEFT, padx=4)
        ttk.Button(bottom, text="Nullstill punkter", command=self.reset_pts).pack(side=tk.LEFT, padx=4)
        ttk.Button(bottom, text="5. Eksporter spillermappe", command=self.export).pack(side=tk.LEFT, padx=4)
        self.update_hint()

    # ---------------- hjelpere ----------------
    def update_hint(self):
        # vis pa templaten hvor neste punkt i forfra-bildet hører hjemme
        hl = len(self.photo.pts) if (self.photo.img is not None and not self.photo.done) else None
        if self.tmpl.highlight != hl:
            self.tmpl.highlight = hl
            self.tmpl.redraw()
        for name, panel in (("FOTO FORFRA", self.photo), ("PROFILFOTO", self.side), ("TEMPLATE", self.tmpl)):
            n = len(panel.pts)
            if panel.img is not None and not panel.done:
                extra = "  (se gul ring i templaten)" if panel is self.photo else ""
                self.hint.set(f"Klikk i {name}: punkt {n + 1}/{len(panel.names)} - {panel.names[n]}{extra}"
                              "   | hjul = zoom, hoyre knapp+dra = flytt bilde, hoyreklikk = angre")
                return
        if self.photo.img is None or self.template_img is None:
            self.hint.set("Last inn foto forfra (og gjerne fra siden) og en template for a starte.")
        else:
            self.hint.set("Alle punkter satt. Forhandsvis teksturen, og eksporter.")

    def settings(self) -> fc.Settings:
        v = {k: x.get() for k, x in self.vars.items()}
        return fc.Settings(blend=v["blend"], feather=int(v["feather"]), shrink=int(v["shrink"]),
                           color_mode=self.color_mode.get(), color_amount=v["color_amount"],
                           brightness=v["brightness"], contrast=v["contrast"], saturation=v["saturation"],
                           edge_fix=v["edge_fix"], neutralize=v["neutralize"],
                           remove_beard=v["remove_beard"])

    def shape_settings(self) -> shape.ShapeSettings:
        return shape.ShapeSettings(strength=self.shape_strength.get(), radius=self.shape_radius.get(),
                                   use_side=self.side.done, affect_hair=self.affect_hair.get(),
                                   symmetric=self.symmetric.get(), smoothing=self.shape_smoothing.get(),
                                   max_move_mm=self.shape_max.get(),
                                   sculpt={k: round(v.get(), 1) for k, v in self.sculpt_vars.items() if abs(v.get()) >= 0.1})

    # ---------------- handlinger ----------------
    def load_photo(self, path=None):
        path = path or filedialog.askopenfilename(filetypes=[("Bilder", "*.jpg *.jpeg *.png *.bmp *.webp")])
        if path:
            self.photo_path = path
            self.photo_dense = None
            self.photo.pts, self.photo.rotation = [], 0
            img = open_photo(path)
            if self.own_enhance.get():
                import upscale
                self.root.config(cursor="watch"); self.root.update()
                try:
                    img = upscale.auto_enhance(img, log=print)
                finally:
                    self.root.config(cursor="")
            self.photo.set_image(img)
            self.update_hint()

    def load_extra(self, paths=None):
        """Flere bilder av samme person fra litt forskjellige vinkler (3D-formen blir sikrere)."""
        paths = paths or filedialog.askopenfilenames(
            title="Velg 1-5 ekstra bilder av samme person (gjerne litt fra siden)",
            filetypes=[("Bilder", "*.jpg *.jpeg *.png *.bmp *.webp")])
        if paths:
            self.extra_paths = list(paths)[:5]
            self.extra_imgs = [open_photo(p) for p in self.extra_paths]
            self.fit = None
            messagebox.showinfo("Flere bilder", f"{len(self.extra_imgs)} ekstra bilder lagt til. "
                                "De brukes til 3D-formen ved neste forhandsvisning.")

    def load_side(self, path=None):
        path = path or filedialog.askopenfilename(filetypes=[("Bilder", "*.jpg *.jpeg *.png *.bmp *.webp")])
        if path:
            self.side_path = path
            self.side.pts, self.side.rotation = [], 0
            self.side.set_image(open_photo(path))
            self.update_hint()

    def load_template(self, path=None):
        path = path or filedialog.askopenfilename(filetypes=[("Tekstur", "*.ftex *.dds *.png *.tga *.bmp")])
        if path:
            self.template_path = path
            self.template_img = fc.load_rgba(path)
            default = Path(__file__).with_name("default_template_points_pes21.json")
            w, h = self.template_img.size
            if default.exists() and (not self.tmpl.pts or getattr(self, "_tmpl_size", None) not in (None, (w, h))):
                # standardpunktene er for 1024x1024 - skaleres til malens storrelse (f.eks. 2048)
                self.tmpl.pts = [[x * w / 1024.0, y * h / 1024.0]
                                 for x, y in fc.load_template_points(default)]
            self._tmpl_size = (w, h)
            self.tmpl.set_image(self.template_img)
            self.check_template_eyes(path)
            if fc.template_player_dir(path) is None:
                messagebox.showwarning("Merk", "Templaten ligger ikke i en vanlig face-mappe "
                                       "(<ID>\\sourceimages\\#windx11\\). Da kan bare teksturen eksporteres, "
                                       "ikke hodeform.")
            self.update_hint()

    def check_template_eyes(self, path):
        pdir = fc.template_player_dir(path)
        if pdir is None or not (pdir / "#Win" / "face.fpk").exists():
            return
        try:
            import fmdl
            fm = fmdl.Fmdl(fmdl.fpk_read(pdir / "#Win" / "face.fpk", "face_high.fmdl"))
            pts = self.tpts1024() if len(self.tmpl.pts) >= 18 else shape.load_template_pts()
            eb = shape.eye_balance(fm, pts)
        except Exception:  # noqa: BLE001
            return
        if pdir.name in ownhead.RECOMMENDED_BASES:
            return  # testet i spillet - oyeeplene fylles av spillet
        if eb > templates.EYE_LIMIT:
            messagebox.showwarning("Ujevne oyne i malen",
                                   "3D-modellen i denne malen har ulikt oye pa hver side (ett oye er malt pa "
                                   "huden, det andre er et hull). Da blir ett oye skjevt i spillet.\n\n"
                                   "Velg gjerne en annen mal (Finn beste mal... markerer slike).")

    def show_template(self):
        if self.template_img is not None:
            self.tmpl.show_pts = True
            self.tmpl.set_image(self.template_img)

    def reset_pts(self):
        self.photo.pts, self.side.pts = [], []
        for p in (self.photo, self.side, self.tmpl):
            p.redraw()
        self.update_hint()

    def save_tpts(self):
        p = filedialog.asksaveasfilename(defaultextension=".json", filetypes=[("JSON", "*.json")])
        if p:
            fc.save_template_points(p, self.tmpl.pts)

    def load_tpts(self):
        p = filedialog.askopenfilename(filetypes=[("JSON", "*.json")])
        if p:
            self.tmpl.pts = fc.pad_template_points(fc.load_template_points(p))
            self.tmpl.redraw(); self.update_hint()

    def save_project(self):
        p = filedialog.asksaveasfilename(defaultextension=".json", filetypes=[("Prosjekt", "*.json")])
        if p:
            fc.Project(self.photo_path, self.template_path, self.photo.pts, self.tmpl.pts,
                       self.pid.get(), self.settings(), self.side_path, self.side.pts,
                       asdict(self.shape_settings()), self.photo.rotation, self.side.rotation,
                       list(self.hair_color) if (self.hair_color and self.hair_on.get()) else None).save(p)

    def open_project(self):
        p = filedialog.askopenfilename(filetypes=[("Prosjekt", "*.json")])
        if not p:
            return
        pr = fc.Project.load(p)
        proj_dir = Path(p).parent

        def find(path, what, types):
            """Finn fila: lagret sti, samme mappe som prosjektet, ellers spor brukeren."""
            if not path:
                return None
            for cand in (Path(path), proj_dir / Path(path).name):
                if cand.exists():
                    return str(cand)
            messagebox.showinfo("Finn fil", f"Finner ikke {what} ({Path(path).name}). Velg fila.")
            return filedialog.askopenfilename(title=f"Finn {what}", filetypes=types) or None

        imgs = [("Bilder", "*.jpg *.jpeg *.png *.bmp *.webp")]
        path = find(pr.photo_path, "bildet forfra", imgs)
        if path:
            self.load_photo(path)
        path = find(pr.side_path, "profilbildet", imgs)
        if path:
            self.load_side(path)
        path = find(pr.template_path, "template (face_bsm_alp)", [("Tekstur", "*.ftex *.dds *.png")])
        if path:
            self.load_template(path)
        for panel, rot in ((self.photo, pr.photo_rotation), (self.side, pr.side_rotation)):
            if panel.img is not None and rot:
                panel.rotate(rot)
        self.photo.pts, self.tmpl.pts, self.side.pts = pr.photo_pts, fc.pad_template_points(pr.template_pts), pr.side_pts
        self.pid.set(pr.player_id)
        for k in self.vars:
            self.vars[k].set(getattr(pr.settings, k, self.vars[k].get()))
        self.color_mode.set(pr.settings.color_mode)
        if pr.shape:
            d = shape.ShapeSettings()
            self.shape_strength.set(pr.shape.get("strength", d.strength))
            self.shape_radius.set(pr.shape.get("radius", d.radius))
            self.shape_smoothing.set(pr.shape.get("smoothing", d.smoothing))
            self.shape_max.set(pr.shape.get("max_move_mm", d.max_move_mm))
            self.symmetric.set(pr.shape.get("symmetric", d.symmetric))
            self.affect_hair.set(pr.shape.get("affect_hair", True))
            for k, v in (pr.shape.get("sculpt") or {}).items():
                if k in self.sculpt_vars:
                    self.sculpt_vars[k].set(v)
        if pr.hair_color:
            self.set_hair_color(tuple(pr.hair_color))
        for x in (self.photo, self.side, self.tmpl):
            x.redraw()
        self.update_hint()

    # ---------------- automatikk ----------------
    def auto_front(self):
        if self.photo.img is None:
            messagebox.showerror("Mangler", "Last inn bildet forfra forst.")
            return
        if not autopoints.mediapipe_available():
            messagebox.showerror("MediaPipe mangler",
                                 "Automatiske punkter forfra trenger MediaPipe (gratis).\n"
                                 "Kjor start.bat pa nytt, eller: python -m pip install mediapipe")
            return
        self.root.config(cursor="watch"); self.root.update()
        try:
            pts, self.photo_dense = autopoints.detect_front_full(self.photo.img)
        except Exception as e:  # noqa: BLE001
            messagebox.showerror("Feil", f"Automatiske punkter feilet:\n{e}")
            return
        finally:
            self.root.config(cursor="")
        if not pts:
            messagebox.showwarning("Fant ikke ansikt", "Fant ikke noe ansikt. Prov et skarpere bilde rett forfra.")
            return
        self.photo.pts = pts
        self.photo.redraw()
        self.update_hint()
        self.report_checks("Punktene forfra er satt automatisk.")

    def auto_side(self):
        if self.side.img is None:
            messagebox.showerror("Mangler", "Last inn profilbildet forst.")
            return
        self.root.config(cursor="watch"); self.root.update()
        try:
            pts = autopoints.detect_profile(self.side.img)
        finally:
            self.root.config(cursor="")
        if not pts:
            messagebox.showwarning("Fant ikke profilen",
                                   "Fant ikke ansiktsprofilen. Det fungerer best med ensfarget, lys vegg bak.")
            return
        self.side.pts = pts
        self.side.redraw()
        self.update_hint()
        self.report_checks("Profilpunktene er satt automatisk. Ytre oyekrok (7) er anslatt - sjekk den.")

    def report_checks(self, ok_text):
        warn = self.point_warnings()
        if warn:
            messagebox.showwarning("Sjekk punktene", ok_text + "\n\nMen dette ser rart ut:\n" + "\n".join(warn))
        else:
            self.hint.set(ok_text + " Sjekk gjerne med zoom og dra punkter som bommer.")

    # ---------------- har ----------------
    def set_hair_color(self, rgb):
        self.hair_color = tuple(int(c) for c in rgb)
        self.hair_swatch.config(bg="#%02x%02x%02x" % self.hair_color)
        self.hair_on.set(True)

    def hair_from_photo(self):
        if self.photo.img is None or len(self.photo.pts) < 7:
            messagebox.showerror("Mangler", "Sett punktene forfra forst (f.eks. med Auto-punkter).")
            return
        c = (fc.sample_hair_color_own(self.photo.img, self.photo.pts) if self.own_head.get()
             else fc.sample_hair_color(self.photo.img, self.photo.pts, self.template_img, self.tmpl.pts))
        if c:
            self.set_hair_color(c)

    def pick_hair(self):
        start = "#%02x%02x%02x" % self.hair_color if self.hair_color else "#806040"
        res = colorchooser.askcolor(color=start, title="Velg harfarge")
        if res and res[0]:
            self.set_hair_color(res[0])

    # ---------------- sculpt ----------------
    def open_sculpt(self):
        if getattr(self, "_sculpt_win", None) is not None and self._sculpt_win.winfo_exists():
            self._sculpt_win.lift()
            return
        w = tk.Toplevel(self.root)
        w.title("Sculpt (mm)")
        self._sculpt_win = w
        ttk.Label(w, text="Juster hodeformen for hand (millimeter). Slipp knappen for a se resultatet.").grid(
            row=0, column=0, columnspan=3, padx=6, pady=4)
        for i, (key, (label, _)) in enumerate(shape.SCULPT.items(), start=1):
            ttk.Label(w, text=label).grid(row=i, column=0, sticky="e", padx=4)
            sc = ttk.Scale(w, from_=-10, to=10, variable=self.sculpt_vars[key], length=260)
            sc.grid(row=i, column=1)
            sc.bind("<ButtonRelease-1>", lambda e: self.preview_shape(quiet=True))
            val = ttk.Label(w, width=6)
            val.grid(row=i, column=2)
            self.sculpt_vars[key].trace_add("write", lambda *_a, v=self.sculpt_vars[key], lab=val:
                                            lab.config(text=f"{v.get():+.1f}"))
            val.config(text="+0.0")

        def reset():
            for v in self.sculpt_vars.values():
                v.set(0.0)
            self.preview_shape(quiet=True)
        ttk.Button(w, text="Nullstill", command=reset).grid(row=len(shape.SCULPT) + 1, column=1, pady=6)

    def preview(self):
        if self.photo.img is None or self.template_img is None:
            messagebox.showerror("Mangler", "Last inn foto forfra og template forst.")
            return False
        try:
            projected = None
            try:
                self.fit = self.make_fit()
                if self.fit is not None:
                    hair = self.photo.pts[0] if self.photo.pts else None
                    projected = self.fit.project_texture(self.photo.img, self.template_img.size, hairline_px=hair)
            except Exception as e:  # noqa: BLE001
                import traceback
                traceback.print_exc()
                tb = traceback.extract_tb(e.__traceback__)[-1]
                e = f"{e}  ({Path(tb.filename).name}:{tb.lineno})"
                self.fit, projected = None, None
                messagebox.showwarning("Eget hode / presis modus feilet",
                                       f"Eget hode / presis modus virket ikke med denne malen:\n{e}\n\n"
                                       "Bruker vanlig metode i stedet.")
            if isinstance(self.fit, ownhead.OwnFit) and projected is not None:
                # Eget hode: 2048-tekstur + automatisk kontroll mot 3D-hodet
                import eget_hode
                tmpl = eget_hode.upscale_template(self.template_img)
                f = tmpl.width / self.template_img.width
                tpts = [[x * f, y * f] for x, y in self.tmpl.pts]
                st = self.settings()
                # Eget hode: hele hodet (orer, hals, panne) skal ha samme hudfarge som fotoet
                st.color_mode, st.color_amount = "template_to_photo", max(st.color_amount, 1.0)
                self.root.config(cursor="watch"); self.root.update()
                try:
                    _face, projected, rep = ownhead.auto_correct(
                        self.fit, self.photo.img, tmpl.size,
                        lambda pr: fc.build_face(self.photo.img, tmpl, self.photo.pts, tpts, st, projected=pr)[0],
                        hairline_px=self.photo.pts[0] if self.photo.pts else None, log=print)
                finally:
                    self.root.config(cursor="")
                self.check_report = ownhead.report_text(rep) + "\n" + ownhead.shape_report(self.fit)
                pq = ownhead.profile_quality(self.fit)
                if pq:
                    self.check_report += "\nADVARSEL: " + pq
                for w in ownhead.photo_quality(self.fit, self.photo.img):
                    self.check_report += "\nOm bildet: " + w
                self.hint.set(self.check_report.replace("\n", "   "))
                self.result, self.result_mask = fc.build_face(self.photo.img, tmpl, self.photo.pts, tpts, st,
                                                              projected=projected)
                self._result_tpts = tpts
            else:
                self._result_tpts = None
                self.result, self.result_mask = fc.build_face(self.photo.img, self.template_img,
                                               self.photo.pts, self.tmpl.pts, self.settings(), projected=projected)
        except Exception as e:  # noqa: BLE001
            messagebox.showerror("Feil", str(e))
            return False
        self.tmpl.show_pts = not getattr(self, "_result_tpts", None)   # 2048-resultat: malpunktene passer ikke
        self.tmpl.set_image(self.result)
        return True

    def tpts1024(self):
        """Malpunktene i 1024-skala (3D-oppslaget bruker UV-er, uavhengig av teksturstorrelse)."""
        if self.template_img is None:
            return self.tmpl.pts
        w, h = self.template_img.size
        return [[x * 1024.0 / w, y * 1024.0 / h] for x, y in self.tmpl.pts]

    def own_settings(self) -> ownhead.OwnHeadSettings:
        return ownhead.OwnHeadSettings(symmetric=self.symmetric.get(), depth_scale=self.own_depth.get(),
                                       detail=self.own_detail.get(), side_texture=self.own_side_tex.get(),
                                       shape_amount=self.own_form.get(),
                                       width_scale=self.own_width.get(), length_scale=self.own_length.get(),
                                       depth_3d=1.0 if self.own_3d.get() else 0.0)

    def make_fit(self):
        """Eget hode / presis modus: 478 punkter i fotoet og pa modellen. None = bruk vanlig metode."""
        own = self.own_head.get() and self.make_shape.get()
        if not own and not (self.precise.get() and self.make_shape.get()):
            return None
        if self.photo_dense is None and autopoints.mediapipe_available():
            self.root.config(cursor="watch"); self.root.update()
            try:
                self.photo_dense = autopoints.dense_front(self.photo.img)
            except Exception:  # noqa: BLE001
                self.photo_dense = None
            finally:
                self.root.config(cursor="")
        if self.photo_dense is None:
            return None
        self.root.config(cursor="watch"); self.root.update()
        try:
            if own:
                side_ok = self.side.img is not None and self.side.done
                return ownhead.prepare(self.template_path, self.template_img, self.photo_dense, self.own_settings(),
                                       self.side.img if side_ok else None, self.side.pts if side_ok else None,
                                       front_img=self.photo.img, extra_imgs=getattr(self, "extra_imgs", None))
            return dense.prepare(self.template_path, self.template_img, self.photo_dense, self.shape_settings(),
                                 self.tpts1024(), self.side.pts if self.side.done else None)
        finally:
            self.root.config(cursor="")

    def pick_recommended_base(self):
        """Finner de anbefalte basismalene (108402, 170416, 107985, 170374) i livecpk/templates."""
        # app\templates forst: der ligger de urorte basisene (en 58764 i livecpk kan
        # vaere et ansikt vi selv har laget, og skal ikke brukes som basis)
        roots = [str(templates.OWN_TEMPLATES)] + (self._config().get("template_roots") or list(self.DEFAULT_ROOTS))
        self.root.config(cursor="watch"); self.root.update()
        try:
            found = ownhead.find_recommended_bases(roots)
        finally:
            self.root.config(cursor="")
        if not found:
            messagebox.showinfo("Fant ingen anbefalt basis",
                                "Fant ingen av " + ", ".join(ownhead.RECOMMENDED_BASES) + ".\n\n"
                                "Legg mappene (f.eks. fra basismaler.zip) i app\\templates, "
                                "eller velg en mappe under 'Finn beste mal...'.")
            return
        order = [p for p in ownhead.RECOMMENDED_BASES if p in found]
        best = None
        if self.photo.img is not None:
            try:
                if self.photo_dense is None:
                    import autopoints
                    self.photo_dense = autopoints.dense_front(self.photo.img)
                ranked = ownhead.rank_bases(self.photo_dense, set(found), has_profile=self.side.img is not None)
                order = [p for p, _ in ranked] + [p for p in order if p not in dict(ranked)]
                best = order[0] if order else None
            except Exception:  # noqa: BLE001
                pass
        win = tk.Toplevel(self.root)
        win.title("Velg basis (den som passer best ut fra bildet forfra star forst)")
        for pid in order:
            if pid in found:
                def choose(p=found[pid]):
                    tex = templates._tex_path(p)
                    win.destroy()
                    self.load_template(str(tex))
                name = ownhead.BASE_NAMES.get(pid, "")
                star = "  <- passer best til bildet" if pid == best else ""
                ttk.Button(win, text=f"{pid}  {name}{star}", command=choose).pack(fill=tk.X, padx=8, pady=3)

    def pick_library_hair(self):
        """Velg en av de testede basisfrisyrene (tilpasses hodeformen automatisk)."""
        roots = [str(templates.OWN_TEMPLATES)] + (self._config().get("template_roots") or list(self.DEFAULT_ROOTS))
        self.root.config(cursor="watch"); self.root.update()
        try:
            found = ownhead.find_hair_library(roots)
        finally:
            self.root.config(cursor="")
        win = tk.Toplevel(self.root)
        win.title("Velg frisyre (farge velges med harfarge-knappen)")
        ttk.Button(win, text="Basisens egen frisyre",
                   command=lambda: (win.destroy(), self.set_hair_donor(""), self._refresh_own())).pack(fill=tk.X, padx=8, pady=3)
        ttk.Button(win, text="Skallet / helt snauklipt (nesten ikke har)",
                   command=lambda: (win.destroy(), self.set_hair_donor(BALD), self._refresh_own())).pack(fill=tk.X, padx=8, pady=3)

        def choose_path(p):
            win.destroy()
            self.set_hair_donor(str(p))
            self._refresh_own()
        # forslag fra frisyrekatalogen (alle face-mappene dine), sortert etter likhet med fotoet
        cat = hairlib.load_catalog()
        if cat and isinstance(self.fit, ownhead.OwnFit) and self.photo.img is not None:
            ttk.Label(win, text="Ligner mest pa fotoet (fra katalogen din):", font=("Arial", 10, "bold")).pack(anchor="w", padx=8, pady=(8, 2))
            self.root.config(cursor="watch"); self.root.update()
            try:
                best = hairlib.best_hair(self.fit, self.photo.img, cat, top=8)
            except Exception as e:  # noqa: BLE001
                best = []
                print("Frisyreforslag feilet:", e)
            finally:
                self.root.config(cursor="")
            if best and best[0][0] < hairlib.MIN_SCORE:
                ttk.Label(win, text="Ingen frisyre i katalogen ligner godt nok. Velg selv, eller bruk basisens/skallet.",
                          foreground="#a05000").pack(anchor="w", padx=8)
            for k, (sc, name, path) in enumerate(best):
                good = k == 0 and sc >= hairlib.MIN_SCORE
                label = f"{'Anbefalt: ' if good else ''}{name}   ({sc * 100:.0f} % lik)"
                ttk.Button(win, text=label, command=lambda p=path: choose_path(p)).pack(fill=tk.X, padx=8, pady=2)
        ttk.Label(win, text="Testede basisfrisyrer:", font=("Arial", 10, "bold")).pack(anchor="w", padx=8, pady=(8, 2))
        for pid, name in ownhead.HAIR_LIBRARY.items():
            if pid in found:
                ttk.Button(win, text=f"{name}   ({pid})", command=lambda p=found[pid]: choose_path(p)).pack(fill=tk.X, padx=8, pady=3)
        if not found:
            ttk.Label(win, text="Flere frisyrer: pakk ut frisyrer.zip i app\\templates.").pack(padx=8, pady=4)
        ttk.Button(win, text="Bygg / oppdater frisyrekatalog fra face-mappene dine...",
                   command=lambda: (win.destroy(), self.build_hair_catalog())).pack(fill=tk.X, padx=8, pady=(10, 6))

    def build_hair_catalog(self):
        roots = [str(templates.OWN_TEMPLATES)] + (self._config().get("template_roots") or list(self.DEFAULT_ROOTS))
        if not messagebox.askyesno("Frisyrekatalog", "Programmet leser frisyrene i alle face-mappene under:\n\n"
                                   + "\n".join(roots) + "\n\nDet kan ta noen minutter forste gang. Fortsette?"):
            return
        self.root.config(cursor="watch"); self.root.update()
        try:
            cat = hairlib.build_catalog(roots, log=print)
        finally:
            self.root.config(cursor="")
        messagebox.showinfo("Frisyrekatalog", f"Fant {len(cat['names'])} frisyrer. Trykk «Frisyre...» igjen for forslag.")

    def _refresh_own(self):
        if self.fit is not None and isinstance(self.fit, ownhead.OwnFit) and self.result is not None:
            self.show_own_head()

    def set_hair_donor(self, path):
        self.hair_donor = path or ""
        name = Path(path).name if path else ""
        name = ownhead.HAIR_LIBRARY.get(name, name)
        if path == BALD:
            name = "skallet / snauklipt"
        self.hair_donor_lbl.set("Frisyre: " + (name if path else "fra basis"))

    def pick_hair_donor(self):
        """Velg en face-mappe (spiller-ID-mappa med #Win\\face.fpk) som frisyren hentes fra."""
        d = filedialog.askdirectory(title="Velg face-mappa til spilleren med frisyren (mappa med #Win og sourceimages)")
        if not d:
            return
        p = Path(d)
        if not (p / "#Win" / "face.fpk").exists():
            # brukeren valgte kanskje #Win eller sourceimages
            for cand in (p.parent, p.parent.parent):
                if (cand / "#Win" / "face.fpk").exists():
                    p = cand
                    break
        if not (p / "#Win" / "face.fpk").exists():
            messagebox.showerror("Fant ikke frisyre", "Fant ikke #Win\\face.fpk i den mappa.")
            return
        self.set_hair_donor(str(p))
        if self.fit is not None and isinstance(self.fit, ownhead.OwnFit) and self.result is not None:
            self.show_own_head()

    def show_own_head(self):
        """Lager tekstur + eget hode og viser det i et eget vindu."""
        if self.photo.img is None or self.template_img is None:
            messagebox.showerror("Mangler", "Last inn foto forfra, profilfoto og en basis (face_bsm_alp) forst.")
            return
        if not self.own_head.get():
            self.own_head.set(True)
        if not self.preview() or self.fit is None:
            return
        if isinstance(self.fit, ownhead.OwnFit):
            hair = None
            try:
                src = fc.template_player_dir(self.template_path)
                if self.hair_donor != BALD:
                    hair = ownhead.hair_for_preview(self.fit, src / "#Win" / "face.fpk", self.hair_donor or None)
            except Exception as e:  # noqa: BLE001
                print("Har i forhandsvisning feilet:", e)
            tex = ownhead.bald_texture(self.result) if self.hair_donor == BALD else self.result
            img = ownhead.preview_render(self.fit, tex, 520, hair=hair,
                                         hair_rgb=self.hair_color if self.hair_on.get() else None)
        else:
            img = dense.preview_render(self.fit, self.result, 520)
        win = tk.Toplevel(self.root)
        win.title("Eget hode - 3D-forhandsvisning")
        photo = ImageTk.PhotoImage(img)
        lbl = tk.Label(win, image=photo)
        lbl.image = photo
        lbl.pack()
        txt = "Formen kommer fra bildene dine. Basismalen gir bare nettet (skjelett, UV, oyne/munn)."
        if isinstance(self.fit, ownhead.OwnFit) and self.fit.profile is None:
            txt += "\nProfilbildet ble ikke brukt (mangler eller profilpunkter ikke satt) - dybden er bare fra fotoet forfra."
        ttk.Label(win, text=txt).pack(pady=4)
        if getattr(self, "check_report", None):
            ttk.Label(win, text=self.check_report, justify="left").pack(pady=4)

    def point_warnings(self) -> list[str]:
        w = []
        if self.photo.done:
            w += shape.check_front_points(self.photo.pts)
        if self.side.done:
            w += shape.check_side_points(self.side.pts)
        return w

    def preview_shape(self, quiet=False):
        if not self.photo.done or self.template_img is None:
            messagebox.showerror("Mangler", "Sett alle 18 punkter forfra og last template forst.")
            return
        src = fc.template_player_dir(self.template_path)
        fpk = src / "#Win" / "face.fpk" if src else None
        if fpk is None or not fpk.exists():
            messagebox.showerror("Mangler", "Fant ikke #Win\\face.fpk ved templaten.")
            return
        if self.own_head.get():
            self.show_own_head()
            return
        if self.precise.get():
            if not self.preview():
                return
            if self.fit is not None:
                self.tmpl.highlight = None
                self.tmpl.show_pts = False
                self.tmpl.set_image(dense.preview_render(self.fit, self.result, VIEW))
                return
        import fmdl
        try:
            fm = fmdl.Fmdl(fmdl.fpk_read(fpk, "face_high.fmdl"))
            field, _, _ = shape.build_field(fm, self.tpts1024(), self.photo.pts,
                                            self.side.pts if self.side.done else None, self.shape_settings())
            img = shape.preview_image(fm, field, VIEW)
        except Exception as e:  # noqa: BLE001
            messagebox.showerror("Feil", str(e))
            return
        self.tmpl.highlight = None
        self.tmpl.show_pts = False
        self.tmpl.set_image(img)
        warn = self.point_warnings()
        if warn and not quiet:
            messagebox.showwarning("Sjekk punktene", "\n".join(warn))

    def export(self):
        warn = self.point_warnings()
        if warn and not messagebox.askyesno(
                "Sjekk punktene", "Noen punkter ser feil ut:\n\n" + "\n".join(warn) + "\n\nEksportere likevel?"):
            return
        if not self.preview():
            return
        out = filedialog.askdirectory(title="Velg mappe for eksport (f.eks. et tomt arbeidsmappe)")
        if not out:
            return
        try:
            files = self._export_to(out)
        except Exception as e:  # noqa: BLE001
            messagebox.showerror("Feil ved eksport", str(e))
            return
        msg = "Lagret:\n" + "\n".join(f"{k}: {v}" for k, v in files.items())
        msg += "\n\nKopier mappen " + self.pid.get() + " til livecpk\\...\\face\\real\\ (ta backup forst)."
        if "obj" in files:
            msg += "\n\nVil du se 3D-forhandsvisning (preview\\face.obj)?"
            if messagebox.askyesno("Ferdig", msg):
                try:
                    os.startfile(files["obj"])  # noqa: S606 - apner i Windows 3D Viewer
                except Exception:  # noqa: BLE001
                    pass
        else:
            messagebox.showinfo("Ferdig", msg)

    def _export_to(self, out, player_id=None):
        files = self._export_base(out, player_id)
        if isinstance(self.fit, ownhead.OwnFit) and getattr(self, "result_mask", None) is not None:
            try:
                nrm = ownhead.write_detail_normal(Path(out) / (player_id or self.pid.get()),
                                                  Path(self.template_path).parent, self.result, self.result_mask)
                if nrm:
                    files["normalkart"] = nrm
            except Exception as e:  # noqa: BLE001
                print("Normalkart feilet:", e)
        if getattr(self, "hair_donor", "") == BALD and isinstance(self.fit, ownhead.OwnFit):
            pid = player_id or self.pid.get()
            files.update(ownhead.make_bald(Path(out) / pid, pid))
        elif getattr(self, "hair_donor", "") and isinstance(self.fit, ownhead.OwnFit):
            pid = player_id or self.pid.get()
            files.update(ownhead.swap_hair(Path(out) / pid, self.hair_donor, pid,
                                           hair_color=self.hair_color if self.hair_on.get() else None,
                                           hide_beard=self.vars["remove_beard"].get() >= 0.5))
        return files

    def _export_base(self, out, player_id=None):
        return fc.export_player(
                self.result, self.template_path, out, player_id or self.pid.get(),
                front_pts=self.photo.pts if self.make_shape.get() else None,
                side_pts=self.side.pts if self.side.done else None,
                shape_settings=self.shape_settings(),
                template_pts=getattr(self, "_result_tpts", None) or self.tmpl.pts,
                hair_color=self.hair_color if self.hair_on.get() else None,
                recolor_face=not isinstance(self.fit, ownhead.OwnFit),
                photo_mask=(np.asarray(self.result_mask, dtype=np.float32) / 255.0)
                if getattr(self, "result_mask", None) is not None else None,
                field=self.fit.field if self.fit is not None else None,
                hide_beard=self.vars["remove_beard"].get() >= 0.5)

    # ---------------- malbibliotek ----------------
    CONFIG = Path(__file__).with_name("facecreator_config.json")
    DEFAULT_ROOTS = [r"D:\SP Football Life 2027\SiderAddons\livecpk", str(templates.OWN_TEMPLATES)]

    def _config(self) -> dict:
        try:
            return json.loads(self.CONFIG.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            return {}

    def _save_config(self, d):
        try:
            self.CONFIG.write_text(json.dumps(d, indent=2), encoding="utf-8")
        except Exception:  # noqa: BLE001
            pass

    def find_best_template(self):
        if self.photo.img is None or not self.photo.done:
            messagebox.showerror("Mangler", "Sett alle punktene i bildet forfra forst (Auto-punkter gar fint).")
            return
        cfg = self._config()
        roots = cfg.get("template_roots") or list(self.DEFAULT_ROOTS)
        w = tk.Toplevel(self.root)
        w.title("Finn beste mal")
        ttk.Label(w, text="Mapper som skannes etter face-mapper (Faces, Custom Faces, egne maler ...):").pack(
            anchor="w", padx=6, pady=(6, 0))
        lb = tk.Listbox(w, height=5, width=90)
        lb.pack(fill=tk.X, padx=6)
        for r in roots:
            lb.insert(tk.END, r)
        bar = ttk.Frame(w)
        bar.pack(fill=tk.X, padx=6, pady=4)

        def add():
            d = filedialog.askdirectory(parent=w, title="Velg mappe med face-mapper")
            if d:
                lb.insert(tk.END, d)

        def remove():
            for i in reversed(lb.curselection()):
                lb.delete(i)

        ttk.Button(bar, text="Legg til mappe...", command=add).pack(side=tk.LEFT, padx=2)
        ttk.Button(bar, text="Fjern valgt", command=remove).pack(side=tk.LEFT, padx=2)
        status = tk.StringVar(value="Forste skanning kan ta noen minutter. Etterpa gar det fort.")
        ttk.Label(w, textvariable=status).pack(anchor="w", padx=6)
        res = ttk.Frame(w)
        res.pack(padx=6, pady=6)
        w._thumbs = []

        front = [list(p) for p in self.photo.pts]
        side = [list(p) for p in self.side.pts] if self.side.done else None
        skin = templates.photo_skin_color(self.photo.img, front)
        tpts = self.tmpl.pts if len(self.tmpl.pts) >= 18 else None
        state = {}

        def worker(rs):
            try:
                cands = templates.scan(rs, tpts, progress=lambda i, n: state.update(p=(i, n)))
                state["result"] = templates.rank(cands, front, side, skin)
            except Exception as e:  # noqa: BLE001
                state["error"] = str(e)

        def poll():
            if not w.winfo_exists():
                return
            if "error" in state:
                status.set("Feil: " + state["error"])
            elif "result" in state:
                show(state["result"])
            else:
                if "p" in state:
                    status.set(f"Skanner ... {state['p'][0]}/{state['p'][1]} face-mapper")
                w.after(200, poll)

        def show(ranked):
            state["ranked"] = ranked
            for c in res.winfo_children():
                c.destroy()
            w._thumbs.clear()
            if not ranked:
                status.set("Fant ingen face-mapper (<ID>\\#Win\\face.fpk + sourceimages\\#windx11\\face_bsm_alp).")
                return
            q = id_var.get().strip()
            items = [(i, c) for i, c in enumerate(ranked) if q in Path(c.player_dir).name] if q else \
                list(enumerate(ranked))
            status.set(f"Fant {len(ranked)} maler" + (f", {len(items)} med '{q}'" if q else "")
                       + ". Beste treff forst (lavere tall = likere). Klikk for a bruke.")
            for k, (i, c) in enumerate(items[:12]):
                try:
                    im = ImageTk.PhotoImage(templates.thumbnail(c))
                except Exception:  # noqa: BLE001
                    continue
                w._thumbs.append(im)
                f = ttk.Frame(res)
                f.grid(row=k // 6, column=k % 6, padx=4, pady=4)
                b = tk.Button(f, image=im, command=lambda c=c: choose(c))
                b.pack()
                ttk.Label(f, text=f"{i + 1}. {Path(c.player_dir).name}").pack()
                ttk.Label(f, text=f"form {c.shape_err:.3f}  hud {c.skin_err:.2f}",
                          font=("Arial", 8)).pack()
                if c.eye_balance > templates.EYE_LIMIT:
                    ttk.Label(f, text="ujevne oyne - unnga", foreground="red", font=("Arial", 8)).pack()

        def choose(c):
            self.load_template(c.tex_path)
            status.set(f"Bruker {c.player_dir}. Trykk 4. Forhandsvis tekstur.")

        def start():
            rs = list(lb.get(0, tk.END))
            cfg["template_roots"] = rs
            self._save_config(cfg)
            state.clear()
            import threading
            threading.Thread(target=worker, args=(rs,), daemon=True).start()
            status.set("Skanner ...")
            poll()

        ttk.Button(bar, text="Sok", command=start).pack(side=tk.LEFT, padx=12)
        id_var = tk.StringVar()
        ttk.Label(bar, text="Finn ID:").pack(side=tk.LEFT)
        e = ttk.Entry(bar, textvariable=id_var, width=10)
        e.pack(side=tk.LEFT, padx=2)
        e.bind("<Return>", lambda _e: show(state["ranked"]) if "ranked" in state else None)
        ttk.Button(bar, text="Vis", command=lambda: show(state["ranked"]) if "ranked" in state else None).pack(
            side=tk.LEFT)

    def save_own_template(self):
        if fc.template_player_dir(self.template_path) is None:
            messagebox.showerror("Mangler", "Velg en template fra en face-mappe forst.")
            return
        if not self.preview():
            return
        from tkinter import simpledialog
        name = simpledialog.askstring("Lagre som egen mal", "Navn pa malen (f.eks. smalt_ansikt):", parent=self.root)
        if not name:
            return
        name = "".join(ch for ch in name if ch.isalnum() or ch in "-_ ").strip() or "mal"
        out = templates.OWN_TEMPLATES / name
        try:
            self._export_to(out, player_id=self.pid.get() or "000000")
        except Exception as e:  # noqa: BLE001
            messagebox.showerror("Feil", str(e))
            return
        messagebox.showinfo("Lagret", f"Malen er lagret i\n{out}\n\nDen blir med neste gang du bruker "
                            "Finn beste mal, og du kan apne face_bsm_alp i den som template.")


if __name__ == "__main__":
    root = tk.Tk()
    App(root)
    root.mainloop()
