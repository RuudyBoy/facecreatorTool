"""
facecreator_gui.py - Windows-vennlig GUI (Tkinter, folger med Python).

Start:  dobbeltklikk start.bat   (eller: python facecreator_gui.py)
Krever: pip install pillow numpy
"""
from __future__ import annotations

import os
import tkinter as tk
from dataclasses import asdict
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from PIL import Image, ImageOps, ImageTk

import facecore as fc
import shape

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
    """Et lerret som viser et bilde og lar deg klikke/dra landemerker."""

    def __init__(self, app, parent, title, color, names, rotatable=False):
        self.app, self.color, self.names = app, color, names
        frame = ttk.LabelFrame(parent, text=title)
        frame.pack(side=tk.LEFT, padx=4, pady=4)
        self.canvas = tk.Canvas(frame, width=VIEW, height=VIEW, bg="#222")
        self.canvas.pack()
        self.rotation = 0  # antall kvart-omdreininger mot klokka
        if rotatable:
            bar = ttk.Frame(frame)
            bar.pack(fill=tk.X)
            ttk.Button(bar, text="Roter venstre", command=lambda: self.rotate(1)).pack(side=tk.LEFT, padx=2)
            ttk.Button(bar, text="Roter hoyre", command=lambda: self.rotate(-1)).pack(side=tk.LEFT, padx=2)
            ttk.Label(bar, text="(nullstiller punktene)").pack(side=tk.LEFT, padx=4)
        self.img: Image.Image | None = None
        self.scale = 1.0
        self.pts: list[list[float]] = []
        self.drag = None
        self.canvas.bind("<Button-1>", self.on_click)
        self.canvas.bind("<B1-Motion>", self.on_drag)
        self.canvas.bind("<ButtonRelease-1>", lambda e: setattr(self, "drag", None))
        self.canvas.bind("<Button-3>", self.on_right)

    def rotate(self, quarter_turns):
        if self.img is None:
            return
        self.rotation = (self.rotation + quarter_turns) % 4
        self.img = self.img.rotate(90 * quarter_turns, expand=True)
        self.pts = []
        self.set_image(self.img)
        self.app.update_hint()

    @property
    def done(self):
        return len(self.pts) >= len(self.names)

    def set_image(self, img: Image.Image):
        self.img = img
        self.scale = VIEW / max(img.size)
        self.redraw()

    def redraw(self):
        c = self.canvas
        c.delete("all")
        if self.img is None:
            c.create_text(VIEW / 2, VIEW / 2, text="Ingen bilde lastet", fill="#aaa")
            return
        w, h = self.img.size
        shown = self.img.convert("RGB").resize((int(w * self.scale), int(h * self.scale)))
        self._tk = ImageTk.PhotoImage(shown)
        c.create_image(0, 0, anchor="nw", image=self._tk)
        for i, (x, y) in enumerate(self.pts):
            sx, sy = x * self.scale, y * self.scale
            c.create_oval(sx - 4, sy - 4, sx + 4, sy + 4, outline="white", fill=self.color)
            c.create_text(sx + 9, sy - 9, text=str(i + 1), fill="yellow", font=("Arial", 9, "bold"))

    def _nearest(self, ex, ey):
        best, bd = None, 12 ** 2
        for i, (x, y) in enumerate(self.pts):
            d = (x * self.scale - ex) ** 2 + (y * self.scale - ey) ** 2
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
            self.pts.append([e.x / self.scale, e.y / self.scale])
            self.redraw()
            self.app.update_hint()

    def on_drag(self, e):
        if self.drag is not None:
            self.pts[self.drag] = [e.x / self.scale, e.y / self.scale]
            self.redraw()

    def on_right(self, _e):
        """Hoyreklikk = angre siste punkt."""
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

        top = ttk.Frame(root)
        top.pack(fill=tk.X, padx=6, pady=4)
        for txt, cmd in [("1. Foto forfra", self.load_photo),
                         ("2. Foto fra siden", self.load_side),
                         ("3. Template (face_bsm_alp.dds)", self.load_template),
                         ("Lagre prosjekt", self.save_project),
                         ("Apne prosjekt", self.open_project),
                         ("Lagre template-punkter", self.save_tpts),
                         ("Last template-punkter", self.load_tpts)]:
            ttk.Button(top, text=txt, command=cmd).pack(side=tk.LEFT, padx=2)

        self.hint = tk.StringVar()
        ttk.Label(root, textvariable=self.hint, font=("Arial", 11, "bold")).pack(anchor="w", padx=8)

        mid = ttk.Frame(root)
        mid.pack()
        self.photo = Panel(self, mid, "Foto forfra", "#e33", fc.LANDMARKS, rotatable=True)
        self.side = Panel(self, mid, "Foto fra siden (profil)", "#3c3", [n for n, _ in shape.PROFILE_LANDMARKS],
                          rotatable=True)
        self.tmpl = Panel(self, mid, "Template / resultat", "#3af", fc.LANDMARKS)

        # innstillinger - tekstur
        opts = ttk.LabelFrame(root, text="Tekstur")
        opts.pack(fill=tk.X, padx=6, pady=2)
        self.vars = {}
        sliders = [("blend", "Blanding", 0, 1, 1.0), ("feather", "Myk kant", 0, 80, 35),
                   ("shrink", "Krymp maske", 0, 40, 6), ("color_amount", "Fargematch", 0, 1, 0.85),
                   ("brightness", "Lysstyrke", -0.3, 0.3, 0.0), ("contrast", "Kontrast", 0.5, 1.5, 1.0),
                   ("saturation", "Metning", 0, 2, 1.0), ("edge_fix", "Kant-utjevning", 0, 1, 0.8)]
        for i, (key, label, lo, hi, val) in enumerate(sliders):
            v = tk.DoubleVar(value=val)
            self.vars[key] = v
            ttk.Label(opts, text=label).grid(row=i // 4, column=(i % 4) * 2, sticky="e", padx=4)
            ttk.Scale(opts, from_=lo, to=hi, variable=v, length=150).grid(row=i // 4, column=(i % 4) * 2 + 1)
        self.color_mode = tk.StringVar(value="template_to_photo")
        cm = ttk.Frame(opts)
        cm.grid(row=2, column=0, columnspan=8, sticky="w")
        for txt, val in [("Template -> foto-hudtone (hals/orer folger med)", "template_to_photo"),
                         ("Foto -> template-hudtone", "photo_to_template"),
                         ("Ingen fargematch", "none")]:
            ttk.Radiobutton(cm, text=txt, value=val, variable=self.color_mode).pack(side=tk.LEFT, padx=4)

        # innstillinger - hodeform
        so = ttk.LabelFrame(root, text="Hodeform")
        so.pack(fill=tk.X, padx=6, pady=2)
        self.shape_strength = tk.DoubleVar(value=1.0)
        self.shape_radius = tk.DoubleVar(value=0.035)
        self.make_shape = tk.BooleanVar(value=True)
        self.affect_hair = tk.BooleanVar(value=True)
        ttk.Checkbutton(so, text="Endre hodeform", variable=self.make_shape).pack(side=tk.LEFT, padx=4)
        ttk.Label(so, text="Styrke").pack(side=tk.LEFT)
        ttk.Scale(so, from_=0, to=1.5, variable=self.shape_strength, length=150).pack(side=tk.LEFT, padx=4)
        ttk.Label(so, text="Mykhet").pack(side=tk.LEFT)
        ttk.Scale(so, from_=0.02, to=0.06, variable=self.shape_radius, length=150).pack(side=tk.LEFT, padx=4)
        ttk.Checkbutton(so, text="Haret folger hodet", variable=self.affect_hair).pack(side=tk.LEFT, padx=4)

        bottom = ttk.Frame(root)
        bottom.pack(fill=tk.X, padx=6, pady=6)
        ttk.Label(bottom, text="Spiller-ID:").pack(side=tk.LEFT)
        self.pid = tk.StringVar(value="000000")
        ttk.Entry(bottom, textvariable=self.pid, width=10).pack(side=tk.LEFT, padx=4)
        ttk.Button(bottom, text="4. Forhandsvis tekstur", command=self.preview).pack(side=tk.LEFT, padx=4)
        ttk.Button(bottom, text="Vis template igjen", command=self.show_template).pack(side=tk.LEFT, padx=4)
        ttk.Button(bottom, text="Nullstill punkter", command=self.reset_pts).pack(side=tk.LEFT, padx=4)
        ttk.Button(bottom, text="5. Eksporter spillermappe", command=self.export).pack(side=tk.LEFT, padx=4)
        self.update_hint()

    # ---------------- hjelpere ----------------
    def update_hint(self):
        for name, panel in (("FOTO FORFRA", self.photo), ("PROFILFOTO", self.side), ("TEMPLATE", self.tmpl)):
            n = len(panel.pts)
            if panel.img is not None and not panel.done:
                self.hint.set(f"Klikk i {name}: punkt {n + 1}/{len(panel.names)} - {panel.names[n]}"
                              "   (dra for a flytte, hoyreklikk = angre)")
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
                           edge_fix=v["edge_fix"])

    def shape_settings(self) -> shape.ShapeSettings:
        return shape.ShapeSettings(strength=self.shape_strength.get(), radius=self.shape_radius.get(),
                                   use_side=self.side.done, affect_hair=self.affect_hair.get())

    # ---------------- handlinger ----------------
    def load_photo(self, path=None):
        path = path or filedialog.askopenfilename(filetypes=[("Bilder", "*.jpg *.jpeg *.png *.bmp *.webp")])
        if path:
            self.photo_path = path
            self.photo.pts, self.photo.rotation = [], 0
            self.photo.set_image(open_photo(path))
            self.update_hint()

    def load_side(self, path=None):
        path = path or filedialog.askopenfilename(filetypes=[("Bilder", "*.jpg *.jpeg *.png *.bmp *.webp")])
        if path:
            self.side_path = path
            self.side.pts, self.side.rotation = [], 0
            self.side.set_image(open_photo(path))
            self.update_hint()

    def load_template(self, path=None):
        path = path or filedialog.askopenfilename(filetypes=[("Tekstur", "*.dds *.png *.tga *.bmp")])
        if path:
            self.template_path = path
            self.template_img = fc.load_rgba(path)
            default = Path(__file__).with_name("default_template_points_pes21.json")
            if not self.tmpl.pts and self.template_img.size == (1024, 1024) and default.exists():
                self.tmpl.pts = fc.load_template_points(default)
            self.tmpl.set_image(self.template_img)
            if fc.template_player_dir(path) is None:
                messagebox.showwarning("Merk", "Templaten ligger ikke i en vanlig face-mappe "
                                       "(<ID>\\sourceimages\\#windx11\\). Da kan bare teksturen eksporteres, "
                                       "ikke hodeform.")
            self.update_hint()

    def show_template(self):
        if self.template_img is not None:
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
            self.tmpl.pts = fc.load_template_points(p)
            self.tmpl.redraw(); self.update_hint()

    def save_project(self):
        p = filedialog.asksaveasfilename(defaultextension=".json", filetypes=[("Prosjekt", "*.json")])
        if p:
            fc.Project(self.photo_path, self.template_path, self.photo.pts, self.tmpl.pts,
                       self.pid.get(), self.settings(), self.side_path, self.side.pts,
                       asdict(self.shape_settings()), self.photo.rotation, self.side.rotation).save(p)

    def open_project(self):
        p = filedialog.askopenfilename(filetypes=[("Prosjekt", "*.json")])
        if not p:
            return
        pr = fc.Project.load(p)
        if pr.photo_path and Path(pr.photo_path).exists():
            self.load_photo(pr.photo_path)
        if pr.side_path and Path(pr.side_path).exists():
            self.load_side(pr.side_path)
        if pr.template_path and Path(pr.template_path).exists():
            self.load_template(pr.template_path)
        for panel, rot in ((self.photo, pr.photo_rotation), (self.side, pr.side_rotation)):
            if panel.img is not None and rot:
                panel.rotate(rot)
        self.photo.pts, self.tmpl.pts, self.side.pts = pr.photo_pts, pr.template_pts, pr.side_pts
        self.pid.set(pr.player_id)
        for k in self.vars:
            self.vars[k].set(getattr(pr.settings, k))
        self.color_mode.set(pr.settings.color_mode)
        if pr.shape:
            self.shape_strength.set(pr.shape.get("strength", 1.0))
            self.shape_radius.set(pr.shape.get("radius", 0.035))
            self.affect_hair.set(pr.shape.get("affect_hair", True))
        for x in (self.photo, self.side, self.tmpl):
            x.redraw()
        self.update_hint()

    def preview(self):
        if self.photo.img is None or self.template_img is None:
            messagebox.showerror("Mangler", "Last inn foto forfra og template forst.")
            return False
        try:
            self.result, _ = fc.build_face(self.photo.img, self.template_img,
                                           self.photo.pts, self.tmpl.pts, self.settings())
        except Exception as e:  # noqa: BLE001
            messagebox.showerror("Feil", str(e))
            return False
        self.tmpl.set_image(self.result)
        return True

    def export(self):
        if not self.preview():
            return
        out = filedialog.askdirectory(title="Velg mappe for eksport (f.eks. et tomt arbeidsmappe)")
        if not out:
            return
        try:
            files = fc.export_player(
                self.result, self.template_path, out, self.pid.get(),
                front_pts=self.photo.pts if self.make_shape.get() else None,
                side_pts=self.side.pts if self.side.done else None,
                shape_settings=self.shape_settings(), template_pts=self.tmpl.pts)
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


if __name__ == "__main__":
    root = tk.Tk()
    App(root)
    root.mainloop()
