"""
fmdl.py - les og endre verteksposisjoner i PES 2021 .fmdl (FMDL v2.03).

Vi endrer bare tall pa plass (posisjoner, normaler), aldri strukturen,
sa filstorrelsen er uendret. Derfor kan .fmdl ogsa patches direkte inne i
face.fpk (fpk lagrer filene ukomprimert, og MD5 i fpk er av filnavnet).

Kartlagt fra brukerens filer:
  header 0x20: u32 antall seksjon0-blokker, u32 antall seksjon1-blokker
  header 0x28: u32 s0 offset, s0 lengde, s1 offset, s1 lengde
  0x40: seksjon0-info (u16 id, u16 antall, u32 offset), deretter seksjon1-info (u32 id, u32 offset, u32 lengde)
  s0 blokk 3  = mesher (0x30 byte), blokk 9 = mesh-format-tilordning (8 byte),
  blokk 10 = meshformat (8 byte), blokk 11 = verteksformat (4 byte),
  blokk 14 = bufferoffsets (16 byte), s1 blokk 2 = verteks/indeks-data.
  Verteksformat usage: 0=posisjon(float3) 2=normal(half4) 14=tangent(half4)
  1=bonevekter 7=boneindekser 8=UV0(half2) 3=farge
"""
from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np

USAGE_POS, USAGE_NORMAL, USAGE_TANGENT, USAGE_UV0 = 0, 2, 14, 8


@dataclass
class Mesh:
    index: int
    vertex_count: int
    first_face_vertex: int
    face_vertex_count: int
    pos_offset: int          # absolutt offset i fila
    add_offset: int          # absolutt offset til "tilleggsdata" (normal, uv ...)
    add_stride: int
    normal_off: int | None   # offset innen tilleggsdata
    tangent_off: int | None
    uv_off: int | None


class Fmdl:
    def __init__(self, data: bytes):
        self.data = bytearray(data)
        if self.data[:4] != b"FMDL":
            raise ValueError("Ikke en FMDL-fil")
        n0, n1 = struct.unpack_from("<II", self.data, 0x20)
        s0off, _, s1off, _ = struct.unpack_from("<IIII", self.data, 0x28)
        self.b0 = {}
        for i in range(n0):
            bid, cnt, off = struct.unpack_from("<HHI", self.data, 0x40 + 8 * i)
            self.b0[bid] = (cnt, s0off + off)
        p = 0x40 + 8 * n0
        self.b1 = {}
        for i in range(n1):
            bid, off, ln = struct.unpack_from("<III", self.data, p + 12 * i)
            self.b1[bid] = (s1off + off, ln)
        buf_base = self.b1[2][0]
        buffers = [struct.unpack_from("<IIII", self.data, o) for o in self._entries(14, 16)]
        self.buffer_abs = [buf_base + b[2] for b in buffers]
        mfa = [struct.unpack_from("<BBBBHH", self.data, o) for o in self._entries(9, 8)]
        mf = [struct.unpack_from("<BBBBI", self.data, o) for o in self._entries(10, 8)]
        vf = [struct.unpack_from("<BBH", self.data, o) for o in self._entries(11, 4)]
        self.meshes: list[Mesh] = []
        for mi, o in enumerate(self._entries(3, 0x30)):
            assign = struct.unpack_from("<H", self.data, o + 8)[0]
            vcount = struct.unpack_from("<H", self.data, o + 10)[0]
            ffv, fvc = struct.unpack_from("<II", self.data, o + 0x10)
            n_mf, n_vf, _, _, mf0, vf0 = mfa[assign]
            pos_off = add_off = None
            add_stride = 0
            offs = {}
            vfi = vf0
            for k in range(n_mf):
                bidx, nvf, stride, _typ, off = mf[mf0 + k]
                for j in range(nvf):
                    usage, _dtype, voff = vf[vfi + j]
                    if usage == USAGE_POS:
                        pos_off = self.buffer_abs[bidx] + off
                    else:
                        offs[usage] = voff
                if bidx == 1 and add_off is None:
                    add_off = self.buffer_abs[bidx] + off
                    add_stride = stride
                vfi += nvf
            self.meshes.append(Mesh(mi, vcount, ffv, fvc, pos_off, add_off, add_stride,
                                    offs.get(USAGE_NORMAL), offs.get(USAGE_TANGENT), offs.get(USAGE_UV0)))
        self.index_abs = self.buffer_abs[2] if len(self.buffer_abs) > 2 else None

    def _entries(self, bid, size):
        cnt, off = self.b0.get(bid, (0, 0))
        return [off + k * size for k in range(cnt)]

    @staticmethod
    def load(path) -> "Fmdl":
        return Fmdl(Path(path).read_bytes())

    # ---------------- lesing ----------------
    def positions(self, m: Mesh) -> np.ndarray:
        return np.frombuffer(self.data, np.float32, m.vertex_count * 3, m.pos_offset).reshape(-1, 3).copy()

    def _add_field(self, m: Mesh, field_off: int, dtype, n: int) -> np.ndarray:
        rows = np.frombuffer(self.data, np.uint8, m.vertex_count * m.add_stride, m.add_offset)
        rows = rows.reshape(m.vertex_count, m.add_stride)
        size = np.dtype(dtype).itemsize * n
        return rows[:, field_off:field_off + size].copy().view(dtype).reshape(m.vertex_count, n)

    def uvs(self, m: Mesh) -> np.ndarray | None:
        if m.uv_off is None:
            return None
        return self._add_field(m, m.uv_off, np.float16, 2).astype(np.float32)

    def normals(self, m: Mesh) -> np.ndarray | None:
        if m.normal_off is None:
            return None
        return self._add_field(m, m.normal_off, np.float16, 4).astype(np.float32)

    def faces(self, m: Mesh) -> np.ndarray:
        idx = np.frombuffer(self.data, np.uint16, m.face_vertex_count, self.index_abs + 2 * m.first_face_vertex)
        return idx.reshape(-1, 3).astype(np.int64)

    # ---------------- skriving ----------------
    def set_positions(self, m: Mesh, pos: np.ndarray):
        b = np.ascontiguousarray(pos, dtype=np.float32).tobytes()
        self.data[m.pos_offset:m.pos_offset + len(b)] = b

    def set_normals(self, m: Mesh, nrm: np.ndarray):
        """Skriver xyz (w beholdes)."""
        if m.normal_off is None:
            return
        old = self.normals(m)
        old[:, :3] = nrm
        h = old.astype(np.float16)
        for v in range(m.vertex_count):
            o = m.add_offset + v * m.add_stride + m.normal_off
            self.data[o:o + 8] = h[v].tobytes()

    def recompute_normals(self, m: Mesh, old_pos: np.ndarray, new_pos: np.ndarray):
        """Roterer eksisterende normaler med endringen i flatenormaler (bevarer
        spillets glatting/sømmer bedre enn a beregne helt nye)."""
        f = self.faces(m)
        if len(f) == 0 or m.normal_off is None:
            return

        def vnorm(p):
            fn = np.cross(p[f[:, 1]] - p[f[:, 0]], p[f[:, 2]] - p[f[:, 0]])
            vn = np.zeros_like(p)
            for k in range(3):
                np.add.at(vn, f[:, k], fn)
            return vn / (np.linalg.norm(vn, axis=1, keepdims=True) + 1e-12)

        a, b = vnorm(old_pos), vnorm(new_pos)
        n = self.normals(m)[:, :3]
        # Rodrigues: roter n med rotasjonen som tar a -> b
        v = np.cross(a, b)
        c = np.sum(a * b, axis=1, keepdims=True)
        k = 1.0 / (1.0 + c + 1e-9)
        rot = n * c + np.cross(v, n) + v * (np.sum(v * n, axis=1, keepdims=True) * k)
        rot /= np.linalg.norm(rot, axis=1, keepdims=True) + 1e-12
        self.set_normals(m, rot)

    def save(self, path):
        Path(path).write_bytes(bytes(self.data))

    # ---------------- strenger (teksturstier) ----------------
    def strings(self) -> list[str]:
        base = self.b1[3][0]
        out = []
        for o in self._entries(12, 8):
            _sec, ln, off = struct.unpack_from("<HHI", self.data, o)
            out.append(bytes(self.data[base + off:base + off + ln]).decode("latin1"))
        return out

    def texture_refs(self) -> list[tuple[str, str]]:
        st = self.strings()
        return [(st[a], st[b]) for a, b in (struct.unpack_from("<HH", self.data, o) for o in self._entries(6, 4))]

    def mesh_textures(self, m: Mesh) -> dict:
        """{parameternavn: teksturfilnavn} for meshens materiale."""
        st = self.strings()
        refs = self.texture_refs()
        mesh_off = self._entries(3, 0x30)[m.index]
        mi = struct.unpack_from("<H", self.data, mesh_off + 4)[0]
        inst = self._entries(4, 0x10)
        if mi >= len(inst):
            return {}
        _name, _pad, _mat, ntex, _npar, ftex, _fpar = struct.unpack_from("<HHHBBHH", self.data, inst[mi])
        assigns = self._entries(7, 4)
        out = {}
        for k in range(ftex, min(ftex + ntex, len(assigns))):
            pname, tidx = struct.unpack_from("<HH", self.data, assigns[k])
            if pname < len(st) and tidx < len(refs):
                out[st[pname]] = refs[tidx][0]
        return out

    def skin_mesh_index(self) -> int:
        """Den storste meshen som bruker face_bsm_alp som grunntekstur (ansiktshuden)."""
        best, best_n = None, -1
        for m in self.meshes:
            if m.pos_offset is None or m.vertex_count < 50:
                continue
            tex = self.mesh_textures(m).get("Base_Tex_SRGB", "")
            if tex.lower().startswith("face_bsm") and m.vertex_count > best_n:
                if len(np.unique(self.positions(m).round(4), axis=0)) > 1:
                    best, best_n = m.index, m.vertex_count
        if best is None:  # ukjent oppbygning: storste mesh
            best = max(self.meshes, key=lambda m: m.vertex_count).index
        return best

    def replace_strings(self, fn) -> int:
        """fn(streng) -> ny streng eller None. Nye strenger legges til bakerst i
        strengdata-blokka (som er sist i fila), og tabellen pekes dit.
        Returnerer antall endrede strenger. Filstorrelsen kan endres."""
        sd_abs, sd_len = self.b1[3]
        if sd_abs + sd_len != len(self.data):
            raise ValueError("Strengdata er ikke sist i fila - kan ikke utvide.")
        n0, n1 = struct.unpack_from("<II", self.data, 0x20)
        extra = bytearray()
        changed = 0
        for o in self._entries(12, 8):
            sec, ln, off = struct.unpack_from("<HHI", self.data, o)
            old = bytes(self.data[sd_abs + off:sd_abs + off + ln]).decode("latin1")
            new = fn(old)
            if new is None or new == old:
                continue
            nb = new.encode("latin1")
            struct.pack_into("<HHI", self.data, o, sec, len(nb), sd_len + len(extra))
            extra += nb + b"\0"
            changed += 1
        if not changed:
            return 0
        self.data += extra
        new_len = sd_len + len(extra)
        # seksjon1-info: blokk 3 sin lengde, og total seksjon1-lengde i headeren
        p = 0x40 + 8 * n0
        for i in range(n1):
            bid, off, ln = struct.unpack_from("<III", self.data, p + 12 * i)
            if bid == 3:
                struct.pack_into("<III", self.data, p + 12 * i, bid, off, new_len)
        s1off, s1len = struct.unpack_from("<II", self.data, 0x30)
        struct.pack_into("<I", self.data, 0x34, s1len + len(extra))
        self.b1[3] = (sd_abs, new_len)
        return changed


# ---------------------------------------------------------------------------
# FPK: patch en fil inne i face.fpk (samme storrelse)
# ---------------------------------------------------------------------------
def fpk_entries(data: bytes):
    n = struct.unpack_from("<I", data, 0x24)[0]
    out = []
    for i in range(n):
        off, size, noff, nlen = struct.unpack_from("<QQQQ", data, 0x30 + 0x30 * i)
        out.append((data[noff:noff + nlen].decode(), off, size))
    return out


def fpk_read(path, name) -> bytes:
    d = Path(path).read_bytes()
    for n, off, size in fpk_entries(d):
        if n == name:
            return d[off:off + size]
    raise KeyError(name)


def fpk_rebuild(fpk_in, replacements: dict, fpk_out):
    """Skriver fpk pa nytt med nye filer (kan ha ny storrelse). Navn og MD5 beholdes."""
    d = bytes(Path(fpk_in).read_bytes())
    ents = fpk_entries(d)
    n = len(ents)
    first = min(off for _, off, _ in ents)
    head = bytearray(d[:first])
    body = bytearray()
    for i, (name, off, size) in enumerate(ents):
        data = replacements.get(name, d[off:off + size])
        pos = first + len(body)
        struct.pack_into("<QQ", head, 0x30 + 0x30 * i, pos, len(data))
        body += data
        body += b"\0" * ((-len(body)) % 16)
    out = head + body
    struct.pack_into("<I", out, 0x0A, len(out))  # total filstorrelse
    assert n == struct.unpack_from("<I", out, 0x24)[0]
    Path(fpk_out).write_bytes(bytes(out))


def fpk_replace_same_size(fpk_in, name, new_bytes, fpk_out):
    d = bytearray(Path(fpk_in).read_bytes())
    for n, off, size in fpk_entries(d):
        if n == name:
            if len(new_bytes) != size:
                raise ValueError("Ny fil har annen storrelse; kan ikke patches pa plass.")
            d[off:off + size] = new_bytes
            Path(fpk_out).write_bytes(bytes(d))
            return
    raise KeyError(name)
