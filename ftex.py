"""
ftex.py - les/skriv PES 2021 .ftex (FTEX v2.03) uten eksterne verktøy.

Strategi for skriving: vi gjenbruker headeren fra en eksisterende .ftex med
samme storrelse og pikselformat (template), og bytter bare ut mip-dataene med
de fra en ny .dds. Da slipper vi a gjette felt vi ikke trenger a forsta.

Format (slik det er observert i FL27-filene):
  0x00  'FTEX', float versjon (2.03), u16 pikselformat, u16 bredde, u16 hoyde ...
  0x10  u8 antall mipmaps
  0x40  mip-tabell, 16 byte per mip:
        u32 offset, u32 ukomprimert storrelse, u32 komprimert storrelse,
        u8 mip-indeks, u8 ftexs-nr, u16 antall chunks
  Hver mip: chunk-tabell (8 byte per chunk: u16 komp.str, u16 ukomp.str,
  u32 offset relativt til mip-start, bit 31 = ukomprimert), deretter
  zlib-komprimerte chunks pa maks 16 KiB ukomprimert.
"""
from __future__ import annotations

import struct
import sys
import zlib
from pathlib import Path

CHUNK = 0x4000
UNCOMPRESSED_FLAG = 0x80000000
DDS_HEADER = 128


def _mips(data: bytes):
    n = data[0x10]
    return [struct.unpack_from("<IIIBBH", data, 0x40 + 16 * i) for i in range(n)]


def read_mip_data(data: bytes, only=None) -> list[bytes]:
    """Returnerer ukomprimerte mip-data (storste forst). only = indeks for bare ett niva."""
    out = []
    for k, (off, dec, comp, idx, fx, chunks) in enumerate(_mips(data)):
        if only is not None and k != only:
            out.append(b"")
            continue
        buf = bytearray()
        for c in range(chunks):
            cs, ds, co = struct.unpack_from("<HHI", data, off + 8 * c)
            raw = data[off + (co & ~UNCOMPRESSED_FLAG): off + (co & ~UNCOMPRESSED_FLAG) + cs]
            if co & UNCOMPRESSED_FLAG:
                buf += raw
            else:
                buf += zlib.decompress(raw)
        if len(buf) != dec:
            raise ValueError(f"mip {idx}: fikk {len(buf)} byte, ventet {dec}")
        out.append(bytes(buf))
    return out


def ftex_to_dds_payload(ftex_path) -> bytes:
    return b"".join(read_mip_data(Path(ftex_path).read_bytes()))


def _encode_mip(mip: bytes) -> bytes:
    chunks = [mip[i:i + CHUNK] for i in range(0, len(mip), CHUNK)] or [b""]
    table, body = bytearray(), bytearray()
    pos = 8 * len(chunks)
    for ch in chunks:
        z = zlib.compress(ch, 9)
        if len(z) < len(ch):
            payload, flag = z, 0
        else:
            payload, flag = ch, UNCOMPRESSED_FLAG
        table += struct.pack("<HHI", len(payload) & 0xFFFF, len(ch) & 0xFFFF, (pos + len(body)) | flag)
        body += payload
    return bytes(table + body)


def dds_to_ftex(dds_path, template_ftex_path, out_path):
    """Lager ny .ftex fra .dds, med header kopiert fra template_ftex."""
    tmpl = Path(template_ftex_path).read_bytes()
    mips = _mips(tmpl)
    payload = Path(dds_path).read_bytes()[DDS_HEADER:]
    sizes = [m[1] for m in mips]
    if len(payload) < sum(sizes):
        raise ValueError("DDS-en har feil storrelse/format/mipmaps i forhold til template-.ftex. "
                         "Bruk samme storrelse (f.eks. 1024x1024) og DXT5 med alle mipmaps.")
    # del opp DDS-payload i mips (storst forst)
    parts, p = [], 0
    for s in sizes:
        parts.append(payload[p:p + s])
        p += s
    encoded = [_encode_mip(x) for x in parts]
    header_end = 0x40 + 16 * len(mips)
    head = bytearray(tmpl[:header_end])
    # originalen lagrer minste mip forst i fila; vi gjor det samme
    body = bytearray()
    offsets = [0] * len(mips)
    for i in reversed(range(len(mips))):
        offsets[i] = header_end + len(body)
        body += encoded[i]
    for i, (off, dec, comp, idx, fx, ch) in enumerate(mips):
        nch = max(1, (dec + CHUNK - 1) // CHUNK)
        struct.pack_into("<IIIBBH", head, 0x40 + 16 * i, offsets[i], dec, len(encoded[i]), idx, fx, nch)
    Path(out_path).write_bytes(bytes(head + body))




FOURCC = {2: b"DXT1", 4: b"DXT5", 3: b"DXT3"}


def ftex_info(path):
    d = Path(path).read_bytes()[:0x20]
    fmt, w, h = struct.unpack_from("<HHH", d, 8)
    return fmt, w, h, d[0x10]


def ftex_to_image(path):
    """Leser .ftex (DXT1/DXT5) som PIL-bilde (RGBA)."""
    import io
    from PIL import Image
    fmt, w, h, mips = ftex_info(path)
    if fmt not in FOURCC:
        raise ValueError(f"Ukjent ftex-format {fmt}")
    payload = ftex_to_dds_payload(path)
    hdr = bytearray(128)
    hdr[0:4] = b"DDS "
    struct.pack_into("<IIIIIII", hdr, 4, 124, 0x1 | 0x2 | 0x4 | 0x1000 | 0x20000 | 0x80000, h, w,
                     len(payload), 0, mips)
    struct.pack_into("<II", hdr, 76, 32, 0x4)
    hdr[84:88] = FOURCC[fmt]
    struct.pack_into("<I", hdr, 108, 0x1000 | 0x400008)
    return Image.open(io.BytesIO(bytes(hdr) + payload)).convert("RGBA")


def ftex_mip_image(path, level=2):
    """Leser bare ett mip-niva (f.eks. 256x256) - raskt for miniatyrbilder og skanning."""
    import io
    from PIL import Image
    data = Path(path).read_bytes()
    fmt, w, h = struct.unpack_from("<HHH", data, 8)
    if fmt not in FOURCC:
        raise ValueError(f"Ukjent ftex-format {fmt}")
    level = min(level, data[0x10] - 1)
    mw, mh = max(1, w >> level), max(1, h >> level)
    payload = read_mip_data(data, only=level)[level]
    hdr = bytearray(128)
    hdr[0:4] = b"DDS "
    struct.pack_into("<IIIIIII", hdr, 4, 124, 0x1 | 0x2 | 0x4 | 0x1000 | 0x80000, mh, mw, len(payload), 0, 1)
    struct.pack_into("<II", hdr, 76, 32, 0x4)
    hdr[84:88] = FOURCC[fmt]
    struct.pack_into("<I", hdr, 108, 0x1000)
    return Image.open(io.BytesIO(bytes(hdr) + payload)).convert("RGBA")


if __name__ == "__main__":
    # bruk: python ftex.py ny.dds template.ftex ut.ftex
    dds_to_ftex(sys.argv[1], sys.argv[2], sys.argv[3])
    print("Skrev", sys.argv[3])
