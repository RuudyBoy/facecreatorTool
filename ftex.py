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


def _dxt_size(w, h, fmt=4):
    bs = 8 if fmt == 2 else 16
    return max(1, (w + 3) // 4) * max(1, (h + 3) // 4) * bs


def dds_to_ftex(dds_path, template_ftex_path, out_path):
    """Lager ny .ftex (DXT5, alle mips i dds-fila) fra en DXT5-.dds.
    Headeren kopieres fra template-.ftex, men format, storrelse og mip-tabell
    skrives pa nytt - malen kan derfor ha et annet format (DXT1, BC7 ...) eller
    en annen storrelse enn var tekstur."""
    tmpl = Path(template_ftex_path).read_bytes()
    dds = Path(dds_path).read_bytes()
    h, w = struct.unpack_from("<II", dds, 12)
    n = max(1, struct.unpack_from("<I", dds, 28)[0])
    if dds[84:88] != b"DXT5":
        raise ValueError("Forventet DXT5-dds")
    payload = dds[DDS_HEADER:]
    parts, p = [], 0
    mw, mh = w, h
    for _ in range(n):
        sz = _dxt_size(mw, mh)
        parts.append(payload[p:p + sz])
        p += sz
        mw, mh = max(1, mw // 2), max(1, mh // 2)
    if p > len(payload):
        raise ValueError("DDS-fila er for kort")
    encoded = [_encode_mip(x) for x in parts]
    header_end = 0x40 + 16 * n
    head = bytearray(header_end)
    head[:0x40] = tmpl[:0x40]
    struct.pack_into("<HHH", head, 8, 4, w, h)   # 4 = DXT5
    head[0x10] = n
    head[0x30:0x40] = bytes(16)                   # hash i noen maler - ikke gyldig for ny tekstur
    body = bytearray()
    offsets = [0] * n
    for i in reversed(range(n)):                  # minste mip forst i fila, som originalene
        offsets[i] = header_end + len(body)
        body += encoded[i]
    for i in range(n):
        dec = len(parts[i])
        nch = max(1, (dec + CHUNK - 1) // CHUNK)
        struct.pack_into("<IIIBBH", head, 0x40 + 16 * i, offsets[i], dec, len(encoded[i]), i, 0, nch)
    Path(out_path).write_bytes(bytes(head + body))


FOURCC = {2: b"DXT1", 4: b"DXT5", 3: b"DXT3"}
DXGI = {11: 98}   # 11 = BC7 (DXGI_FORMAT_BC7_UNORM)


def ftex_info(path):
    d = Path(path).read_bytes()[:0x20]
    fmt, w, h = struct.unpack_from("<HHH", d, 8)
    return fmt, w, h, d[0x10]


def _decode(fmt, w, h, payload):
    import io
    from PIL import Image
    hdr = bytearray(128)
    hdr[0:4] = b"DDS "
    struct.pack_into("<IIIIIII", hdr, 4, 124, 0x1 | 0x2 | 0x4 | 0x1000 | 0x80000, h, w, len(payload), 0, 1)
    struct.pack_into("<II", hdr, 76, 32, 0x4)
    struct.pack_into("<I", hdr, 108, 0x1000)
    if fmt in FOURCC:
        hdr[84:88] = FOURCC[fmt]
        data = bytes(hdr) + payload
    elif fmt in DXGI:
        hdr[84:88] = b"DX10"
        data = bytes(hdr) + struct.pack("<IIIII", DXGI[fmt], 3, 0, 1, 0) + payload
    else:
        raise ValueError(f"Ukjent ftex-format {fmt}")
    return Image.open(io.BytesIO(data)).convert("RGBA")


def ftex_to_image(path):
    """Leser storste mip av en .ftex (DXT1/DXT5/BC7) som PIL-bilde (RGBA)."""
    data = Path(path).read_bytes()
    fmt, w, h = struct.unpack_from("<HHH", data, 8)
    return _decode(fmt, w, h, read_mip_data(data, only=0)[0])


def ftex_mip_image(path, level=2):
    """Leser bare ett mip-niva (f.eks. 256x256) - raskt for miniatyrbilder og skanning."""
    from PIL import Image
    data = Path(path).read_bytes()
    fmt, w, h = struct.unpack_from("<HHH", data, 8)
    n = max(1, data[0x10])
    lv = min(level, n - 1)
    img = _decode(fmt, max(1, w >> lv), max(1, h >> lv), read_mip_data(data, only=lv)[lv])
    want = (max(1, w >> level), max(1, h >> level))
    return img if img.size == want else img.resize(want, Image.BILINEAR)


if __name__ == "__main__":
    # bruk: python ftex.py ny.dds template.ftex ut.ftex
    dds_to_ftex(sys.argv[1], sys.argv[2], sys.argv[3])
    print("Skrev", sys.argv[3])
