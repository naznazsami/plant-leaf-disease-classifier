"""Random access to a remote zip file over HTTP range requests (standard library only).

Used to pull individual images out of the 2 GB PlantVillage data.zip without downloading all of it.
"""
from __future__ import annotations

import http.client
import io
import json
import struct
import time
import urllib.error
import urllib.request
import zipfile
import zlib
from pathlib import Path

CHUNK = 1 << 20  # central directory is fetched in 1 MB pieces so a dropped connection retries one piece


class RemoteZip:
    def __init__(self, url: str):
        self.url = url
        self.resolve()

    def resolve(self) -> None:
        # Hugging Face redirects to a signed CDN URL: resolve it once, refresh if it expires.
        for attempt in range(8):
            try:
                req = urllib.request.Request(self.url, method="HEAD")
                with urllib.request.urlopen(req, timeout=60) as r:
                    self.cdn_url = r.url
                    self.size = int(r.headers["Content-Length"])
                    return
            except (OSError, http.client.HTTPException):
                time.sleep(3 * (attempt + 1))
        raise RuntimeError(f"could not reach {self.url}")

    def get(self, start: int, end: int, retries: int = 8) -> bytes:
        """Bytes [start, end] inclusive, retrying dropped or short responses."""
        want = end - start + 1
        for attempt in range(retries):
            try:
                req = urllib.request.Request(self.cdn_url, headers={"Range": f"bytes={start}-{end}"})
                with urllib.request.urlopen(req, timeout=90) as r:
                    data = r.read()
                if len(data) == want:
                    return data
            except urllib.error.HTTPError as e:
                if e.code in (401, 403):
                    self.resolve()
            except (OSError, http.client.HTTPException):
                pass
            time.sleep(min(30, 2 * (attempt + 1)))
        raise RuntimeError(f"failed to fetch bytes {start}-{end} after {retries} attempts")


class _RangeIO(io.RawIOBase):
    """Seekable file object over a RemoteZip so zipfile can parse the central directory."""

    def __init__(self, rz: RemoteZip):
        self.rz, self.pos = rz, 0

    def seekable(self): return True
    def readable(self): return True
    def tell(self): return self.pos

    def seek(self, off, whence=0):
        self.pos = {0: off, 1: self.pos + off, 2: self.rz.size + off}[whence]
        return self.pos

    def read(self, n=-1):
        if n < 0:
            n = self.rz.size - self.pos
        end = min(self.pos + n, self.rz.size)
        begin, chunks = self.pos, []
        while self.pos < end:
            piece = self.rz.get(self.pos, min(self.pos + CHUNK, end) - 1)
            chunks.append(piece)
            self.pos += len(piece)
            if end - begin > CHUNK:
                print(f"  central directory: {(self.pos - begin) / 1e6:.1f}/{(end - begin) / 1e6:.1f} MB", flush=True)
        return b"".join(chunks)


def build_index(rz: RemoteZip, index_path: Path, prefix: str) -> None:
    """Save [name, header_offset, compress_size, method, file_size] for members containing `prefix`."""
    zf = zipfile.ZipFile(_RangeIO(rz))
    members = [[i.filename, i.header_offset, i.compress_size, i.compress_type, i.file_size]
               for i in zf.infolist() if prefix in i.filename and not i.is_dir()]
    index_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = index_path.with_suffix(".tmp")
    tmp.write_text(json.dumps({"members": members}), encoding="utf-8")
    tmp.replace(index_path)


def load_index(index_path: Path) -> list[list]:
    return json.loads(index_path.read_text(encoding="utf-8"))["members"]


def fetch_member(rz: RemoteZip, header_offset: int, compress_size: int, method: int, out: Path) -> int:
    """Download one member's bytes, decompress, write atomically to `out`. Returns bytes fetched."""
    blob = rz.get(header_offset, min(header_offset + 30 + 512 + compress_size, rz.size) - 1)
    sig, *_, name_len, extra_len = struct.unpack("<IHHHHHIIIHH", blob[:30])
    if sig != 0x04034B50:
        raise RuntimeError(f"bad local file header at offset {header_offset}")
    start = 30 + name_len + extra_len
    if start + compress_size > len(blob):  # unusually large extra field
        blob += rz.get(header_offset + len(blob), header_offset + start + compress_size - 1)
    data = blob[start:start + compress_size]
    if method == zipfile.ZIP_DEFLATED:
        data = zlib.decompress(data, -15)
    elif method != zipfile.ZIP_STORED:
        raise RuntimeError(f"unsupported compression method {method}")
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".part")
    tmp.write_bytes(data)
    tmp.replace(out)
    return len(blob)
