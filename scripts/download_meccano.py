#!/usr/bin/env python3
"""Download the MECCANO files this project uses (RGB videos + action annotations).

Works the same on macOS, Windows and Linux. Needs only Python 3.9+ (standard library,
no extra packages), so it can run before the project environment is installed.

Examples (from the repository root):
    python scripts/download_meccano.py                    # annotations only (65 KB)
    python scripts/download_meccano.py --videos test      # + the 7 test videos
    python scripts/download_meccano.py --videos all       # + all 20 videos (11.9 GB)
    python scripts/download_meccano.py --videos 0009,0012 # + specific videos
    python scripts/download_meccano.py --list             # sizes per video and split, downloads nothing
    python scripts/download_meccano.py --verify           # re-check CRC-32 of downloaded videos
On Windows use `py` instead of `python` if `python` is not on PATH.

How it works: the official server publishes one 11.9 GB zip of all videos. The script reads
the zip's directory with HTTP range requests and downloads only the videos you ask for, one
at a time, so you never need room for the whole zip. Interrupted downloads resume where they
stopped (just run the same command again). Every video is checked against the CRC-32 stored in
the zip. Files land in data/annotations/ and data/videos/, which git ignores: the dataset is
not redistributed through this repository.

Source: https://iplab.dmi.unict.it/MECCANO/  (please cite Ragusa, Furnari, Farinella, CVIU 2023)
"""
import argparse
import io
import json
import os
import shutil
import ssl
import struct
import sys
import time
import urllib.error
import urllib.request
import zipfile
import zlib
from datetime import datetime, timezone
from http.client import IncompleteRead
from pathlib import Path

BASE_URL = "https://iplab.dmi.unict.it/sharing/MECCANO/"
VIDEO_ZIP = BASE_URL + "MECCANO_RGB_Videos.zip"
ANN_ZIP = BASE_URL + "MECCANO_action_annotations.zip"
EXPECTED_SPLIT_SIZES = {"train": 11, "val": 2, "test": 7}   # published video-level split
CHUNK = 1 << 20
RETRIES = 6
USER_AGENT = "meccano-temporal-anticipation-downloader/1.0"


# ---------------------------------------------------------------- HTTP helpers
def ssl_context():
    """Use certifi's CA bundle when installed (fixes python.org builds on macOS), else the system store."""
    try:
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        return ssl.create_default_context()

SSL = ssl_context()


def request(url, start=None, end=None, method="GET"):
    headers = {"User-Agent": USER_AGENT}
    if start is not None:
        headers["Range"] = "bytes=%d-%s" % (start, "" if end is None else end)
    return urllib.request.urlopen(urllib.request.Request(url, headers=headers, method=method),
                                  timeout=60, context=SSL)


def with_retries(what, fn):
    """Run fn(); on network errors wait and try again (resumable callers pick up where they stopped)."""
    for attempt in range(1, RETRIES + 1):
        try:
            return fn()
        except (urllib.error.URLError, ConnectionError, TimeoutError, IncompleteRead, OSError) as e:
            if isinstance(e, urllib.error.HTTPError) and e.code in (403, 404):
                raise
            if isinstance(e, urllib.error.URLError) and isinstance(getattr(e, "reason", None), ssl.SSLCertVerificationError):
                sys.exit("SSL certificate check failed. On macOS with python.org Python run "
                         "'Install Certificates.command' from the Python folder, or `pip install certifi`.")
            if attempt == RETRIES:
                raise
            wait = min(60, 2 ** attempt)
            print("  network error during %s (%s); retrying in %d s [%d/%d]" % (what, e, wait, attempt, RETRIES - 1))
            time.sleep(wait)


def fetch_bytes(url, start=None, end=None):
    def go():
        with request(url, start, end) as r:
            data = r.read()
        if start is not None and end is not None and len(data) != end - start + 1:
            raise IncompleteRead(data)
        return data
    return with_retries("download", go)


class HttpRangeFile(io.RawIOBase):
    """Read-only, seekable view of a remote file, so zipfile can read the zip's directory remotely."""

    def __init__(self, url):
        self.url, self.pos = url, 0
        with with_retries("size check", lambda: request(url, method="HEAD")) as r:
            self.size = int(r.headers["Content-Length"])

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=io.SEEK_SET):
        self.pos = {io.SEEK_SET: 0, io.SEEK_CUR: self.pos, io.SEEK_END: self.size}[whence] + offset
        return self.pos

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        n = min(n, self.size - self.pos)
        if n <= 0:
            return b""
        data = fetch_bytes(self.url, self.pos, self.pos + n - 1)
        self.pos += len(data)
        return data

    def readinto(self, b):
        data = self.read(len(b))
        b[: len(data)] = data
        return len(data)


# ---------------------------------------------------------------- dataset pieces
def human(n):
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1000 or unit == "GB":
            return ("%.0f %s" if unit in ("B", "KB") else "%.1f %s") % (n, unit)
        n /= 1000.0


def get_annotations(out):
    """Download the action annotation CSVs (small) into out/annotations and return {split: [video ids]}."""
    ann_dir = out / "annotations"
    ann_dir.mkdir(parents=True, exist_ok=True)
    names = ["MECCANO_%s_actions.csv" % s for s in ("train", "val", "test")]
    if not all((ann_dir / n).exists() for n in names):
        print("Downloading action annotations ...")
        zf = zipfile.ZipFile(io.BytesIO(fetch_bytes(ANN_ZIP)))
        for info in zf.infolist():
            if info.filename.endswith((".csv", ".txt")):
                (ann_dir / Path(info.filename).name).write_bytes(zf.read(info))
    splits = {}
    for s in ("train", "val", "test"):
        with open(ann_dir / ("MECCANO_%s_actions.csv" % s), encoding="utf-8") as f:
            next(f)
            splits[s] = sorted({line.split(",", 1)[0] for line in f if line.strip()})
    for s, n in EXPECTED_SPLIT_SIZES.items():
        if len(splits[s]) != n:
            print("WARNING: %s split has %d videos, the published split has %d" % (s, len(splits[s]), n))
    print("Annotations: %s" % ", ".join("%s %d videos" % (s, len(v)) for s, v in splits.items()))
    return splits


def list_videos():
    """Read the remote zip's directory: {video_id: ZipInfo}."""
    zf = zipfile.ZipFile(HttpRangeFile(VIDEO_ZIP))
    return {Path(i.filename).stem: i for i in zf.infolist() if i.filename.endswith(".mp4")}


def crc32_of(path):
    crc = 0
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(CHUNK), b""):
            crc = zlib.crc32(chunk, crc)
    return crc


def download_video(vid, info, video_dir):
    """Download one video out of the remote zip, resumable, and verify size + CRC-32."""
    dst = video_dir / ("%s.mp4" % vid)
    if dst.exists() and dst.stat().st_size == info.file_size:
        print("  %s  already downloaded (%s)" % (vid, human(info.file_size)))
        return dst
    need = info.compress_size + info.file_size
    free = shutil.disk_usage(video_dir).free
    if free < need + (512 << 20):
        sys.exit("Not enough disk space for %s: need about %s free, have %s." % (vid, human(need), human(free)))

    # Where the compressed bytes of this member start: after its 30-byte local header + name + extra field.
    header = fetch_bytes(VIDEO_ZIP, info.header_offset, info.header_offset + 29)
    if header[:4] != b"PK\x03\x04":
        sys.exit("Unexpected zip layout for %s; the server file may have changed." % vid)
    name_len, extra_len = struct.unpack("<HH", header[26:30])
    data_start = info.header_offset + 30 + name_len + extra_len
    total = info.compress_size

    part = video_dir / ("%s.mp4.compressed.part" % vid)
    t0, done0 = time.time(), (part.stat().st_size if part.exists() else 0)

    def pull():
        have = part.stat().st_size if part.exists() else 0
        if have >= total:
            return
        with request(VIDEO_ZIP, data_start + have, data_start + total - 1) as r, open(part, "ab") as f:
            last = 0.0
            while True:
                chunk = r.read(CHUNK)
                if not chunk:
                    break
                f.write(chunk)
                have += len(chunk)
                now = time.time()
                if now - last > 1 or have >= total:
                    rate = (have - done0) / max(now - t0, 1e-6)
                    sys.stdout.write("\r  %s  %s / %s  %.1f MB/s   " % (vid, human(have), human(total), rate / 1e6))
                    sys.stdout.flush()
                    last = now
        if have < total:
            raise IncompleteRead(b"")

    if done0:
        print("  %s  resuming at %s" % (vid, human(done0)))
    with_retries("download of %s" % vid, pull)
    print()

    # Inflate (or copy, if stored) to the final file while checking CRC-32.
    tmp = video_dir / ("%s.mp4.part" % vid)
    crc, size = 0, 0
    inflater = zlib.decompressobj(-15) if info.compress_type == zipfile.ZIP_DEFLATED else None
    if info.compress_type not in (zipfile.ZIP_DEFLATED, zipfile.ZIP_STORED):
        sys.exit("Unsupported compression in the zip (type %d)." % info.compress_type)
    with open(part, "rb") as src, open(tmp, "wb") as out:
        for chunk in iter(lambda: src.read(CHUNK), b""):
            data = inflater.decompress(chunk) if inflater else chunk
            crc, size = zlib.crc32(data, crc), size + len(data)
            out.write(data)
        if inflater:
            tail = inflater.flush()
            crc, size = zlib.crc32(tail, crc), size + len(tail)
            out.write(tail)
    if crc != info.CRC or size != info.file_size:
        tmp.unlink()
        part.unlink()
        sys.exit("%s failed the CRC-32/size check; the partial file was removed, run again." % vid)
    os.replace(tmp, dst)
    part.unlink()
    print("  %s  OK  %s, CRC-32 %08x" % (vid, human(size), crc))
    return dst


# ---------------------------------------------------------------- main
def main():
    root = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--videos", default="", help="all | train | val | test | comma-separated ids like 0009,0012")
    ap.add_argument("--out", type=Path, default=root / "data", help="data folder (default: <repo>/data)")
    ap.add_argument("--list", action="store_true", help="show what is available and exit")
    ap.add_argument("--verify", action="store_true", help="re-check CRC-32 of videos already downloaded")
    args = ap.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    print("Data folder: %s" % out)

    splits = get_annotations(out)
    if not (args.videos or args.list or args.verify):
        print("Done. Add --videos test|val|train|all|<ids> to download videos (see --list for sizes).")
        return

    print("Reading the remote zip directory ...")
    members = list_videos()
    split_of = {v: s for s, vs in splits.items() for v in vs}
    if args.list:
        for s in ("train", "val", "test"):
            vs = [v for v in splits[s] if v in members]
            print("%-5s %2d videos  %8s  %s" % (s, len(vs), human(sum(members[v].file_size for v in vs)), " ".join(vs)))
        print("total %2d videos  %8s" % (len(members), human(sum(i.file_size for i in members.values()))))
        return

    video_dir = out / "videos"
    video_dir.mkdir(parents=True, exist_ok=True)
    if args.verify and not args.videos:
        wanted = sorted(p.stem for p in video_dir.glob("*.mp4"))
    elif args.videos in ("all", "train", "val", "test"):
        wanted = sorted(members) if args.videos == "all" else splits[args.videos]
    else:
        wanted = [v.strip().zfill(4) for v in args.videos.split(",") if v.strip()]
    unknown = [v for v in wanted if v not in members]
    if unknown:
        sys.exit("Unknown video ids: %s (valid: 0001 to 0020)" % ", ".join(unknown))

    if args.verify:
        bad = []
        for v in wanted:
            p = video_dir / ("%s.mp4" % v)
            ok = p.exists() and p.stat().st_size == members[v].file_size and crc32_of(p) == members[v].CRC
            print("  %s  %s" % (v, "OK" if ok else "MISSING OR CORRUPT"))
            if not ok:
                bad.append(v)
        if bad:
            sys.exit("Re-run with --videos %s to fix." % ",".join(bad))
        return

    print("Downloading %d video(s), %s:" % (len(wanted), human(sum(members[v].file_size for v in wanted))))
    for v in wanted:
        download_video(v, members[v], video_dir)

    manifest_path = out / "download_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    manifest.update({"source": VIDEO_ZIP, "annotations": ANN_ZIP})
    vids = manifest.setdefault("videos", {})
    for v in wanted:
        vids[v] = {"split": split_of.get(v), "bytes": members[v].file_size, "crc32": "%08x" % members[v].CRC,
                   "downloaded_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}
    manifest_path.write_text(json.dumps(manifest, indent=1, sort_keys=True), encoding="utf-8")
    print("All requested videos are in %s" % video_dir)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nStopped. Run the same command again to resume.")
        sys.exit(130)
