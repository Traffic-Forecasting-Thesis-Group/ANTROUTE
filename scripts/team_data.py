"""Publishable, checksummed runtime data bundles; uses only the Python standard library."""
from __future__ import annotations

import argparse
import bisect
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import sys
import time
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "traffic_system/configs/team_data.json"
REPOSITORY = "Traffic-Forecasting-Thesis-Group/ANTROUTE"
CHUNK = 512 * 1024 * 1024


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def safe_path(root, name):
    relative = PurePosixPath(name)
    if relative.is_absolute() or ".." in relative.parts or "\\" in name or ":" in name:
        raise ValueError(f"Unsafe bundle path: {name}")
    result = (root / name).resolve()
    if not result.is_relative_to(root.resolve()):
        raise ValueError(f"Bundle path leaves destination: {name}")
    return result


class PartWriter:
    """Non-seekable ZIP output split into assets below GitHub's per-asset limit."""
    def __init__(self, folder, prefix, limit=CHUNK):
        self.folder, self.prefix, self.limit = folder, prefix, limit
        self.position = 0
        self.handle = None
        self.paths = []

    def tell(self):
        return self.position

    def write(self, data):
        view = memoryview(data)
        total = len(view)
        while view:
            if self.handle is None or self.handle.tell() == self.limit:
                if self.handle:
                    self.handle.close()
                path = self.folder / f"{self.prefix}.zip.{len(self.paths) + 1:03d}"
                self.paths.append(path)
                self.handle = path.open("wb")
            size = min(len(view), self.limit - self.handle.tell())
            self.handle.write(view[:size])
            self.position += size
            view = view[size:]
        return total

    def flush(self):
        if self.handle:
            self.handle.flush()

    def close(self):
        if self.handle:
            self.handle.close()


class PartReader(io.RawIOBase):
    """Seek across downloaded ZIP parts without making a second multi-GB copy."""
    def __init__(self, paths):
        self.paths = paths
        self.offsets = [0]
        for path in paths:
            self.offsets.append(self.offsets[-1] + path.stat().st_size)
        self.position = 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        position = offset + (self.position if whence == 1 else self.offsets[-1] if whence == 2 else 0)
        if position < 0:
            raise ValueError("Negative seek")
        self.position = position
        return position

    def read(self, size=-1):
        remaining = max(0, self.offsets[-1] - self.position)
        size = remaining if size < 0 else min(size, remaining)
        blocks = []
        while size:
            index = bisect.bisect_right(self.offsets, self.position) - 1
            count = min(size, self.offsets[index + 1] - self.position)
            with self.paths[index].open("rb") as stream:
                stream.seek(self.position - self.offsets[index])
                block = stream.read(count)
            if not block:
                raise OSError("Truncated archive part")
            blocks.append(block)
            self.position += len(block)
            size -= len(block)
        return b"".join(blocks)


def valid_file(path, entry):
    return path.is_file() and path.stat().st_size == entry["bytes"] and digest(path) == entry["sha256"]


def pack(tag, folder, selected=None):
    folder.mkdir(parents=True, exist_ok=True)
    groups = {
        "networks": ["traffic_system/data/processed/" + name for name in
                     ("study_network.json", "live_network.json", "historical_weather.json")],
        "captures": [path.relative_to(ROOT).as_posix() for path in
                     sorted((ROOT / "traffic_system/data/live/raw").glob("*/*.json.gz"))],
        "historical": ["traffic_system/data/processed/temporal/traffic_hourly.csv"],
    }
    if not groups["captures"]:
        raise ValueError("No saved live captures to share")
    if selected:
        groups = {name: value for name, value in groups.items() if name in selected}
        manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
        if manifest["tag"] != tag:
            raise ValueError("Partial repack requires the existing release tag")
        manifest["repository_files"] = {}
    else:
        manifest = {"version": 1, "repository": REPOSITORY, "tag": tag, "groups": {}, "repository_files": {}}
    tracked = subprocess.check_output(["git", "ls-files", "traffic_system/configs", "traffic_system/data/processed",
                                       "traffic_system/data/raw/study/places_gazetteer.csv"], cwd=ROOT, text=True)
    for name in tracked.splitlines():
        if name == MANIFEST.relative_to(ROOT).as_posix() or name.endswith("/embeddings.pt"):
            continue
        path = ROOT / name
        manifest["repository_files"][name] = {"bytes": path.stat().st_size, "sha256": digest(path)}
    for group, names in groups.items():
        print(f"Packaging {group}: {len(names)} files", flush=True)
        writer = PartWriter(folder, group)
        files = {}
        try:
            with zipfile.ZipFile(writer, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1, allowZip64=True) as archive:
                for index, name in enumerate(names):
                    path = ROOT / name
                    # Gzip captures are already compressed. Retain their exact original bytes.
                    info = zipfile.ZipInfo.from_file(path, name)
                    info.compress_type = zipfile.ZIP_STORED if name.endswith(".gz") else zipfile.ZIP_DEFLATED
                    info._compresslevel = 1
                    value = hashlib.sha256()
                    size = path.stat().st_size
                    with path.open("rb") as source, archive.open(info, "w", force_zip64=True) as target:
                        for block in iter(lambda: source.read(4 * 1024 * 1024), b""):
                            target.write(block)
                            value.update(block)
                    if path.stat().st_size != size:
                        raise ValueError(f"File changed during packaging: {name}")
                    files[name] = {"bytes": size, "sha256": value.hexdigest()}
                    if (index + 1) % 500 == 0:
                        print(f"  {index + 1}/{len(names)}", flush=True)
        finally:
            writer.close()
        parts = [{"name": path.name, "bytes": path.stat().st_size, "sha256": digest(path)} for path in writer.paths]
        manifest["groups"][group] = {"files": files, "parts": parts}
        print(f"  {sum(p['bytes'] for p in parts) / 1e9:.2f} GB compressed in {len(parts)} part(s)", flush=True)
    MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Manifest written: {MANIFEST}", flush=True)


def download(url, path, entry):
    if valid_file(path, entry):
        print(f"Cached: {path.name}", flush=True)
        return
    temporary = path.with_suffix(path.suffix + ".partial")
    if valid_file(temporary, entry):
        temporary.replace(path)
        return
    if temporary.exists() and temporary.stat().st_size >= entry["bytes"]:
        temporary.unlink()
    for attempt in range(3):
        try:
            start = temporary.stat().st_size if temporary.exists() else 0
            headers = {"User-Agent": "ANTROUTE-team-setup"}
            if start:
                headers["Range"] = f"bytes={start}-"
            request = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(request, timeout=120) as response:
                append = start > 0 and response.status == 206
                if append and not response.headers.get("Content-Range", "").startswith(f"bytes {start}-"):
                    raise ValueError("Unexpected download range")
                with temporary.open("ab" if append else "wb") as stream:
                    shutil.copyfileobj(response, stream, 1024 * 1024)
            if not valid_file(temporary, entry):
                temporary.unlink(missing_ok=True)
                raise ValueError(f"Checksum mismatch: {path.name}")
            temporary.replace(path)
            return
        except (OSError, ValueError) as error:
            if attempt == 2:
                raise RuntimeError(f"Download failed: {path.name}. Rerun setup to retry. {error}") from None
            print(f"Retrying {path.name}: {type(error).__name__}", flush=True)
            time.sleep(2)


def install(root, manifest, live_only=False, offline=False):
    # A bundle belongs to a specific set of calibration/configuration inputs.
    for name, entry in manifest["repository_files"].items():
        if not valid_file(safe_path(root, name), entry):
            raise ValueError(f"Repository file differs from the data release: {name}. Use the matching branch/tag.")
    cache = root / ".antroute/cache" / manifest["tag"]
    cache.mkdir(parents=True, exist_ok=True)
    for group, bundle in manifest["groups"].items():
        if live_only and group == "historical":
            continue
        needed = {name for name, entry in bundle["files"].items() if not valid_file(safe_path(root, name), entry)}
        if not needed:
            print(f"Verified {group}: already installed", flush=True)
            continue
        if offline:
            raise ValueError(f"Missing or changed data in {group}: {sorted(needed)[0]}. Run setup with internet first.")
        required = sum(bundle["files"][name]["bytes"] for name in needed) + sum(p["bytes"] for p in bundle["parts"])
        if shutil.disk_usage(root).free < required + 1024 ** 3:
            raise ValueError(f"Need at least {required / 1e9 + 1.1:.1f} GB free to install {group}")
        parts = []
        for part in bundle["parts"]:
            path = safe_path(cache, part["name"])
            url = f"https://github.com/{manifest['repository']}/releases/download/{manifest['tag']}/{part['name']}"
            print(f"Downloading {part['name']} ({part['bytes'] / 1e6:.0f} MB)", flush=True)
            download(url, path, part)
            parts.append(path)
        with PartReader(parts) as reader, zipfile.ZipFile(reader) as archive:
            entries = archive.infolist()
            if len(entries) != len(bundle["files"]) or {item.filename for item in entries} != set(bundle["files"]):
                raise ValueError("Archive members do not match the manifest")
            for item in entries:
                if item.filename not in needed:
                    continue
                target = safe_path(root, item.filename)
                if item.file_size != bundle["files"][item.filename]["bytes"]:
                    raise ValueError("Archive size differs from manifest")
                target.parent.mkdir(parents=True, exist_ok=True)
                temporary = target.with_name(target.name + ".installing")
                value = hashlib.sha256()
                extracted, reported = 0, 0
                if item.file_size >= 1024 ** 3:
                    print(f"Extracting {target.name} ({item.file_size / 1e9:.1f} GB)...", flush=True)
                with archive.open(item) as source, temporary.open("wb") as output:
                    for block in iter(lambda: source.read(4 * 1024 * 1024), b""):
                        output.write(block)
                        value.update(block)
                        extracted += len(block)
                        if extracted - reported >= 1024 ** 3:
                            reported = extracted
                            print(f"  {extracted / 1e9:.1f}/{item.file_size / 1e9:.1f} GB extracted", flush=True)
                if value.hexdigest() != bundle["files"][item.filename]["sha256"]:
                    temporary.unlink(missing_ok=True)
                    raise ValueError(f"Extracted checksum mismatch: {item.filename}")
                temporary.replace(target)
        print(f"Installed and verified {group}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("pack", "install", "verify"))
    parser.add_argument("--tag", default="team-data-2026-12-02")
    parser.add_argument("--output", type=Path, default=ROOT / ".antroute/release")
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--group", action="append", choices=("networks", "captures", "historical"),
                        help="Maintainers: repack only this group using the existing manifest")
    parser.add_argument("--live-only", action="store_true", help="Skip the 16 GB historical traffic table")
    args = parser.parse_args()
    try:
        if args.command == "pack":
            pack(args.tag, args.output, args.group)
        else:
            manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
            install(args.root.resolve(), manifest, args.live_only, args.command == "verify")
    except (OSError, ValueError, RuntimeError, zipfile.BadZipFile) as error:
        print(f"Data setup failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
