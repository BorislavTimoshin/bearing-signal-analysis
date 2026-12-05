"""Stage IV-B acquisition. No resampling, normalization or model fitting."""

import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import urllib.request


COHORT = tuple([f"K00{i}" for i in range(1, 7)] +
               ["KA04", "KA15", "KA16", "KA22", "KA30"])
MODE = "N15_M07_F10"
SOURCE = "https://groups.uni-paderborn.de/kat/BearingDataCenter/"
RECORD = re.compile(r"(N\d+_M\d+_F\d+)_(K[A-Z0-9]+)_(\d+)\.mat$")


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                    allow_nan=False) + "\n", encoding="utf-8")


def config(path):
    obj = json.loads(Path(path).read_text(encoding="utf-8"))
    if obj["bearing_ids"] != list(COHORT) or obj["mode"] != MODE:
        raise ValueError("Only the approved 11-bearing cohort and mode are supported")
    if obj["source_url"] != SOURCE or obj["expected_repeats"] != 20:
        raise ValueError("Unexpected acquisition source or repeat count")
    return obj


def data_root(value=None):
    value = value or os.environ.get("COS1_DATA_ROOT")
    if not value:
        raise ValueError("Set --data-root or COS1_DATA_ROOT to an external directory")
    root = Path(value).expanduser().resolve()
    project = Path(__file__).resolve().parents[2]
    if root == project or project in root.parents:
        raise ValueError("Data storage must be outside the COS1 project")
    root.mkdir(parents=True, exist_ok=True)
    return root


def download(root, bearing, timeout=45, opener=None):
    """Atomic download; existing files are never silently replaced.

    Local hashes establish byte identity, not independent author authentication.
    A failed transfer is retained as .part and is restarted explicitly next time.
    """
    if bearing not in COHORT:
        raise ValueError("Unapproved bearing")
    opener = opener or urllib.request.urlopen
    folder = Path(root) / "archives"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{bearing}.rar"
    meta = path.with_suffix(".source.json")
    if path.exists():
        if not meta.exists():
            raise ValueError(f"Unregistered archive {path}; use register first")
        saved = json.loads(meta.read_text(encoding="utf-8"))
        if sha256(path) != saved["sha256"]:
            raise ValueError(f"Archive changed: {path}")
        return dict(saved, status="cached_hash_verified")
    request = urllib.request.Request(SOURCE + path.name,
                                     headers={"User-Agent": "COS1-QC/1.0"})
    partial = path.with_suffix(".rar.part")
    with opener(request, timeout=timeout) as response:
        if response.status != 200:
            raise ValueError(f"Expected complete HTTP 200, got {response.status}")
        if response.geturl() != SOURCE + path.name:
            raise ValueError("Unexpected redirect; verify the official source manually")
        length = response.headers.get("Content-Length")
        total = 0
        with partial.open("wb") as stream:
            while chunk := response.read(1024 * 1024):
                total += len(chunk)
                if total > 2 * 1024**3:
                    raise ValueError("Archive exceeds 2 GiB safety limit")
                stream.write(chunk)
        if length and total != int(length):
            raise ValueError("Incomplete HTTP transfer")
        with partial.open("rb") as stream:
            if not stream.read(8).startswith((b"Rar!\x1a\x07\x00", b"Rar!\x1a\x07\x01\x00")):
                raise ValueError("Response is not a RAR archive")
        details = {"bearing_id": bearing, "url": SOURCE + path.name,
                   "bytes": total, "sha256": sha256(partial),
                   "etag": response.headers.get("ETag"),
                   "last_modified": response.headers.get("Last-Modified"),
                   "provenance": "official_http_download", "status": "downloaded"}
    from datetime import datetime, timezone
    details["retrieved_utc"] = datetime.now(timezone.utc).isoformat()
    partial.replace(path)
    write_json(meta, details)
    return details


def register(root, bearing):
    """Register a manually downloaded archive, without claiming HTTP provenance."""
    if bearing not in COHORT:
        raise ValueError("Unapproved bearing")
    path = Path(root) / "archives" / f"{bearing}.rar"
    with path.open("rb") as stream:
        if not stream.read(8).startswith(b"Rar!\x1a\x07"):
            raise ValueError("Not a RAR archive")
    meta = path.with_suffix(".source.json")
    if meta.exists():
        return download(root, bearing)
    row = {"bearing_id": bearing, "url": SOURCE + path.name,
           "sha256": sha256(path), "bytes": path.stat().st_size,
           "provenance": "user_supplied_origin_not_independently_verified",
           "status": "registered_local"}
    write_json(meta, row)
    return row


def safe_member(name):
    path = PurePosixPath(name.replace("\\", "/"))
    if path.is_absolute() or ".." in path.parts or any(":" in x for x in path.parts):
        raise ValueError(f"Unsafe archive member: {name}")
    return path


def selected_member(name, bearing):
    path = safe_member(name)
    match = RECORD.fullmatch(path.name)
    if match:
        mode, bid, repeat = match.groups()
        return mode == MODE and bid == bearing and 1 <= int(repeat) <= 20
    return path.suffix.lower() in {".pdf", ".txt", ".csv", ".xls", ".xlsx"}


def extract(root, bearing):
    """Read one RAR; extract only target MATs and small documentation.

    rarfile + UnRAR must be installed. Archive listing is saved for auditing;
    other modes remain compressed. No archive-wide extractall is used.
    """
    import rarfile
    root = Path(root)
    archive = root / "archives" / f"{bearing}.rar"
    if not archive.exists() or not archive.with_suffix(".source.json").exists():
        raise ValueError("Fetch or register the archive before extraction; extraction does not download")
    registration = download(root, bearing)  # verifies the cached hash
    destination = root / "raw" / bearing
    destination.mkdir(parents=True, exist_ok=True)
    manifest = destination / "extraction.json"
    if manifest.exists():
        saved = json.loads(manifest.read_text(encoding="utf-8"))
        if saved["archive_sha256"] != registration["sha256"]:
            raise ValueError("Archive differs from previous extraction")
        for row in saved["extracted"]:
            if sha256(destination / row["relative_path"]) != row["sha256"]:
                raise ValueError("Previously extracted file changed")
        return saved
    listing, extracted = [], []
    with rarfile.RarFile(archive, errors="strict", crc_check=True) as rar:
        total = 0
        for info in rar.infolist():
            relative = safe_member(info.filename)
            chosen = not info.isdir() and selected_member(info.filename, bearing)
            listing.append({"member": info.filename, "size": info.file_size,
                            "selected": chosen})
            if not chosen:
                continue
            if info.is_symlink() or getattr(info, "file_redir", None):
                raise ValueError("Archive links are not accepted")
            total += info.file_size
            limit = 128 * 1024**2 if relative.suffix.lower() == ".mat" else 32 * 1024**2
            if info.file_size > limit or total > 2 * 1024**3:
                raise ValueError("Unexpected extracted size")
            target = destination.joinpath(*relative.parts)
            if target.is_symlink() or destination.resolve() not in target.resolve().parents:
                raise ValueError("Extraction path escapes destination")
            target.parent.mkdir(parents=True, exist_ok=True)
            part = target.with_name(target.name + ".part")
            with rar.open(info) as source, part.open("wb") as output:
                shutil.copyfileobj(source, output)
            if part.stat().st_size != info.file_size:
                raise ValueError("Extracted size mismatch")
            if target.exists() and sha256(target) != sha256(part):
                part.unlink()
                raise ValueError(f"Refusing to overwrite changed file: {target}")
            part.replace(target)
            extracted.append({"relative_path": relative.as_posix(),
                              "sha256": sha256(target), "bytes": info.file_size})
    result = {"bearing_id": bearing, "archive_sha256": registration["sha256"],
              "listing": listing, "extracted": extracted}
    write_json(manifest, result)
    return result
