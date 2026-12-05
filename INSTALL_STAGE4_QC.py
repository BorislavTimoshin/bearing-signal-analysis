"""Additive update: dry-run by default; never replaces a different local file."""

import argparse
import hashlib
import json
from pathlib import Path


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def inside(base, relative):
    path = (base / relative).resolve()
    if base.resolve() not in path.parents:
        raise ValueError(f"Unsafe update path: {relative}")
    return path


def install(package, target, apply=False):
    package, target = Path(package).resolve(), Path(target).resolve()
    manifest = json.loads((package / "STAGE4_QC_UPDATE_MANIFEST.json").read_text(encoding="utf-8"))
    conflicts, pending = [], []
    for name, expected in manifest["baseline"].items():
        local = inside(target, name)
        if not local.is_file() or digest(local) != expected:
            conflicts.append(f"baseline changed/missing: {name}")
    for name, expected in manifest["files"].items():
        original, local = inside(package, name), inside(target, name)
        if not original.is_file() or digest(original) != expected:
            conflicts.append(f"update checksum mismatch: {name}")
        if local.exists():
            if not local.is_file() or digest(local) != expected:
                conflicts.append(f"local change: {name}")
        else:
            pending.append((original, local))
    if conflicts:
        raise ValueError("Update conflict; nothing copied:\n" + "\n".join(conflicts))
    print(f"Preflight OK; new files: {len(pending)}; apply={apply}")
    if apply:
        # Exclusive creation also protects against a file appearing after preflight.
        created = []
        try:
            for original, local in pending:
                local.parent.mkdir(parents=True, exist_ok=True)
                with local.open("xb") as stream:
                    created.append(local)
                    stream.write(original.read_bytes())
        except Exception:
            for local in created:
                local.unlink()
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", required=True, type=Path)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    try:
        install(Path(__file__).resolve().parent, args.project, args.apply)
    except (ValueError, OSError) as exc:
        parser.exit(2, str(exc) + "\n")


if __name__ == "__main__":
    main()
