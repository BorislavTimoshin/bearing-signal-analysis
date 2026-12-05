"""Run with python -m cos1.stage4_qc. No old pipeline side effects."""

import argparse
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path
import platform

from . import paderborn_io as io
from .paderborn_qc import inventory


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["plan", "fetch", "register", "extract", "qc"])
    parser.add_argument("--config", type=Path, default=Path(__file__).resolve().parents[2] /
                        "configs/stage4/paderborn_qc.json")
    parser.add_argument("--data-root")
    parser.add_argument("--bearing", choices=io.COHORT)
    parser.add_argument("--timeout", type=float, default=45)
    parser.add_argument("--run-id")
    args = parser.parse_args(argv)
    cfg, root = io.config(args.config), io.data_root(args.data_root)
    ids = [args.bearing] if args.bearing else list(io.COHORT)
    if args.action == "plan":
        print(json.dumps({"data_root": str(root), "bearing_ids": ids, "mode": io.MODE,
                          "archives_include_other_modes": True,
                          "extraction_restricted_to_selected_mode": True}, indent=2))
        return 0
    run_id = args.run_id or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    if not run_id or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for c in run_id):
        parser.error("run-id must contain only letters, numbers, underscores or hyphens")
    folder = root / "runs" / run_id
    if folder.exists():
        parser.error("Run already exists; previous results will not be overwritten")
    if args.action == "qc":
        result = inventory(root, cfg, folder)
        code = 0 if result["signal_checks_pass"] == 220 else 2
    else:
        folder.mkdir(parents=True)
        rows = []
        for bearing in ids:
            try:
                if args.action == "fetch":
                    row = io.download(root, bearing, timeout=args.timeout)
                elif args.action == "register":
                    row = io.register(root, bearing)
                else:
                    extracted = io.extract(root, bearing)
                    row = {"status": "extracted", "files": len(extracted["extracted"])}
                rows.append(dict(row, bearing_id=bearing))
            except Exception as exc:
                rows.append({"bearing_id": bearing, "status": "error",
                             "url": io.SOURCE + bearing + ".rar",
                             "error": f"{type(exc).__name__}: {exc}"})
        result = {"action": args.action, "results": rows}
        io.write_json(folder / "acquisition.json", result)
        code = 2 if any(r["status"] == "error" for r in rows) else 0
    versions = {}
    for name in ("numpy", "scipy", "rarfile"):
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            versions[name] = "not_installed"
    io.write_json(folder / "run.json", {"created_utc": datetime.now(timezone.utc).isoformat(),
                  "action": args.action, "config_sha256": io.sha256(args.config),
                  "python": platform.python_version(), "platform": platform.platform(),
                  "dependencies": versions,
                  "code_sha256": {p.name: io.sha256(p) for p in
                                  Path(__file__).parent.glob("*qc.py")},
                  "io_code_sha256": io.sha256(Path(io.__file__))})
    print(folder)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
