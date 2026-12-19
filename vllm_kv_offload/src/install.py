#!/usr/bin/env python3
"""Apply the three source patches in order. Diagnostics are warnings only.

Default: test the patches in a small temporary source tree. Use --apply to
write to a checkout. A patch conflict leaves that stage for manual merging.
The command does not start, stop, or configure a server.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None


def warn(message):
    print("WARNING: " + message)


def run_git(root, patch, check=False):
    command = ["git", "apply", "--whitespace=nowarn"]
    if check:
        command.append("--check")
    command.append(str(patch))
    return subprocess.run(command, cwd=root, text=True, capture_output=True)


def apply_stages(root):
    root = Path(root).resolve()
    meta = json.loads((HERE / "source_map.json").read_text())
    targets = {r["path"] for stage in meta["stages"] for r in stage["files"]}
    if all(digest(root / rel) == meta["final_files"][rel]["sha256"] for rel in targets):
        return {"status": "already_installed", "stages": [], "warnings": []}
    report = {"status": "reported", "stages": [], "warnings": []}
    for rel, row in meta["base_files"].items():
        if digest(root / rel) != row["sha256"]:
            message = "Base source differs: " + rel + ". Review the source diff."
            warn(message)
            report["warnings"].append(message)
    for stage in meta["stages"]:
        patch = HERE / stage["patch"]
        try:
            already = all(digest(root / row["path"]) == row["after_sha256"]
                          for row in stage["files"])
            if already:
                report["stages"].append({"name": stage["name"], "status": "already_installed"})
                continue
            check = run_git(root, patch, check=True)
            if check.returncode:
                message = stage["name"] + ": patch needs a manual merge. " + check.stderr.strip()
                warn(message)
                report["warnings"].append(message)
                report["stages"].append({"name": stage["name"], "status": "manual_merge"})
                continue
            applied = run_git(root, patch)
            status = "applied" if applied.returncode == 0 else "manual_merge"
            report["stages"].append({"name": stage["name"], "status": status})
            if applied.returncode:
                message = stage["name"] + ": " + applied.stderr.strip()
                warn(message)
                report["warnings"].append(message)
        except OSError as error:
            message = stage["name"] + ": " + str(error)
            warn(message)
            report["warnings"].append(message)
            report["stages"].append({"name": stage["name"], "status": "manual_merge"})
    differences = [rel for rel, row in meta["final_files"].items()
                   if digest(root / rel) != row["sha256"]]
    report["reference_differences"] = differences
    report["status"] = "reference_match" if not differences else "review_needed"
    if differences:
        warn("Final source differs from the reference. Review the report before GPU validation.")
    return report


def install(root, apply=False):
    root = Path(root).expanduser().resolve()
    if apply:
        return apply_stages(root)
    meta = json.loads((HERE / "source_map.json").read_text())
    names = set(meta["base_files"]) | set(meta["final_files"])
    with tempfile.TemporaryDirectory(prefix="kv-offload-check-") as tmp:
        shadow = Path(tmp)
        for rel in names:
            source = root / rel
            if source.is_file():
                target = shadow / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source, target)
        report = apply_stages(shadow)
        report["mode"] = "temporary_copy_only"
        return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd(), help="Directory that contains vllm/")
    parser.add_argument("--apply", action="store_true", help="Write patches to the checkout")
    parser.add_argument("--report", type=Path, help="Optional JSON report")
    args = parser.parse_args()
    try:
        report = install(args.root, args.apply)
        print(json.dumps(report, indent=2))
        if args.report:
            args.report.write_text(json.dumps(report, indent=2) + "\n")
    except Exception as error:
        warn(type(error).__name__ + ": " + str(error))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
