#!/usr/bin/env python3
"""Apply, verify, or roll back the pair_split SGLang source patch.

This tool uses only the Python standard library. It does not import SGLang,
PyTorch, CUDA, or any module from the target runtime.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import sys
import tempfile
from typing import Any


class InstallError(RuntimeError):
    """An install precondition or integrity check failed."""


_COMPONENT_SLUGS = {
    "pair_split": "pair-split",
    "compact_mamba": "compact-mamba",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_json(value: Any) -> bytes:
    return (json.dumps(value, sort_keys=True, indent=2) + "\n").encode()


def _safe_relative(raw: Any) -> PurePosixPath:
    if not isinstance(raw, str) or not raw or "\\" in raw:
        raise InstallError(f"Invalid relative path: {raw!r}")
    rel = PurePosixPath(raw)
    if rel.is_absolute() or rel.as_posix() != raw or any(part in ("", ".", "..") for part in rel.parts):
        raise InstallError(f"Unsafe relative path: {raw!r}")
    if len(rel.parts) < 2:
        raise InstallError(f"Runtime path must include a package directory: {raw!r}")
    return rel


def load_manifest(
    path: Path, *, expected_component: str | None = None
) -> tuple[dict[str, Any], bytes]:
    try:
        raw = path.read_bytes()
        manifest = json.loads(raw)
    except (OSError, json.JSONDecodeError) as exc:
        raise InstallError(f"Cannot read patch manifest {path}: {exc}") from exc
    if (
        not isinstance(manifest, dict)
        or manifest.get("schema_version") != 1
        or manifest.get("component") not in _COMPONENT_SLUGS
        or (expected_component is not None and manifest.get("component") != expected_component)
    ):
        raise InstallError("Unsupported patch manifest")
    rows = manifest.get("files")
    if not isinstance(rows, list) or not rows:
        raise InstallError("Patch manifest has no files")
    seen: set[str] = set()
    for row in rows:
        if not isinstance(row, dict):
            raise InstallError("Invalid patch manifest row")
        rel = _safe_relative(row.get("path"))
        if rel.as_posix() in seen:
            raise InstallError(f"Repeated patch path: {rel}")
        seen.add(rel.as_posix())
        before = row.get("before_sha256")
        after = row.get("after_sha256")
        if before is not None and (not isinstance(before, str) or len(before) != 64 or any(c not in "0123456789abcdef" for c in before)):
            raise InstallError(f"Invalid before hash for {rel}")
        if not isinstance(after, str) or len(after) != 64 or any(c not in "0123456789abcdef" for c in after):
            raise InstallError(f"Invalid after hash for {rel}")
        if before == after:
            raise InstallError(f"No-op patch entry: {rel}")
    dependencies = manifest.get("dependencies", [])
    if not isinstance(dependencies, list):
        raise InstallError("Patch manifest dependencies must be a list")
    dependency_paths: set[str] = set()
    for row in dependencies:
        if not isinstance(row, dict):
            raise InstallError("Invalid dependency manifest row")
        rel = _safe_relative(row.get("path"))
        if rel.as_posix() in dependency_paths or rel.as_posix() in seen:
            raise InstallError(f"Repeated patch or dependency path: {rel}")
        dependency_paths.add(rel.as_posix())
        expected = row.get("sha256")
        if not isinstance(expected, str) or len(expected) != 64 or any(c not in "0123456789abcdef" for c in expected):
            raise InstallError(f"Invalid dependency hash for {rel}")
    return manifest, raw


def _target(runtime_root: Path, rel: PurePosixPath, *, must_exist: bool = False) -> Path:
    target = runtime_root.joinpath(*rel.parts)
    # Reject symlinks in every existing component. This prevents writes through
    # a package link to a location outside the requested runtime tree.
    cursor = runtime_root
    for part in rel.parts:
        cursor = cursor / part
        if cursor.is_symlink():
            raise InstallError(f"Runtime path contains a symlink: {cursor}")
    try:
        target.resolve(strict=must_exist).relative_to(runtime_root.resolve())
    except (ValueError, FileNotFoundError) as exc:
        raise InstallError(f"Runtime path escapes the selected root: {target}") from exc
    if must_exist and not target.is_file():
        raise InstallError(f"Runtime file is missing: {target}")
    return target


def _state_paths(
    state_dir: Path, component: str = "pair_split"
) -> tuple[Path, Path, Path]:
    try:
        slug = _COMPONENT_SLUGS[component]
    except KeyError as exc:
        raise InstallError(f"Unsupported install component: {component}") from exc
    root = state_dir.resolve()
    receipt = root / f"{slug}-install-receipt.json"
    backup_root = root / "backups"
    return root, receipt, backup_root


def _ensure_state_outside_runtime(state_root: Path, runtime_root: Path) -> None:
    try:
        state_root.relative_to(runtime_root.resolve())
    except ValueError:
        return
    raise InstallError("State directory must be outside the runtime tree")


def _atomic_write(path: Path, data: bytes, mode: int | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temp = Path(temp_name)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        if mode is not None:
            os.chmod(temp, mode)
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def _receipt_is_valid(
    receipt_path: Path,
    manifest_sha: str,
    rows: list[dict[str, Any]],
    component: str = "pair_split",
) -> dict[str, Any] | None:
    try:
        receipt = json.loads(receipt_path.read_bytes())
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(receipt, dict):
        return None
    expected = [(row["path"], row["before_sha256"], row["after_sha256"]) for row in rows]
    actual_rows = receipt.get("files")
    if (receipt.get("schema_version") != 1 or receipt.get("component") != component
            or receipt.get("manifest_sha256") != manifest_sha or not isinstance(actual_rows, list)):
        return None
    try:
        actual = [(row["path"], row["before_sha256"], row["after_sha256"]) for row in actual_rows]
    except (TypeError, KeyError):
        return None
    return receipt if actual == expected else None


def _manifest_rows(manifest: dict[str, Any]) -> list[dict[str, Any]]:
    return manifest["files"]


def _verify_dependencies(runtime_root: Path, manifest: dict[str, Any]) -> None:
    for row in manifest.get("dependencies", []):
        rel = _safe_relative(row["path"])
        target = _target(runtime_root, rel, must_exist=True)
        actual = sha256_file(target)
        if actual != row["sha256"]:
            raise InstallError(f"Runtime dependency hash mismatch at {target}: expected {row['sha256']}, got {actual}")


def _patch_file(patch_root: Path, rel: PurePosixPath, after_sha: str) -> Path:
    source = patch_root / "files" / Path(*rel.parts)
    cursor = patch_root.resolve()
    for part in ("files", *rel.parts):
        cursor = cursor / part
        if cursor.is_symlink():
            raise InstallError(f"Patch payload contains a symlink: {cursor}")
    try:
        source.resolve(strict=True).relative_to(patch_root.resolve())
    except (ValueError, FileNotFoundError) as exc:
        raise InstallError(f"Patch payload escapes its root or is missing: {source}") from exc
    if not source.is_file():
        raise InstallError(f"Patch payload is missing or unsafe: {source}")
    actual = sha256_file(source)
    if actual != after_sha:
        raise InstallError(f"Patch payload hash differs for {rel}: expected {after_sha}, got {actual}")
    return source


def preflight_apply(
    runtime_root: Path,
    state_dir: Path,
    patch_root: Path,
    manifest_path: Path,
    *,
    projected: dict[str, tuple[str | None, str]] | None = None,
    finalized: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Check an apply without creating state or changing the runtime.

    ``projected`` maps paths changed by an earlier ordered component to its
    (current-base, projected-after) hashes. It lets a later component validate
    its exact before hash while the runtime still has the earlier component's
    base bytes.
    """
    runtime_root = runtime_root.resolve(strict=True)
    if not runtime_root.is_dir():
        raise InstallError(f"Runtime root is not a directory: {runtime_root}")
    manifest, raw_manifest = load_manifest(manifest_path)
    component = manifest["component"]
    state_root, receipt_path, backup_root = _state_paths(state_dir, component)
    _ensure_state_outside_runtime(state_root, runtime_root)
    rows = _manifest_rows(manifest)
    _verify_dependencies(runtime_root, manifest)
    manifest_sha = hashlib.sha256(raw_manifest).hexdigest()

    # Validate every payload and runtime precondition before making any change.
    states: list[str] = []
    for row in rows:
        rel = _safe_relative(row["path"])
        _patch_file(patch_root, rel, row["after_sha256"])
        target = _target(runtime_root, rel)
        if row["before_sha256"] is None:
            if target.exists():
                if target.is_file() and sha256_file(target) == row["after_sha256"]:
                    states.append("after")
                    continue
                if (
                    target.is_file()
                    and (finalized or {}).get(rel.as_posix()) == sha256_file(target)
                ):
                    states.append("after")
                    continue
                projected_row = (projected or {}).get(rel.as_posix())
                if (
                    projected_row is not None
                    and projected_row[0] is None
                    and sha256_file(target) == projected_row[1]
                    and projected_row[1] == row["before_sha256"]
                ):
                    states.append("before")
                    continue
                raise InstallError(f"New-file path already exists with unexpected content: {target}")
            states.append("before")
            continue
        projected_row = (projected or {}).get(rel.as_posix())
        if not target.is_file():
            if (
                projected_row is not None
                and projected_row[0] is None
                and projected_row[1] == row["before_sha256"]
            ):
                states.append("before")
                continue
            raise InstallError(f"Base runtime file is missing: {target}")
        current_sha = sha256_file(target)
        if current_sha == row["before_sha256"]:
            states.append("before")
        elif current_sha == row["after_sha256"]:
            states.append("after")
        elif (finalized or {}).get(rel.as_posix()) == current_sha:
            states.append("after")
        elif (
            projected_row is not None
            and current_sha == projected_row[0]
            and projected_row[1] == row["before_sha256"]
        ):
            states.append("before")
        else:
            raise InstallError(f"Runtime drift at {target}: got {current_sha}")

    receipt = _receipt_is_valid(receipt_path, manifest_sha, rows, component)
    if all(state == "after" for state in states):
        if receipt is None:
            raise InstallError(f"Runtime is patched but the matching {component} backup receipt is missing or invalid")
        return {
            "manifest": manifest,
            "manifest_raw": raw_manifest,
            "manifest_sha256": manifest_sha,
            "rows": rows,
            "states": states,
            "already_applied": True,
        }
    if any(state == "after" for state in states):
        raise InstallError(f"Runtime has a partial {component} patch; restore it or inspect it before applying")
    if receipt_path.exists():
        if receipt is None:
            raise InstallError("An invalid or unrelated install receipt already exists")
        raise InstallError("A valid prior install receipt exists while runtime files are at base hashes; roll back first")

    return {
        "manifest": manifest,
        "manifest_raw": raw_manifest,
        "manifest_sha256": manifest_sha,
        "rows": rows,
        "states": states,
        "already_applied": False,
    }


def apply(runtime_root: Path, state_dir: Path, patch_root: Path, manifest_path: Path) -> None:
    runtime_root = runtime_root.resolve(strict=True)
    plan = preflight_apply(runtime_root, state_dir, patch_root, manifest_path)
    manifest = plan["manifest"]
    component = manifest["component"]
    rows = plan["rows"]
    if plan["already_applied"]:
        print(f"{component} patch is already applied")
        return
    state_root, receipt_path, backup_root = _state_paths(state_dir, component)
    state_root.mkdir(parents=True, exist_ok=True)
    manifest_sha = plan["manifest_sha256"]

    # Save and hash-check all baselines before the first runtime mutation.
    try:
        for row in rows:
            before = row["before_sha256"]
            if before is None:
                continue
            rel = _safe_relative(row["path"])
            source = _target(runtime_root, rel, must_exist=True)
            if sha256_file(source) != before:
                raise InstallError(f"Runtime changed while preparing backup: {source}")
            backup = backup_root / Path(*rel.parts)
            if backup.exists():
                raise InstallError(f"Backup already exists without a valid receipt: {backup}")
            backup.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, backup)
            if sha256_file(backup) != before:
                raise InstallError(f"Backup verification failed: {backup}")
            os.chmod(backup, 0o600)
    except BaseException:
        shutil.rmtree(backup_root, ignore_errors=True)
        raise

    receipt_data = {
        "schema_version": 1,
        "component": component,
        "manifest_sha256": manifest_sha,
        "status": "applied",
        "files": [{"path": row["path"], "before_sha256": row["before_sha256"], "after_sha256": row["after_sha256"]} for row in rows],
    }
    _atomic_write(receipt_path, canonical_json(receipt_data), 0o600)

    # Atomic replace each file. If one operation fails, restore all files that
    # this process already replaced, then remove its receipt and backup set.
    changed: list[tuple[dict[str, Any], Path]] = []
    try:
        for row in rows:
            rel = _safe_relative(row["path"])
            target = _target(runtime_root, rel)
            payload = _patch_file(patch_root, rel, row["after_sha256"])
            mode = target.stat().st_mode & 0o777 if target.exists() else 0o644
            data = payload.read_bytes()
            _atomic_write(target, data, mode)
            changed.append((row, target))
        for row, target in changed:
            if sha256_file(target) != row["after_sha256"]:
                raise InstallError(f"Post-write verification failed: {target}")
    except BaseException:
        for row, target in reversed(changed):
            before = row["before_sha256"]
            if before is None:
                target.unlink(missing_ok=True)
            else:
                backup = backup_root / Path(*_safe_relative(row["path"]).parts)
                _atomic_write(target, backup.read_bytes(), target.stat().st_mode & 0o777)
        receipt_path.unlink(missing_ok=True)
        shutil.rmtree(backup_root, ignore_errors=True)
        raise
    print(f"applied {component} patch to {len(rows)} files")


def verify(runtime_root: Path, manifest_path: Path) -> None:
    runtime_root = runtime_root.resolve(strict=True)
    manifest, raw = load_manifest(manifest_path)
    _verify_dependencies(runtime_root, manifest)
    manifest_sha = hashlib.sha256(raw).hexdigest()
    for row in _manifest_rows(manifest):
        rel = _safe_relative(row["path"])
        target = _target(runtime_root, rel, must_exist=True)
        actual = sha256_file(target)
        if actual != row["after_sha256"]:
            raise InstallError(f"Patched hash mismatch at {target}: expected {row['after_sha256']}, got {actual}")
    print(f"verified {len(manifest['files'])} {manifest['component']} files; manifest sha256 {manifest_sha}")


def verify_applied(
    runtime_root: Path,
    state_dir: Path,
    patch_root: Path,
    manifest_path: Path,
    *,
    finalized: dict[str, str] | None = None,
) -> None:
    """Verify an applied component receipt and final hashes.

    ``finalized`` permits a later ordered component's after hash for paths that
    this component owns. The component receipt and baseline backups remain
    required, so this cannot bless an unrelated runtime edit.
    """
    runtime_root = runtime_root.resolve(strict=True)
    manifest, raw = load_manifest(manifest_path)
    component = manifest["component"]
    rows = _manifest_rows(manifest)
    _verify_dependencies(runtime_root, manifest)
    manifest_sha = hashlib.sha256(raw).hexdigest()
    _, receipt_path, backup_root = _state_paths(state_dir, component)
    if _receipt_is_valid(receipt_path, manifest_sha, rows, component) is None:
        raise InstallError(f"Cannot verify {component} without its matching receipt")
    for row in rows:
        rel = _safe_relative(row["path"])
        target = _target(runtime_root, rel, must_exist=True)
        expected = (finalized or {}).get(rel.as_posix(), row["after_sha256"])
        actual = sha256_file(target)
        if actual != expected:
            raise InstallError(
                f"Final composed hash mismatch at {target}: expected {expected}, got {actual}"
            )
        before = row["before_sha256"]
        if before is not None:
            backup = backup_root / Path(*rel.parts)
            if not backup.is_file() or sha256_file(backup) != before:
                raise InstallError(f"Baseline backup is missing or changed: {backup}")
        _patch_file(Path(patch_root), rel, row["after_sha256"])
    print(f"verified {len(rows)} applied {component} files and receipt")


def preflight_rollback(
    runtime_root: Path,
    state_dir: Path,
    manifest_path: Path,
    *,
    composed_after: dict[str, str] | None = None,
) -> dict[str, Any]:
    runtime_root = runtime_root.resolve(strict=True)
    manifest, raw = load_manifest(manifest_path)
    component = manifest["component"]
    state_root, receipt_path, backup_root = _state_paths(state_dir, component)
    _ensure_state_outside_runtime(state_root, runtime_root)
    rows = _manifest_rows(manifest)
    _verify_dependencies(runtime_root, manifest)
    manifest_sha = hashlib.sha256(raw).hexdigest()
    receipt = _receipt_is_valid(receipt_path, manifest_sha, rows, component)
    if receipt is None:
        raise InstallError("Cannot roll back without a valid matching receipt")

    # Check every current file and every backup before changing the runtime.
    # A valid receipt can also recover a process interrupted between atomic
    # replacements, where each path is still at either its base or patch hash.
    current_states: dict[str, str] = {}
    for row in rows:
        rel = _safe_relative(row["path"])
        target = _target(runtime_root, rel)
        before = row["before_sha256"]
        if before is None:
            if not target.exists():
                current_states[row["path"]] = "before"
            elif target.is_file() and sha256_file(target) == row["after_sha256"]:
                current_states[row["path"]] = "after"
            elif (
                target.is_file()
                and (composed_after or {}).get(row["path"]) == sha256_file(target)
            ):
                current_states[row["path"]] = "after"
            else:
                raise InstallError(f"Cannot roll back changed added file: {target}")
        else:
            if not target.is_file():
                raise InstallError(f"Cannot roll back missing patched file: {target}")
            actual = sha256_file(target)
            if actual == row["after_sha256"]:
                current_states[row["path"]] = "after"
            elif (composed_after or {}).get(row["path"]) == actual:
                current_states[row["path"]] = "after"
            elif actual == before:
                current_states[row["path"]] = "before"
            else:
                raise InstallError(f"Cannot roll back changed patched file: {target}")
            backup = backup_root / Path(*rel.parts)
            if not backup.is_file() or sha256_file(backup) != before:
                raise InstallError(f"Baseline backup is missing or changed: {backup}")

    return {
        "manifest": manifest,
        "rows": rows,
        "receipt_path": receipt_path,
        "backup_root": backup_root,
        "current_states": current_states,
    }


def cleanup_state(state_dir: Path, component: str) -> None:
    _, receipt_path, backup_root = _state_paths(state_dir, component)
    receipt_path.unlink(missing_ok=True)
    shutil.rmtree(backup_root, ignore_errors=True)


def rollback(
    runtime_root: Path,
    state_dir: Path,
    manifest_path: Path,
    *,
    cleanup: bool = True,
    composed_after: dict[str, str] | None = None,
) -> None:
    runtime_root = runtime_root.resolve(strict=True)
    plan = preflight_rollback(
        runtime_root, state_dir, manifest_path, composed_after=composed_after
    )
    manifest = plan["manifest"]
    component = manifest["component"]
    rows = plan["rows"]
    backup_root = plan["backup_root"]
    current_states = plan["current_states"]

    for row in reversed(rows):
        rel = _safe_relative(row["path"])
        target = _target(runtime_root, rel)
        before = row["before_sha256"]
        if before is None:
            if current_states[row["path"]] == "after":
                target.unlink()
                _remove_empty_parents(target.parent, runtime_root)
        else:
            if current_states[row["path"]] == "after":
                backup = backup_root / Path(*rel.parts)
                mode = target.stat().st_mode & 0o777
                _atomic_write(target, backup.read_bytes(), mode)
                if sha256_file(target) != before:
                    raise InstallError(f"Restored file hash differs: {target}")
    if cleanup:
        cleanup_state(state_dir, component)
    print(f"rolled back {component} patch from {len(rows)} files")


def _remove_empty_parents(path: Path, root: Path) -> None:
    root = root.resolve()
    current = path
    while current != root:
        try:
            current.rmdir()
        except OSError:
            break
        current = current.parent


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("apply", "verify", "rollback"))
    parser.add_argument("--runtime-root", type=Path, required=True, help="SGLang site-packages root")
    parser.add_argument("--state-dir", type=Path, help="Backup and receipt directory; required for apply and rollback")
    parser.add_argument("--patch-root", type=Path, default=Path(__file__).resolve().parent / "patch")
    parser.add_argument("--manifest", type=Path, help="Patch manifest path")
    args = parser.parse_args(argv)
    patch_root = args.patch_root.resolve()
    manifest_path = (args.manifest or (patch_root / "manifest.json")).resolve()
    try:
        if args.action == "apply":
            if args.state_dir is None:
                raise InstallError("--state-dir is required for apply")
            apply(args.runtime_root, args.state_dir, patch_root, manifest_path)
        elif args.action == "verify":
            verify(args.runtime_root, manifest_path)
        else:
            if args.state_dir is None:
                raise InstallError("--state-dir is required for rollback")
            rollback(args.runtime_root, args.state_dir, manifest_path)
    except (InstallError, OSError) as exc:
        print(f"pair_split installer: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
