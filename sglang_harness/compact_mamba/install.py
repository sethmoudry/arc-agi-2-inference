#!/usr/bin/env python3
"""Apply and verify the phase-2 QSA and compact-Mamba SGLang overlays.

This installer uses the Python standard library and the shared, hash-checked
installer backend in ``pair_split/install.py``. It does not import SGLang,
PyTorch, or CUDA.
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import sys
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pair_split import install as backend


class InstallError(RuntimeError):
    """A composition, precondition, or integrity check failed."""


PAIR_PATCH_ROOT = ROOT / "pair_split" / "patch"
PAIR_MANIFEST = PAIR_PATCH_ROOT / "manifest.json"
COMPACT_PATCH_ROOT = Path(__file__).resolve().parent / "patch"
COMPACT_MANIFEST = COMPACT_PATCH_ROOT / "manifest.json"


def _load_pair_manifest(path: Path) -> tuple[dict[str, Any], bytes]:
    try:
        return backend.load_manifest(path, expected_component="pair_split")
    except backend.InstallError as exc:
        raise InstallError(str(exc)) from exc


def _load_compact_manifest(path: Path) -> tuple[dict[str, Any], bytes]:
    try:
        return backend.load_manifest(path, expected_component="compact_mamba")
    except backend.InstallError as exc:
        raise InstallError(str(exc)) from exc


def _validate_composition(
    pair_manifest: dict[str, Any],
    pair_raw: bytes,
    compact_manifest: dict[str, Any],
) -> dict[str, dict[str, Any]]:
    pair_sha = hashlib.sha256(pair_raw).hexdigest()
    composition = compact_manifest.get("composition")
    if not isinstance(composition, dict) or composition.get(
        "pair_split_manifest_sha256"
    ) != pair_sha:
        raise InstallError(
            "Compact-Mamba manifest does not pin the selected pair-split manifest"
        )

    pair_rows = {row["path"]: row for row in pair_manifest["files"]}
    compact_rows = {row["path"]: row for row in compact_manifest["files"]}
    projected: dict[str, tuple[str | None, str]] = {}
    finalized: dict[str, str] = {}
    for path in pair_rows.keys() & compact_rows.keys():
        pair_row = pair_rows[path]
        compact_row = compact_rows[path]
        if compact_row["before_sha256"] != pair_row["after_sha256"]:
            raise InstallError(
                f"Compact-Mamba before hash does not match pair-split output: {path}"
            )
        projected[path] = (
            pair_row["before_sha256"],
            pair_row["after_sha256"],
        )
        finalized[path] = compact_row["after_sha256"]

    compact_dependencies = {
        row["path"]: row["sha256"]
        for row in compact_manifest.get("dependencies", [])
    }
    for path, pair_row in pair_rows.items():
        expected = compact_dependencies.get(path)
        if expected is None:
            continue
        if pair_row["before_sha256"] != expected or pair_row["after_sha256"] != expected:
            raise InstallError(
                f"Compact-Mamba dependency changes in pair-split overlay: {path}"
            )
    return {"projected": projected, "finalized": finalized}


def _resolve_inputs(
    runtime_root: Path,
    compact_state_dir: Path,
    pair_state_dir: Path,
    *,
    pair_patch_root: Path,
    pair_manifest_path: Path,
    compact_patch_root: Path,
    compact_manifest_path: Path,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, dict[str, Any]]]:
    pair_manifest, pair_raw = _load_pair_manifest(pair_manifest_path)
    compact_manifest, _ = _load_compact_manifest(compact_manifest_path)
    composition_hashes = _validate_composition(
        pair_manifest, pair_raw, compact_manifest
    )

    pair_root = pair_state_dir.resolve()
    compact_root = compact_state_dir.resolve()
    if pair_root == compact_root:
        raise InstallError("Pair-split and compact-Mamba state directories must differ")

    runtime_root = runtime_root.resolve(strict=True)
    try:
        pair_plan = backend.preflight_apply(
            runtime_root,
            pair_state_dir,
            pair_patch_root,
            pair_manifest_path,
            finalized=composition_hashes["finalized"],
        )
        compact_plan = backend.preflight_apply(
            runtime_root,
            compact_state_dir,
            compact_patch_root,
            compact_manifest_path,
            projected=composition_hashes["projected"],
        )
    except backend.InstallError as exc:
        raise InstallError(str(exc)) from exc
    return pair_plan, compact_plan, composition_hashes


def apply(
    runtime_root: Path,
    compact_state_dir: Path,
    pair_state_dir: Path,
    *,
    pair_patch_root: Path = PAIR_PATCH_ROOT,
    pair_manifest_path: Path = PAIR_MANIFEST,
    compact_patch_root: Path = COMPACT_PATCH_ROOT,
    compact_manifest_path: Path = COMPACT_MANIFEST,
) -> None:
    """Preflight both overlays, apply pair-split first, then compact Mamba."""
    pair_plan, compact_plan, composition_hashes = _resolve_inputs(
        runtime_root,
        compact_state_dir,
        pair_state_dir,
        pair_patch_root=pair_patch_root,
        pair_manifest_path=pair_manifest_path,
        compact_patch_root=compact_patch_root,
        compact_manifest_path=compact_manifest_path,
    )
    pair_was_applied = pair_plan["already_applied"]
    compact_was_applied = compact_plan["already_applied"]

    if pair_was_applied and compact_was_applied:
        verify(
            runtime_root,
            compact_state_dir,
            pair_state_dir,
            pair_patch_root=pair_patch_root,
            pair_manifest_path=pair_manifest_path,
            compact_patch_root=compact_patch_root,
            compact_manifest_path=compact_manifest_path,
        )
        print("QSA phase 2 and compact-Mamba are already applied")
        return

    compact_attempted = False
    try:
        if not pair_was_applied:
            backend.apply(
                runtime_root, pair_state_dir, pair_patch_root, pair_manifest_path
            )
        if not compact_was_applied:
            compact_attempted = True
            backend.apply(
                runtime_root,
                compact_state_dir,
                compact_patch_root,
                compact_manifest_path,
            )
        verify(
            runtime_root,
            compact_state_dir,
            pair_state_dir,
            pair_patch_root=pair_patch_root,
            pair_manifest_path=pair_manifest_path,
            compact_patch_root=compact_patch_root,
            compact_manifest_path=compact_manifest_path,
        )
    except BaseException as exc:
        compensation_errors: list[str] = []
        compact_restored = True
        if compact_attempted:
            try:
                backend.rollback(
                    runtime_root, compact_state_dir, compact_manifest_path
                )
            except backend.InstallError as rollback_exc:
                # The component backend removes its receipt when it fully
                # compensates an apply failure. Confirm that exact base state
                # before deciding whether phase 2 can also be rolled back.
                try:
                    compact_plan = backend.preflight_apply(
                        runtime_root,
                        compact_state_dir,
                        compact_patch_root,
                        compact_manifest_path,
                        projected=composition_hashes["projected"],
                    )
                    if compact_plan["already_applied"]:
                        raise rollback_exc
                except BaseException as check_exc:
                    compact_restored = False
                    compensation_errors.append(
                        f"compact-Mamba rollback could not be confirmed: {check_exc}"
                    )
            except BaseException as rollback_exc:
                compact_restored = False
                compensation_errors.append(f"compact-Mamba rollback failed: {rollback_exc}")
        if not pair_was_applied and compact_restored:
            try:
                # If pair-split apply failed, its backend already compensated.
                # A valid receipt means it reached the committed state first.
                backend.rollback(runtime_root, pair_state_dir, pair_manifest_path)
            except backend.InstallError:
                pass
            except BaseException as rollback_exc:
                compensation_errors.append(f"pair-split rollback failed: {rollback_exc}")
        if compensation_errors:
            raise InstallError(
                f"Apply failed ({exc}); " + "; ".join(compensation_errors)
            ) from exc
        raise


def verify(
    runtime_root: Path,
    compact_state_dir: Path,
    pair_state_dir: Path,
    *,
    pair_patch_root: Path = PAIR_PATCH_ROOT,
    pair_manifest_path: Path = PAIR_MANIFEST,
    compact_patch_root: Path = COMPACT_PATCH_ROOT,
    compact_manifest_path: Path = COMPACT_MANIFEST,
) -> None:
    """Verify both final overlays and their matching backup receipts."""
    pair_manifest, pair_raw = _load_pair_manifest(pair_manifest_path)
    compact_manifest, _ = _load_compact_manifest(compact_manifest_path)
    composition_hashes = _validate_composition(
        pair_manifest, pair_raw, compact_manifest
    )
    runtime_root = runtime_root.resolve(strict=True)
    try:
        pair_plan = backend.preflight_apply(
            runtime_root,
            pair_state_dir,
            pair_patch_root,
            pair_manifest_path,
            finalized=composition_hashes["finalized"],
        )
        compact_plan = backend.preflight_apply(
            runtime_root,
            compact_state_dir,
            compact_patch_root,
            compact_manifest_path,
        )
        if not pair_plan["already_applied"] or not compact_plan["already_applied"]:
            raise InstallError("Both overlay receipts must match the fully patched runtime")
        backend.verify_applied(
            runtime_root,
            pair_state_dir,
            pair_patch_root,
            pair_manifest_path,
            finalized=composition_hashes["finalized"],
        )
        backend.verify_applied(
            runtime_root,
            compact_state_dir,
            compact_patch_root,
            compact_manifest_path,
        )
    except backend.InstallError as exc:
        raise InstallError(str(exc)) from exc


def rollback(
    runtime_root: Path,
    compact_state_dir: Path,
    pair_state_dir: Path,
    *,
    pair_patch_root: Path = PAIR_PATCH_ROOT,
    pair_manifest_path: Path = PAIR_MANIFEST,
    compact_patch_root: Path = COMPACT_PATCH_ROOT,
    compact_manifest_path: Path = COMPACT_MANIFEST,
) -> None:
    """Restore compact Mamba first, then phase 2, after both preflights pass."""
    pair_manifest, pair_raw = _load_pair_manifest(pair_manifest_path)
    compact_manifest, _ = _load_compact_manifest(compact_manifest_path)
    composition_hashes = _validate_composition(
        pair_manifest, pair_raw, compact_manifest
    )
    runtime_root = runtime_root.resolve(strict=True)
    try:
        # Check every current hash and backup in both stages before the first
        # rollback write. Keep receipts until both stages have been restored.
        backend.preflight_rollback(runtime_root, compact_state_dir, compact_manifest_path)
        backend.preflight_rollback(
            runtime_root,
            pair_state_dir,
            pair_manifest_path,
            composed_after=composition_hashes["finalized"],
        )
        backend.rollback(
            runtime_root, compact_state_dir, compact_manifest_path, cleanup=False
        )
        backend.rollback(
            runtime_root, pair_state_dir, pair_manifest_path, cleanup=False
        )
        backend.cleanup_state(compact_state_dir, "compact_mamba")
        backend.cleanup_state(pair_state_dir, "pair_split")
    except backend.InstallError as exc:
        raise InstallError(str(exc)) from exc


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("apply", "verify", "rollback"))
    parser.add_argument("--runtime-root", type=Path, required=True)
    parser.add_argument("--state-dir", type=Path, required=True, help="Compact-Mamba receipt and backups")
    parser.add_argument("--pair-state-dir", type=Path, required=True, help="Pair-split receipt and backups")
    parser.add_argument("--pair-patch-root", type=Path, default=PAIR_PATCH_ROOT)
    parser.add_argument("--pair-manifest", type=Path, default=PAIR_MANIFEST)
    parser.add_argument("--patch-root", type=Path, default=COMPACT_PATCH_ROOT)
    parser.add_argument("--manifest", type=Path, default=COMPACT_MANIFEST)
    args = parser.parse_args(argv)
    try:
        action = {
            "apply": apply,
            "verify": verify,
            "rollback": rollback,
        }[args.action]
        action(
            args.runtime_root,
            args.state_dir,
            args.pair_state_dir,
            pair_patch_root=args.pair_patch_root,
            pair_manifest_path=args.pair_manifest,
            compact_patch_root=args.patch_root,
            compact_manifest_path=args.manifest,
        )
    except (InstallError, backend.InstallError, OSError) as exc:
        print(f"compact-Mamba stack installer: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
