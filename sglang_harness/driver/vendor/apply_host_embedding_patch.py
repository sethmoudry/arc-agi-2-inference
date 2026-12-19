#!/usr/bin/env python3
"""Install the opt-in mapped-host BF16 Qwen4 token embedding overlay."""

from __future__ import annotations

import argparse
import re
import shutil
from pathlib import Path


PATCH_MARKER = "# host-token-embedding overlay"
SHARED_WEIGHT_RE = re.compile(
    r'^(?P<indent>        )shared_weight = getattr\(self, "[A-Za-z0-9_]+", None\)\n',
    re.MULTILINE,
)

INJECTED = '''        # host-token-embedding overlay
        if os.environ.get("SGLANG_HOST_TOKEN_EMBEDDING") == "1":
            from sglang.srt.models.qwen4_exp_host_embedding import maybe_build_host_token_embedding
            host_embedding = maybe_build_host_token_embedding(
                lambda: VocabParallelEmbedding(
                    config.vocab_size,
                    config.hidden_size,
                    org_num_embeddings=config.vocab_size,
                    use_attn_tp_group=is_dp_attention_enabled(),
                ),
                shared_weight,
                _allocate_pinned_table,
                _gather_ple_embedding_from_pinned_kernel,
            )
            if host_embedding is not None:
                return host_embedding
'''


def patched_bytes(original: bytes) -> bytes:
    text = original.decode("utf-8")
    if PATCH_MARKER in text:
        return original
    if "_allocate_pinned_table" not in text or "_gather_ple_embedding_from_pinned_kernel" not in text:
        raise ValueError("Qwen4 source lacks the mapped-host gather or pinned allocator")
    start = text.find("    def _build_embed_tokens(")
    if start < 0:
        raise ValueError("Qwen4 source lacks _build_embed_tokens")
    end = text.find("\n    def ", start + 1)
    if end < 0:
        end = len(text)
    method = text[start:end]
    matches = list(SHARED_WEIGHT_RE.finditer(method))
    if len(matches) != 1:
        raise ValueError("Qwen4 _build_embed_tokens shared-weight anchor is absent or ambiguous")
    match = matches[0]
    insertion = match.end()
    method = method[:insertion] + INJECTED + method[insertion:]
    text = text[:start] + method + text[end:]
    return text.encode("utf-8")


def _site_packages(runtime_root: Path) -> Path:
    runtime_root = runtime_root.resolve()
    model = Path('sglang/srt/models/qwen4_exp.py')
    if (runtime_root / model).is_file():
        return runtime_root
    nested = runtime_root / "site-packages"
    if (nested / model).is_file():
        return nested
    return runtime_root


def install(runtime_root: Path, helper_source: Path | None = None) -> tuple[Path, bool]:
    site = _site_packages(Path(runtime_root))
    model_dir = site / "sglang" / "srt" / "models"
    qwen4 = model_dir / "qwen4_exp.py"
    helper = model_dir / "qwen4_exp_host_embedding.py"
    source = helper_source or Path(__file__).with_name("host_token_embedding_helper.py")
    if not qwen4.is_file() or not source.is_file():
        raise FileNotFoundError("Qwen4 source or host-token-embedding helper is missing")

    original = qwen4.read_bytes()
    updated = patched_bytes(original)
    helper_bytes = source.read_bytes()
    helper_changed = not helper.exists() or helper.read_bytes() != helper_bytes
    if updated != original:
        qwen4.write_bytes(updated)
    if helper_changed:
        helper.write_bytes(helper_bytes)
    print(f"qwen4_source={qwen4}")
    print(f"qwen4_changed={str(updated != original).lower()}")
    print(f"helper_source={helper}")
    print(f"helper_changed={str(helper_changed).lower()}")
    return qwen4, updated != original


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--runtime-root",
        required=True,
        type=Path,
        help="site-packages directory, or its parent runtime directory",
    )
    parser.add_argument("--helper-source", type=Path, default=None)
    args = parser.parse_args()
    install(args.runtime_root, args.helper_source)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
