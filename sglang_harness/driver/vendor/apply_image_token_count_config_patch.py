"""Use configured image limits when SGLang expands image placeholder tokens.

This installer is opt-in. Enable it before runtime installation with
SGLANG_IMAGE_TOKEN_COUNTS_USE_CONFIG=1, or run this file with --site on a
prepared runtime before starting the server. It changes only the token-count
estimate. It does not change image processing, tokenization, or generation.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
from pathlib import Path

PROCESSOR = Path('sglang/srt/multimodal/processors/base_processor.py')
FEATURE = 'image_token_count_config'


def _warning(reason):
    print('WARN ' + FEATURE + ' ' + json.dumps({'reason': reason}), flush=True)


def patch_text(source: str) -> str:
    """Patch only the supported estimator call; warn and retain unknown source."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        _warning('Processor source cannot be parsed; source retained')
        return source
    methods = [method for node in tree.body
               if isinstance(node, ast.ClassDef) and node.name == 'BaseMultimodalProcessor'
               for method in node.body
               if isinstance(method, ast.FunctionDef) and method.name == 'resolve_image_token_counts']
    if len(methods) != 1:
        _warning('Expected one image token estimator; source retained')
        return source
    calls = [node for node in ast.walk(methods[0])
             if isinstance(node, ast.Call)
             and ast.unparse(node.func) == 'self._processor._get_num_multimodal_tokens']
    if len(calls) != 1:
        _warning('Expected one processor token-count call; source retained')
        return source
    call = calls[0]
    if (not call.args and len(call.keywords) == 2
            and call.keywords[0].arg == 'image_sizes'
            and ast.unparse(call.keywords[0].value) == 'image_sizes'
            and call.keywords[1].arg is None
            and ast.unparse(call.keywords[1].value) == 'dict(self.image_config)'):
        return source
    if (call.args or len(call.keywords) != 1
            or call.keywords[0].arg != 'image_sizes'
            or ast.unparse(call.keywords[0].value) != 'image_sizes'):
        _warning('Unsupported processor token-count arguments; source retained')
        return source
    # AST columns count UTF-8 bytes. Insert after the existing keyword value so
    # every unrelated source byte, including an optional trailing comma, stays.
    value = call.keywords[0].value
    lines = source.encode('utf-8').splitlines(keepends=True)
    offset = sum(len(line) for line in lines[:value.end_lineno - 1]) + value.end_col_offset
    data = source.encode('utf-8')
    patched = (data[:offset] + b', **dict(self.image_config)' + data[offset:]).decode('utf-8')
    try:
        compile(patched, str(PROCESSOR), 'exec')
    except SyntaxError:
        _warning('Patched source cannot be compiled; source retained')
        return source
    return patched


def _configured(source):
    """Confirm that the supported method contains the configured estimator."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return False
    methods = [method for node in tree.body
               if isinstance(node, ast.ClassDef) and node.name == 'BaseMultimodalProcessor'
               for method in node.body
               if isinstance(method, ast.FunctionDef) and method.name == 'resolve_image_token_counts']
    if len(methods) != 1:
        return False
    calls = [node for node in ast.walk(methods[0])
             if isinstance(node, ast.Call)
             and ast.unparse(node.func) == 'self._processor._get_num_multimodal_tokens']
    if len(calls) != 1:
        return False
    call = calls[0]
    return (not call.args and len(call.keywords) == 2
            and call.keywords[0].arg == 'image_sizes'
            and ast.unparse(call.keywords[0].value) == 'image_sizes'
            and call.keywords[1].arg is None
            and ast.unparse(call.keywords[1].value) == 'dict(self.image_config)')


def install(site):
    path = Path(site) / PROCESSOR
    try:
        before = path.read_bytes()
        source = before.decode('utf-8')
    except (OSError, UnicodeError) as exc:
        _warning('Processor source unavailable: ' + str(exc))
        return {'installed': False, 'changed': False, 'path': str(path)}
    patched = patch_text(source)
    after = patched.encode('utf-8')
    if after != before:
        path.write_bytes(after)
    return {'installed': _configured(patched), 'changed': after != before,
            'path': str(path), 'before_sha256': hashlib.sha256(before).hexdigest(),
            'after_sha256': hashlib.sha256(after).hexdigest()}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--site', type=Path, required=True)
    print(json.dumps(install(parser.parse_args().site), sort_keys=True))
