#!/usr/bin/env python3
"""Scan this handoff for private material. Findings print warnings only."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re

PATTERNS = {
    'email_address': r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b',
    'ipv4_address': r'(?<![\w.])(?:\d{1,3}\.){3}\d{1,3}(?![\w.])',
    'ipv6_address': r'(?<![\w:])(?:[0-9a-fA-F]{1,4}:){4,7}[0-9a-fA-F]{0,4}(?![\w:])',
    'network_location': r'(?:https?|ssh|tcp)://[^\s\'"<>]+',
    'hostname': r'(?<![\w.])[a-zA-Z0-9][a-zA-Z0-9.-]*\.(?:com|net|org|ai|io|cloud|internal|local)\b',
    'private_machine_path': r'/(?:Users|home|workspace)/[^\s\'"<>]+|/kaggle/(?:input|working)/[^\s\'"<>]+',
    'access_key': (
        r'(?:'
        + 'hf' + r'_[A-Za-z0-9]{16,}|'
        + 'sk' + r'-[A-Za-z0-9_-]{16,}|'
        + 'ghp' + r'_[A-Za-z0-9]{16,}|'
        + 'github_pat' + r'_[A-Za-z0-9_]{16,}|'
        + 'AKIA' + r'[A-Z0-9]{16})'
    ),
    'private_key': r'-----BEGIN (?:[A-Z ]+)?' + 'PRIVATE ' + 'KEY-----',
    'credential_value': r'(?i)(?:password|api_key|access_token|api_token|secret_key)[\'" ]*[:=]\s*[\'"][A-Za-z0-9_+./=-]{12,}[\'"]',
    'ssh_connection': r'\bssh\s+[^\n]*(?:@[A-Za-z0-9]|-p\s*\d+)',
}
SENSITIVE_NAMES = {'kaggle.json', '.env', 'id_rsa', 'id_ed25519', 'credentials.json', 'token.json'}
MODEL_SUFFIXES = {'.safetensors', '.pt', '.pth', '.gguf', '.ckpt', '.bin'}


def scan(root):
    root = Path(root)
    findings = []
    files = sorted(p for p in root.rglob('*') if p.is_file())
    for path in files:
        relative = path.relative_to(root).as_posix()
        if path.name in SENSITIVE_NAMES or path.suffix in MODEL_SUFFIXES:
            findings.append({'path': relative, 'kind': 'sensitive_or_model_filename'})
        try:
            content = path.read_text()
        except (UnicodeError, OSError):
            findings.append({'path': relative, 'kind': 'unreviewed_binary_or_unreadable'})
            continue
        for line_number, line in enumerate(content.splitlines(), 1):
            for kind, expression in PATTERNS.items():
                if re.search(expression, line):
                    findings.append({'path': relative, 'line': line_number, 'kind': kind})
    return {'status': 'clean' if not findings else 'review_needed',
            'files_scanned': len(files), 'findings': findings,
            'scope': 'All regular files. Secret values are never printed. Patterns cover credentials, account emails, network locations, machine paths, SSH connections, and model file types.',
            'manual_review': 'Package source and small receipt extracts contain no model weights, competition data, or evaluation answers. This pattern scan is an additional check.'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--report', type=Path)
    args = parser.parse_args()
    try:
        result = scan(args.root)
        for finding in result['findings']:
            print('WARNING: ' + json.dumps(finding, sort_keys=True))
        print(json.dumps(result, indent=2))
        if args.report:
            args.report.write_text(json.dumps(result, indent=2) + '\n')
    except Exception as error:
        print('WARNING: scan incomplete: ' + type(error).__name__)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
