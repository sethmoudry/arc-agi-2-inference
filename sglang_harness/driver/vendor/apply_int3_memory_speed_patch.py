#!/usr/bin/env python3
"""Add cadence observations to the installed scheduler after all other patches."""
import argparse
import ast
from pathlib import Path

INIT = '        self.prefill_decode_interval = get_schedule().prefill_decode_interval\n'
INIT_HOOK = INIT + '''        if self.prefill_decode_interval > 0:
            from sglang_int3.workspace import feature_start
            feature_start("prefill_decode_interval", {"interval": self.prefill_decode_interval})
'''
DEFER = '        self._prefill_decode_interval_remaining -= 1\n        return True\n'
DEFER_HOOK = '''        self._prefill_decode_interval_remaining -= 1
        from sglang_int3.workspace import feature_count
        feature_count("prefill_decode_interval")
        return True
'''

def patch_text(source):
    if INIT_HOOK in source and DEFER_HOOK in source:
        return source
    if source.count(INIT) != 1 or source.count(DEFER) != 1:
        raise ValueError("scheduler cadence anchors differ")
    result = source.replace(INIT, INIT_HOOK, 1).replace(DEFER, DEFER_HOOK, 1)
    ast.parse(result)
    return result

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--target', type=Path, required=True)
    args = parser.parse_args()
    try:
        old = args.target.read_text()
        new = patch_text(old)
        args.target.write_text(new)
        print('SGLANG_CADENCE_OBSERVATION installed')
    except (OSError, ValueError, SyntaxError) as exc:
        print(f'WARN cadence observation was not installed: {exc}')

if __name__ == '__main__':
    main()
