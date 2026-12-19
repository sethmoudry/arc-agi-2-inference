import importlib.util
from pathlib import Path
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('compact_diagnostics_installer', ROOT / 'driver/vendor/apply_compact_diagnostics_patch.py')
installer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(installer)

class TestCompactDiagnostics(unittest.TestCase):
    def test_install_idempotent_and_compiles(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = ROOT / 'compact_mamba/patch/files'
            for rel in (installer.COMPACT, installer.COMPONENT, installer.ARGS):
                dst = root / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_text((source / rel).read_text())
            installer.install(root)
            first = [(root / rel).read_text() for rel in (installer.COMPACT, installer.COMPONENT, installer.ARGS)]
            installer.install(root)
            self.assertEqual(first, [(root / rel).read_text() for rel in (installer.COMPACT, installer.COMPONENT, installer.ARGS)])
            for text in first:
                compile(text, '<overlay>', 'exec')
            self.assertIn('WARN compact_mamba requires', first[2])
            self.assertIn('host_restore_plans', first[0])
            self.assertNotIn('host_restore_requests', first[0])

if __name__ == '__main__': unittest.main()
