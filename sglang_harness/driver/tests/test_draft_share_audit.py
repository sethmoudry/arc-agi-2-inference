import importlib.util
import json
import struct
import tempfile
import unittest
from pathlib import Path


MODULE_PATH = Path(__file__).parents[1] / "vendor" / "draft_share_audit.py"
spec = importlib.util.spec_from_file_location("draft_share_audit", MODULE_PATH)
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


def write_safetensors(path, tensors):
    """Write a minimal valid safetensors file: name -> (dtype, shape, bytes)."""
    header = {}
    payload = bytearray()
    for name, (dtype, shape, data) in tensors.items():
        start = len(payload)
        payload.extend(data)
        header[name] = {"dtype": dtype, "shape": shape,
                        "data_offsets": [start, len(payload)]}
    encoded = json.dumps(header, separators=(",", ":")).encode()
    path.write_bytes(struct.pack("<Q", len(encoded)) + encoded + payload)


class DraftShareAuditTests(unittest.TestCase):
    def test_sharded_target_and_draft_match_without_tensor_loading(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            target = root / "target"
            target.mkdir()
            draft = root / "mtp-dense.safetensors"
            embed = bytes(range(16))
            head = bytes(reversed(range(16)))
            write_safetensors(target / "model-00001-of-00002.safetensors", {
                "model.embed_tokens.weight": ("BF16", [2, 4], embed),
            })
            write_safetensors(target / "model-00002-of-00002.safetensors", {
                "lm_head.weight": ("BF16", [2, 4], head),
            })
            (target / "model.safetensors.index.json").write_text(json.dumps({
                "weight_map": {
                    "model.embed_tokens.weight": "model-00001-of-00002.safetensors",
                    "lm_head.weight": "model-00002-of-00002.safetensors",
                }
            }))
            write_safetensors(draft, {
                "model.embed_tokens.weight": ("BF16", [2, 4], embed),
                "lm_head.weight": ("BF16", [2, 4], head),
            })

            result = audit.audit_pair(target, draft, chunk_bytes=5)
            self.assertTrue(result["all_bytes_equal"])
            self.assertEqual([t["target"]["byte_count"] for t in result["tensors"]], [16, 16])
            self.assertEqual([t["target"]["sha256"] for t in result["tensors"]],
                             [t["draft"]["sha256"] for t in result["tensors"]])

    def test_mismatch_and_metadata_mismatch_fail_closed(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            target = root / "target.safetensors"
            draft = root / "draft.safetensors"
            name = "model.embed_tokens.weight"
            write_safetensors(target, {name: ("BF16", [2, 2], bytes(8))})
            write_safetensors(draft, {name: ("BF16", [2, 2], bytes([1]) + bytes(7))})
            mismatch = audit.audit_pair(target, draft, (name,))
            self.assertFalse(mismatch["all_bytes_equal"])
            self.assertFalse(mismatch["tensors"][0]["bytes_equal"])

            write_safetensors(draft, {name: ("F16", [2, 2], bytes(8))})
            dtype_mismatch = audit.audit_pair(target, draft, (name,))
            self.assertFalse(dtype_mismatch["tensors"][0]["metadata_equal"])
            self.assertFalse(dtype_mismatch["tensors"][0]["bytes_equal"])

    def test_bad_offsets_are_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "broken.safetensors"
            header = {"x": {"dtype": "BF16", "shape": [2], "data_offsets": [0, 2]}}
            encoded = json.dumps(header).encode()
            path.write_bytes(struct.pack("<Q", len(encoded)) + encoded + b"\0\0")
            with self.assertRaises(audit.SafetensorsError):
                audit.tensor_metadata(path, "x")


if __name__ == "__main__":
    unittest.main()
