import importlib.util
import json
import struct
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).parents[1]
SCRIPT = ROOT / "vendor" / "strip_shared_dense_draft.py"
spec = importlib.util.spec_from_file_location("strip_shared_dense", SCRIPT)
stripper = importlib.util.module_from_spec(spec)
spec.loader.exec_module(stripper)


def write_fixture(path, tensors):
    header = {}
    payload = bytearray()
    for name, (dtype, shape, data) in tensors.items():
        start = len(payload)
        payload.extend(data)
        header[name] = {"dtype": dtype, "shape": shape,
                        "data_offsets": [start, len(payload)]}
    raw = json.dumps(header, separators=(",", ":")).encode()
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + payload)


class StripSharedDenseTests(unittest.TestCase):
    def test_strip_updates_index_config_and_preserves_expert_bytes(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "source"
            destination = root / "stripped"
            source.mkdir()
            tensors = {
                "model.language_model.embed_tokens.weight": ("BF16", [2, 2], bytes(range(8))),
                "lm_head.weight": ("BF16", [2, 2], bytes(range(8, 16))),
                "model.layers.0.mlp.experts.0.gate_up_proj": ("U8", [4], b"INT4"),
                "model.layers.0.mlp.experts.0.down_proj": ("U8", [4], b"KEEP"),
            }
            weights = source / "mtp-dense.safetensors"
            write_fixture(weights, tensors)
            (source / "model.safetensors.index.json").write_text(json.dumps({
                "metadata": {"total_size": 28},
                "weight_map": {name: weights.name for name in tensors},
            }))
            (source / "config.json").write_text(json.dumps({"_name_or_path": "old", "model_type": "qwen4_exp"}))
            (source / "README.md").write_text("old upstream README")

            receipt = stripper.build(source, destination)
            out_header, _, _ = stripper.load_header(destination / weights.name)
            self.assertNotIn("model.language_model.embed_tokens.weight", out_header)
            self.assertNotIn("lm_head.weight", out_header)
            self.assertEqual(out_header["model.layers.0.mlp.experts.0.gate_up_proj"]["data_offsets"], [0, 4])
            self.assertEqual(out_header["model.layers.0.mlp.experts.0.down_proj"]["data_offsets"], [4, 8])
            self.assertEqual(len(receipt["files"][0]["preserved_expert_sha256"]), 2)
            index = json.loads((destination / "model.safetensors.index.json").read_text())
            self.assertNotIn("lm_head.weight", index["weight_map"])
            self.assertNotIn("model.language_model.embed_tokens.weight", index["weight_map"])
            self.assertEqual(index["metadata"]["total_size"], 8)
            config = json.loads((destination / "config.json").read_text())
            self.assertEqual(config["_name_or_path"], stripper.MODEL_NAME)
            readme = (destination / "README.md").read_text()
            self.assertIn("Qwen Community License 1.0", readme)
            self.assertNotIn("old upstream", readme)

    def test_missing_shared_tensor_fails_closed(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "source"
            source.mkdir()
            weights = source / "model.safetensors"
            write_fixture(weights, {"lm_head.weight": ("BF16", [1], b"\0\0")})
            (source / "model.safetensors.index.json").write_text(json.dumps({
                "weight_map": {"lm_head.weight": weights.name}
            }))
            (source / "config.json").write_text("{}")
            with self.assertRaisesRegex(stripper.SafetensorsError, "expected to drop both"):
                stripper.build(source, root / "out")


if __name__ == "__main__":
    unittest.main()
