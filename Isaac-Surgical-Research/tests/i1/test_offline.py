import ast
import hashlib
import importlib.util
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/i1"))


class Contracts(unittest.TestCase):
    def test_sources_parse(self):
        for path in (ROOT / "scripts/i1").glob("*.py"):
            ast.parse(path.read_text(), filename=str(path))

    def test_freeze(self):
        c = json.loads((ROOT / "configs/i1/environment.yaml").read_text())
        self.assertEqual(c["lab_commit"], "e3f7d9ff1f5d7f8280de3ece9000b7117f66bcf4")
        self.assertEqual(
            (c["backend"], c["python"], c["isaacsim"]),
            ("isaacsim_physx", "3.12", "6.2.0.0"),
        )

    def test_orbit_contract(self):
        c = json.loads((ROOT / "configs/i1/psm_smoke.yaml").read_text())
        self.assertEqual(len(c["joint_pos"]), 8)
        self.assertEqual(c["joint_pos"]["psm_main_insertion_joint"], 0.07)
        self.assertGreaterEqual(c["steps"], 300)
        self.assertGreaterEqual(c["resets"], 3)

    def test_corruption(self):
        spec = importlib.util.spec_from_file_location(
            "asset", ROOT / "scripts/i1/04_verify_assets.py"
        )
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        data = b"PXR-USDC" + b"corrupt"
        result = mod.fingerprint(data)
        expected = json.loads((ROOT / "evidence/orbit_assets.json").read_text())[-1]
        self.assertEqual(result["format_magic"], expected["format_magic"])
        self.assertNotEqual(result["sha256"], expected["sha256"])
        self.assertEqual(result["sha256"], hashlib.sha256(data).hexdigest())

    def test_real_host_gate(self):
        from host_gate import collect

        h = collect()
        if "microsoft" in h["kernel"].lower():
            self.assertIn("WSL", h["reasons"])
        self.assertEqual(h["automated_gate"] == "BLOCKED", bool(h["reasons"]))


if __name__ == "__main__":
    unittest.main()
