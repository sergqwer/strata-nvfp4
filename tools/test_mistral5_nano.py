"""tools/test_mistral5_nano.py - Mistral 5 Nano's install (strata_control/mistral5_nano.py): which PCs it is offered to, the run config,
the bundle's file table, and what engine/strata-nano.exe reads beside its folder.

    python -m unittest tools.test_mistral5_nano
"""
from __future__ import annotations

import re
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import bundle_model as B  # noqa: E402
import bundle_start as BS  # noqa: E402
import setup  # noqa: E402
from strata_control import mistral5_nano as N  # noqa: E402

PC = N.Hardware(32607, 128.0, 120, "RTX 5090")


class Plan(unittest.TestCase):
    def test_only_an_rtx_50_with_room(self):
        for hw, word in ((N.Hardware(24564, 128, 89, "RTX 4090"), "RTX 50"), (N.Hardware(8151, 128, 120, "RTX 5060"), "16 GB"),
                         (N.Hardware(32607, 32, 120, "RTX 5090"), "64 GB")):
            with self.assertRaisesRegex(N.Unsupported, word):
                N.plan(hw)
        big, small = N.plan(PC), N.plan(N.Hardware(16303, 64, 120))
        self.assertEqual((big.context, small.context), (524288, 262144))             # never under 262,144
        self.assertEqual((big.ram_cache_mib, small.ram_cache_mib), (16384, 2048))    # 64 GB: the experts take most of it

    def test_run_config(self):
        for unc in (False, True):
            c = N.run_config(N.plan(PC), uncensored=unc)
            a = c["args"]
            self.assertEqual((c["arch"], c["exe"], c["uncensored"]), ("nemochonk", "engine/strata-nano.exe", unc))
            self.assertEqual(a[a.index("--max-context") + 1], "524288")
            self.assertEqual(a[a.index("--kv") + 1], "int8")
            self.assertIn(N.MASK + ",mode=project,name=uncensored", a)                # loaded either way, the switch picks it
            self.assertEqual(c["sampling"], {"temperature": 1.0, "top_p": 1.0, "min_p": 0.005})
            self.assertEqual(c["model_name"].endswith("-uncensored"), unc)


class Files(unittest.TestCase):
    def test_the_bundle_s_table_is_the_module_s(self):
        t = B.load(ROOT / "release" / "windows" / "model-files-nano.json")
        self.assertEqual({(f["repo"], f["revision"], f["path"]): (f["size"], f["sha256"]) for f in t["files"]}, N.FILES)
        self.assertEqual({f["dir"] for f in t["files"]}, {N.MODEL_DIR})
        self.assertIn(f"{N.MODEL_DIR}/{N.PACK}.sha256", {BS.CONFIGS["nano"][2]})
        for key, cfg in (("nano", N.CONFIG), ("nano-uncensored", N.CONFIG_UNCENSORED)):
            self.assertEqual("config/" + BS.CONFIGS[key][0], cfg)
            self.assertIn(key, B.MODELS)

    def test_what_the_engine_reads_is_in_the_repository(self):
        v = json.loads((ROOT / "engines" / "basalt" / "VENDOR.json").read_text(encoding="utf-8"))
        for rel in ("data/profiles/mistral5-72x512.prof", "data/draft-vocab/mistral5-mtp.txt"):
            data = (ROOT / rel).read_bytes().replace(b"\r\n", b"\n")
            self.assertEqual(hashlib.sha256(data).hexdigest(), v["files"][rel], rel)

    def test_the_mask_fits_the_engine(self):
        """A GGUF control vector: one direction of 3,072 values a layer, layers inside 0..39, strengths of at most 1."""
        import struct
        b = (ROOT / N.MASK).read_bytes()
        magic, _version, n, _kv = struct.unpack_from("<IIQQ", b)
        self.assertEqual(magic, 0x46554747)
        info = json.loads((ROOT / N.MASK).with_suffix(".json").read_text(encoding="utf-8"))
        self.assertEqual(n, len(info["per_layer_strength"]))
        self.assertTrue(all(0 <= int(k) < 40 and 0 < s <= 1 for k, s in info["per_layer_strength"].items()))
        import array
        v = array.array("f", b[-3072 * 4 * n:])
        for i, (_l, s) in enumerate(sorted(info["per_layer_strength"].items(), key=lambda x: int(x[0]))):
            self.assertAlmostEqual(sum(x * x for x in v[i * 3072:(i + 1) * 3072]) ** 0.5, s, places=4)


class Bundle(unittest.TestCase):
    def test_prepare_writes_both_configs(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "engine").mkdir()
            (root / N.ENGINE).write_bytes(b"x")
            (root / "strata_control").mkdir()
            (root / B.TABLE_NANO.name).write_text("{}")
            with mock.patch.object(N, "detect", return_value=PC), mock.patch.object(B, "prepare", return_value=0), \
                    mock.patch.object(N, "make_tokenizer", side_effect=lambda p: Path(p) / "tokenizer"):
                self.assertEqual(B.prepare_nano(root, True), 0)
            self.assertEqual((root / "config" / "model.txt").read_text().strip(), Path(N.CONFIG_UNCENSORED).name)
            self.assertFalse(json.loads((root / N.CONFIG).read_text())["uncensored"])
            self.assertTrue(json.loads((root / N.CONFIG_UNCENSORED).read_text())["uncensored"])

    def test_an_unsupported_pc_downloads_nothing(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.object(N, "detect", return_value=N.Hardware(24564, 128, 89, "RTX 4090")), \
                mock.patch.object(B, "prepare", side_effect=AssertionError("downloaded")):
            self.assertEqual(B.prepare_nano(Path(d), False), 2)


class Setup(unittest.TestCase):
    def test_the_families(self):
        self.assertEqual(set(setup.MISTRAL5_NANO_FAMILIES), {"mistral-5-nano", "mistral-5-nano-uncensored"})
        for f, d in setup.MISTRAL5_NANO_FAMILIES.items():
            self.assertIn(f, setup.FORK_ENGINE_FAMILIES)
            self.assertEqual((d["tag"], d["arch"]), (N.FAMILY, "nemochonk"))
            self.assertTrue(setup.own_path_config({"arch": d["arch"]}))


class BundlePackages(unittest.TestCase):
    def test_the_bundles_model_python_can_make_the_tokenizer(self):
        """prepare-model.cmd makes the tokenizer folder in .venv-model, which has only requirements-model.txt (it failed without regex, after the download)."""
        import ast
        import sys
        have = {re.split(r"[\\[=<>~ ]", x)[0].lower() for x in (ROOT / "release/windows/requirements-model.txt").read_text(encoding="utf-8").splitlines() if x and x[0] != "#"}
        for f in ("nemochonk_tokenizer.py", "strata_tokenizer.py"):
            for node in ast.parse((ROOT / "tools" / f).read_text(encoding="utf-8")).body:          # what the module needs to be imported at all
                for name in [n.name for n in node.names] if isinstance(node, ast.Import) else [node.module] if isinstance(node, ast.ImportFrom) else []:
                    top = name.split(".")[0]
                    self.assertTrue(top in sys.stdlib_module_names or top in have or (ROOT / "tools" / (top + ".py")).is_file(), f"{f} imports {top}")


if __name__ == "__main__":
    unittest.main()
