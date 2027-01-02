"""`strata serve` forwards the SM86 vision projector path to glimmer_serve.py."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

TERMINAL = Path(__file__).resolve().parents[1]
if str(TERMINAL) not in sys.path:
    sys.path.insert(0, str(TERMINAL))

from strata_cli import cli


class GlimmerCliVisionTest(unittest.TestCase):
    def plan(self, *extra: str):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "Muse-Glimmer"
            config = Path(tmp) / "muse-glimmer.json"
            config.write_text(json.dumps({
                "exe": "tundra-glimmer-sm86",
                "cwd": tmp,
                "args": ["--model-dir", str(root), "--vision-device", "cpu", *extra],
                "tokenizer": str(root),
                "model_name": "muse-glimmer",
            }), encoding="utf-8")
            return cli._launch_plan(str(config))

    def test_mmproj_path(self):
        _, default = self.plan()
        self.assertNotIn("--mmproj", default)
        _, argv = self.plan("--mmproj", "Muse Q8.gguf")
        self.assertEqual(argv[argv.index("--mmproj") + 1], "Muse Q8.gguf")
        with self.assertRaises(cli.ProfileError):
            self.plan("--mmproj", "model.safetensors")


if __name__ == "__main__":
    unittest.main()
