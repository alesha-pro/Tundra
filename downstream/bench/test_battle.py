import sys
from contextlib import nullcontext
import copy
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import vs_basalt_ampere as b


def example(text="Paris", cache=0):
    return {"timings": {"prompt_per_second": 20, "predicted_per_second": 5},
            "usage": {"prompt_tokens": 3, "completion_tokens": 1,
                      "prompt_tokens_details": {"cached_tokens": cache}},
            "choices": [{"message": {"content": text}}]}


class Battle(unittest.TestCase):
    def test_shards(self):
        self.assertEqual(len(b.shards(Path("x-00001-of-00003.gguf"))), 3)
        with self.assertRaises(ValueError):
            b.shards(Path("x-00002-of-00003.gguf"))

    def test_schedule(self):
        for lane in b.LANES:
            cmd = b.locked(lane, Path("job.json"))
            self.assertEqual(cmd[1:10], [b.LOCK, "run", "--lane", lane, "--owner", b.OWNER,
                                         "--timeout", "180", "--check-idle"])
            self.assertEqual(cmd.count("run"), 1)

    def test_configs(self):
        a = b.parse_args(["--dry-run", "--lane", "gpu23", "--ctx", "8192"])
        job = b.make_job("basalt", {}, a, Path("x"))
        cfg = job["config"]["models"][0]
        self.assertEqual(cfg["max-context"], 8192)
        self.assertEqual(cfg["gpu"], [0, 1])
        self.assertIn("--config", b.server(job, 12777))
        template = {"terminal": ".", "exe": "strata", "args": ["--native", "{gguf}"]}
        job = b.make_job("stock", template, a, Path("x"))
        self.assertEqual(job["config"]["args"][-2:], ["--max-context", "8192"])
        template["args"] += ["--ctx", "1"]
        with self.assertRaises(ValueError):
            b.make_job("stock", template, a, Path("x"))

    def test_parser(self):
        self.assertEqual(b.parse(example())["gen_tps"], 5)
        bad = example()
        bad["timings"]["prompt_per_second"] = float("nan")
        with self.assertRaises(ValueError):
            b.parse(bad)
        with self.assertRaises(ValueError):
            b.parse({"error": "oops"})

    def test_kl(self):
        def dist(p):
            return [{"bytes": [1], "logprob": math.log(p)}]
        self.assertAlmostEqual(b.projected_kl(dist(.75), dist(.25)), .5 * math.log(3))
        with self.assertRaises(ValueError):
            b.projected_kl([], [])

    def test_exercise(self):
        with tempfile.TemporaryDirectory() as tmp:
            def fake(port, path, body):
                if path == "/tokenize":
                    return {"tokens": [1, 2, 3]}
                self.assertEqual((body["temperature"], body["seed"]), (0, 7))
                if "tools" in body:
                    reply = example()
                    reply["choices"][0]["message"]["tool_calls"] = [
                        {"function": {"name": "city", "arguments": '{"name":"Paris"}'}}]
                    return reply
                if body["reasoning_effort"] == "high":
                    reply = example("391")
                    reply["choices"][0]["message"]["reasoning_content"] = "400 - 9"
                    return reply
                user = body["messages"][0]["content"]
                if isinstance(user, list):
                    return example("red" if user[0]["image_url"]["url"] == b.pixel((255, 0, 0)) else "blue")
                reply = example(cache=3 if (Path(tmp) / "cold.json").exists() else 0)
                if "logprobs" in body:
                    token = {"bytes": list(b"Paris"), "logprob": -0.2}
                    reply["choices"][0]["logprobs"] = {"content": [dict(token, top_logprobs=[token])]}
                return reply

            row = {"engine": "stock", "exit": 0}
            with patch.object(b, "request", fake):
                b.exercise(dict(engine="stock", prompt="France?", alias="x", temperature=0, seed=7, tokens=64, dir=tmp), 0, row)
            self.assertTrue(all(row[key] for key in ("tools", "thinking", "vision", "prefix", "distribution")))
            peer = copy.deepcopy(row)
            peer["engine"] = "ampere"
            rows = [row, peer]
            b.compare(rows)
            self.assertEqual(peer["kl_projected"], 0)
            self.assertIn("| ampere | 0 |", b.markdown(rows))
            self.assertEqual(json.loads(json.dumps(rows)), rows)
            mismatch = dict(row, prompt_ids=[0], output="Rome")
            b.compare([row, mismatch])
            self.assertFalse(mismatch["text_parity"])

    @unittest.skipIf(sys.platform == "win32", "benchmark lock uses Linux abstract AF_UNIX")
    def test_conversion_block(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            gguf = root / "one.gguf"
            gguf.write_bytes(b"GGUF")
            template = root / "config.json"
            b.save(template, {e: {"exe": str(gguf), "terminal": tmp, "args": ["--native", "{gguf}"]}
                              for e in ("stock", "ampere")})
            out = root / "out"
            # No processes are launched here. Only Linux supports the abstract socket used for the lease.
            lease = nullcontext() if sys.platform.startswith("linux") else patch.object(b.socket, "socket")
            with lease, patch.object(b, "execute", return_value=124) as mock:
                self.assertEqual(b.main(["--templates", str(template), "--gguf", str(gguf), "--out", str(out)]), 1)
            self.assertEqual(mock.call_count, 2)
            self.assertIn("format-blocked", (out / "results.md").read_text())

    def test_teacher(self):
        import struct
        from teacher import compare_teacher
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            jobs, weights = [], {}
            for name, logits in [("stock", [1., 0.]), ("ampere", [0., 1.])]:
                f = root / (name + ".f32")
                f.write_bytes(struct.pack("<ff", *logits))
                weights[name] = ["a"]
                jobs.append(dict(engine=name, ctx=1, binary_sha256="b"))
                data = dict(weight_sha256=["a"], ctx=1, binary_sha256="b", logits_sha256=b.digest(f),
                            prompt_ids=[0], teacher_ids=[1], vocab=2)
                b.save(root / (name + ".json"), data)
            result = compare_teacher(root, jobs, weights, b.digest)
            self.assertEqual(result["stock"]["full_kl"], 0)
            self.assertAlmostEqual(result["ampere"]["full_kl"], math.tanh(.5))
            data["teacher_ids"] = [0]
            b.save(root / "ampere.json", data)
            with self.assertRaises(ValueError):
                compare_teacher(root, jobs, weights, b.digest)
