"""Unit tests for DeepSeek-V4.1-Flash restore-point helpers and wire emission."""
from __future__ import annotations

import io
import os
import queue
import sys
import threading
import unittest
from pathlib import Path
from unittest import mock

TERM = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(TERM))

from serve import dsv41_kind  # noqa: E402
from serve.server import StrataEngine  # noqa: E402

USER_ID = 9001
SYS_ID = 9002


class RestorePointSettingsTests(unittest.TestCase):
    def test_defaults_and_clamping_to_kmarks_max(self):
        self.assertEqual(dsv41_kind.restore_point_settings({}), (True, 512, 4))
        self.assertEqual(
            dsv41_kind.restore_point_settings({"STRATA_DS4_RESTORE_POINTS": "0"}),
            (False, 512, 0),
        )
        self.assertEqual(
            dsv41_kind.restore_point_settings(
                {"STRATA_DS4_RESTORE_POINTS": "99", "STRATA_DS4_RESTORE_TAIL": "256"}
            ),
            (True, 256, dsv41_kind.RESTORE_POINTS_MAX),
        )
        self.assertEqual(
            dsv41_kind.restore_point_settings({"DS4_RESTORE_POINTS": "8", "DS4_RESTORE_TAIL": "0"}),
            (True, 0, 8),
        )
        self.assertEqual(
            dsv41_kind.restore_point_settings(
                {"STRATA_DS4_RESTORE_POINTS": "bad", "STRATA_DS4_RESTORE_TAIL": "-5"}
            ),
            (True, 0, 4),
        )


class RestorePointsLogicTests(unittest.TestCase):
    def test_empty_for_missing_user_id_or_short_prompt(self):
        self.assertEqual(dsv41_kind.restore_points([10] * 4000, None), {})
        self.assertEqual(dsv41_kind.restore_points([USER_ID], USER_ID), {})
        self.assertEqual(dsv41_kind.restore_points([10] * 800, USER_ID), {})

    def test_shared_last_user_tail_and_spread(self):
        ids = [10] * 1200 + [USER_ID] + [11] * 1500 + [USER_ID] + [12] * 3000
        pts = dsv41_kind.restore_points(ids, USER_ID, SYS_ID, tail=512, least=1024, cap=6)
        self.assertEqual(pts["shared"], 1200)
        self.assertEqual(pts["tail"], len(ids) - 512)
        self.assertIn(2701, pts["marks"])
        self.assertEqual(len(pts["marks"]) + 2, 6)
        self.assertEqual(pts["marks"], sorted(pts["marks"]))
        self.assertNotIn(pts["shared"], pts["marks"])
        self.assertTrue(all(1024 <= p < len(ids) - 512 for p in pts["marks"]))

    def test_cap_clamped_to_16(self):
        ids = [10] * 1100 + [USER_ID] + [11] * 20000
        pts = dsv41_kind.restore_points(ids, USER_ID, SYS_ID, tail=512, least=1024, cap=64)
        total = len(pts.get("marks", [])) + (1 if "shared" in pts else 0) + (1 if "tail" in pts else 0)
        self.assertEqual(total, 16)

    def test_trailing_boundary_marker_excluded(self):
        ids = [10] * 1200 + [USER_ID] + [11] * 2500 + [USER_ID]
        pts = dsv41_kind.restore_points(ids, USER_ID, SYS_ID, tail=512, least=1024, cap=4)
        self.assertEqual(pts.get("shared"), 1200)
        self.assertNotIn(len(ids) - 1, pts.get("marks", []))
        self.assertEqual(
            dsv41_kind.restore_points([10] * 1200 + [USER_ID], USER_ID, SYS_ID, tail=512, least=1024, cap=4),
            {},
        )

    def test_restore_keys_filtering_and_explicit_pin_omits_shared(self):
        raw = {"marks": [3000, 1500, 3000, 0, -2, True, "bad"], "tail": 4000, "shared": 1200}
        self.assertEqual(
            dsv41_kind.restore_keys(raw),
            " marks=1500,3000 tail=4000 shared=1200",
        )
        self.assertEqual(
            dsv41_kind.restore_keys(raw, has_pin=True),
            " marks=1500,3000 tail=4000",
        )


class RestorePointWiringTests(unittest.TestCase):
    def _make_stub_engine(self, *, dsv41: bool, multi: int, special_ids=None):
        eng = object.__new__(StrataEngine)
        eng.gen = 1
        eng.dsv41_engine = dsv41
        eng.dsv41_multi = multi
        eng.batch = multi if multi > 1 else 0
        eng.hy4_engine = False
        eng.inkling_engine = False
        eng.ling32_engine = False
        eng.nemochonk_engine = False
        eng.muse_engine = False
        eng.split_engine = False
        eng.silence_s = 0
        eng.wlock = threading.Lock()
        eng.lines = queue.Queue()
        eng.last = {}
        eng.progress = None
        eng.progress_ms = 0
        eng.reused = 0
        eng.prefill_tok_s_mean = None
        eng.stat = {}
        eng.alive = lambda: True
        if special_ids is not None:
            eng._dsv41_special_ids = special_ids
        if multi > 1:
            eng.slot_busy = [False] * multi
            eng.slot_claims = set()
            eng.slot_releasing = set()
            eng.slot_live = [None] * multi
            eng.slot_used = [0.0] * multi
            eng.slot_held = [[] for _ in range(multi)]
            eng.slot_cv = threading.Condition()
            eng.slot_q = [queue.Queue() for _ in range(multi)]
            eng._dsv41_rids = {}
        return eng

    def test_sampling_keys_preserves_cvec_and_isolates_other_families(self):
        sampling = {
            "cvec_scale": 1.25,
            "cvec_start": 4,
            "cvec_gate": "think",
            "cvec_deadline": 128,
            "_dsv41_restore": {"marks": [1500, 2500], "tail": 3500, "shared": 1200},
        }
        dsv = StrataEngine.sampling_keys(sampling, dsv41=True)
        self.assertIn(" cvec_scale=1.25", dsv)
        self.assertIn(" cvec_start=4", dsv)
        self.assertIn(" cvec_gate=think", dsv)
        self.assertIn(" cvec_deadline=128", dsv)
        self.assertIn(" marks=1500,2500 tail=3500 shared=1200", dsv)

        plain = StrataEngine.sampling_keys(sampling, dsv41=False)
        self.assertIn(" cvec_scale=1.25", plain)
        self.assertNotIn("marks=", plain)
        self.assertNotIn("tail=", plain)
        self.assertNotIn("shared=", plain)

        for fam_flag in ("hy4", "inkling", "ling32", "split", "nemochonk", "muse"):
            other = StrataEngine.sampling_keys(sampling, dsv41=True, **{fam_flag: True})
            self.assertNotIn("marks=", other, fam_flag)
            self.assertNotIn("tail=", other, fam_flag)
            self.assertNotIn("shared=", other, fam_flag)

    def test_explicit_pin_wins_and_cvec_preserved_on_sampling_keys(self):
        sampling = {
            "cvec_scale": 0.5,
            "strata_prefix": {"tokens": 512},
            "_dsv41_restore": {"marks": [1500], "tail": 3500, "shared": 1200},
        }
        got = StrataEngine.sampling_keys(sampling, dsv41=True)
        self.assertIn(" cvec_scale=0.5", got)
        self.assertIn(" pin=512", got)
        self.assertIn(" marks=1500 tail=3500", got)
        self.assertNotIn("shared=", got)

    def test_with_restore_points_strips_client_key_and_respects_pin(self):
        ids = [10] * 1200 + [USER_ID] + [11] * 3000
        # Client-supplied _dsv41_restore is always stripped when disabled or missing turn ids.
        self.assertNotIn(
            "_dsv41_restore",
            dsv41_kind.with_restore_points(ids, {"_dsv41_restore": {"shared": 42}}, None),
        )
        self.assertNotIn(
            "_dsv41_restore",
            dsv41_kind.with_restore_points(
                ids,
                {"_dsv41_restore": {"shared": 42}},
                (USER_ID, SYS_ID),
                env={"STRATA_DS4_RESTORE_POINTS": "0"},
            ),
        )
        # Explicit strata_prefix suppresses inferred shared.
        pinned = dsv41_kind.with_restore_points(
            ids,
            {"strata_prefix": {"tokens": 512}, "_dsv41_restore": {"shared": 42}},
            (USER_ID, SYS_ID),
            env={"STRATA_DS4_RESTORE_POINTS": "6", "STRATA_DS4_RESTORE_TAIL": "512"},
        )
        self.assertNotIn("shared", pinned["_dsv41_restore"])
        self.assertEqual(pinned["_dsv41_restore"]["tail"], len(ids) - 512)

    def test_strata_engine_generate_solo_and_multislot_emit_and_isolate(self):
        ids = [10] * 1200 + [USER_ID] + [11] * 3000
        env = {"STRATA_DS4_RESTORE_POINTS": "4", "STRATA_DS4_RESTORE_TAIL": "512"}

        with mock.patch.dict(os.environ, env, clear=False):
            # Solo dsv41 emits computed restore points + cvec and strips untrusted client key.
            solo = self._make_stub_engine(dsv41=True, multi=0, special_ids=(USER_ID, SYS_ID))
            stdin = io.StringIO()
            solo.proc = type("Proc", (), {"stdin": stdin})()
            solo.lines.put("T 65")
            solo.lines.put("DONE 1 3 1.0 1.0 stop 0 0 0 0 0")
            list(
                solo.generate(
                    ids,
                    16,
                    {"cvec_scale": 1.0, "_dsv41_restore": {"shared": 42}},
                    threading.Event(),
                )
            )
            line_solo = stdin.getvalue().strip()
            self.assertIn(" cvec_scale=1.0", line_solo)
            self.assertIn(" shared=1200", line_solo)
            self.assertNotIn("shared=42", line_solo)
            self.assertIn(f" tail={len(ids) - 512}", line_solo)
            self.assertNotIn("rid=", line_solo)

            # Solo dsv41 with explicit strata_prefix omits inferred shared=.
            solo_pin = self._make_stub_engine(dsv41=True, multi=0, special_ids=(USER_ID, SYS_ID))
            stdin_pin = io.StringIO()
            solo_pin.proc = type("Proc", (), {"stdin": stdin_pin})()
            solo_pin.lines.put("T 65")
            solo_pin.lines.put("DONE 1 3 1.0 1.0 stop 0 0 0 0 0")
            list(solo_pin.generate(ids, 16, {"strata_prefix": {"tokens": 512}}, threading.Event()))
            line_pin = stdin_pin.getvalue().strip()
            self.assertIn(" pin=512", line_pin)
            self.assertNotIn("shared=", line_pin)

            # Non-dsv41 engine ignores restore points completely.
            non_ds = self._make_stub_engine(dsv41=False, multi=0, special_ids=(USER_ID, SYS_ID))
            stdin_non_ds = io.StringIO()
            non_ds.proc = type("Proc", (), {"stdin": stdin_non_ds})()
            non_ds.lines.put("T 65")
            non_ds.lines.put("DONE 1 3 1.0 1.0 stop 0 0 0 0 0")
            list(non_ds.generate(ids, 16, {"_dsv41_restore": {"shared": 42}}, threading.Event()))
            line_non_ds = stdin_non_ds.getvalue().strip()
            self.assertNotIn("marks=", line_non_ds)
            self.assertNotIn("tail=", line_non_ds)
            self.assertNotIn("shared=", line_non_ds)

            # Multi-slot dsv41 (--parallel N) emits restore keys + cvec alongside rid=.
            multi = self._make_stub_engine(dsv41=True, multi=2, special_ids=(USER_ID, SYS_ID))
            sent = []

            def fake_send(born, cmd):
                sent.append((born, cmd))
                multi.slot_q[0].put("T 1 65")
                multi.slot_q[0].put("DONE 1 1 3 1.0 1.0 stop 0 0 0 0 0")

            multi._send_for = fake_send
            list(multi.generate(ids, 16, {"cvec_scale": 0.75}, threading.Event()))
            self.assertEqual(len(sent), 1)
            self.assertIn(" cvec_scale=0.75", sent[0][1])
            self.assertIn(" shared=1200", sent[0][1])
            self.assertIn(" rid=1 ", sent[0][1])


if __name__ == "__main__":
    unittest.main()
