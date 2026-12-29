#!/usr/bin/env python3
"""route_hooks_serve_test.py - the routing research hooks (STRATA_DBG_FEAT, STRATA_DBG_ROUTE_OVERRIDE) in `strata-generate --serve`.

  python route_hooks_serve_test.py STRATA_GENERATE [--k 8] -- MODEL_ARGS...

MODEL_ARGS are the engine's model and placement arguments (for example --native model.gguf --kv int8 --expert-cache auto); the test
adds --serve and its own --prompt-cache / --short-read / --batch.  Needs a model and a GPU, so it is not registered with ctest; without arguments it
prints SKIPPED and exits 0.  --k is the model's experts per token (the dump records do not carry it).

Checks (each prints ok / FAIL; the exit code is the number of failures):
  1. a hook with --batch 1 is refused at start-up: exit 2 and the message of route_hooks::mode_conflict
  2. a hook with --serve and the default prompt cache is refused at start-up: exit 2 and the message
  2b. a hook with --serve, --prompt-cache 0 and the default short reads is refused at start-up: exit 2 and the message
  3. a dump of two requests to one process (--prompt-cache 0 --short-read 0): both DONE, exit 0 at QUIT, both requests wrote
     records for every layer, and every layer's second record starts where its first ends (positions run on across requests).
     The second request has 64 ids, no more than the default --short-read: with short reads on it would not reach the prefill
  4. an override file made from that dump, the same two requests: both DONE, "M of M in all" after the second, exit 0 at QUIT
  5. the same file, only the first request, then QUIT: exit 1 and "records were never applied" on stderr
  6. an override file made from the first request's records only, two requests: the second prefill says
     "0 records applied by this prefill", exit 0 at QUIT
  7. an override file that does not exist: the request answers ERR with the reason and the server ends with exit 1 (a prompt
     read that fails ends --serve at once, so the check when the engine ends never runs)
  8. a STRATA_DBG_FEAT path that cannot be written (a directory): the request answers ERR
"""
import os
import struct
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

READY_TIMEOUT_S = float(os.environ.get("ROUTE_HOOKS_READY_TIMEOUT_S", 30 * 60))
GEN_TIMEOUT_S = float(os.environ.get("ROUTE_HOOKS_GEN_TIMEOUT_S", 45 * 60))
QUIT_WAIT_S = 300
NEW_TOKENS = 4
REQ_A = list(range(1000, 1128))   # 128 ids: one chunk on the usual layouts
REQ_B = list(range(2000, 2064))   # 64 ids
MSG_BATCH = ("strata generate: STRATA_DBG_FEAT: the routing research hooks count positions once per process and do not run with "
             "--batch/--slots")
MSG_CACHE = ("strata generate: STRATA_DBG_ROUTE_OVERRIDE: the routing research hooks need --prompt-cache 0 with --serve (a cached "
             "prefix skips the prefill, and its positions would not be counted)")
MSG_SHORT = ("strata generate: STRATA_DBG_FEAT: the routing research hooks need --short-read 0 with --serve (a short part of a prompt "
             "is read through the verify windows, not the prefill, and its positions would not be counted)")

fails = 0


def check(ok, what):
    global fails
    print(f"  {what:<100} {'ok' if ok else 'FAIL'}")
    if not ok:
        fails += 1


def run(engine, model_args, extra, env_extra, requests, on_end=None):
    """One engine start: wait for READY, send each GEN (on_end() after each answer), then QUIT.  Returns (rc, stdout lines, stderr lines, per-request DONE/ERR)."""
    env = dict(os.environ)
    env.update(env_extra)
    p = subprocess.Popen([engine] + model_args + ["--serve"] + extra, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         stderr=subprocess.PIPE, text=True, env=env, bufsize=1)
    out, err = [], []

    def pump(pipe, sink):
        for line in pipe:
            sink.append(line.rstrip("\n"))

    threads = [threading.Thread(target=pump, args=(p.stdout, out), daemon=True),
               threading.Thread(target=pump, args=(p.stderr, err), daemon=True)]
    for th in threads:
        th.start()
    ends = []
    deadline = time.time() + READY_TIMEOUT_S
    while time.time() < deadline and p.poll() is None and not any(ln.startswith("READY") for ln in out):
        time.sleep(0.5)
    if p.poll() is None and any(ln.startswith("READY") for ln in out):
        seen = 0
        for ids in requests:
            p.stdin.write(f"GEN {NEW_TOKENS} " + ",".join(map(str, ids)) + "\n")
            p.stdin.flush()
            end, deadline = None, time.time() + GEN_TIMEOUT_S
            while end is None and time.time() < deadline and p.poll() is None:
                for ln in out[seen:]:
                    seen += 1
                    if ln.startswith("DONE") or ln.startswith("ERR"):
                        end = ln
                        break
                time.sleep(0.2)
            ends.append(end)
            if on_end is not None:
                on_end()
            if end is None or end.startswith("ERR"):
                break
        try:
            p.stdin.write("QUIT\n")
            p.stdin.flush()
            p.stdin.close()
        except (BrokenPipeError, OSError):
            pass
    try:
        p.wait(timeout=QUIT_WAIT_S)
    except subprocess.TimeoutExpired:
        p.kill()
        p.wait(timeout=30)
    for th in threads:
        th.join(timeout=10)
    return p.returncode, out, err, ends


def parse_dump(data, k):
    """STRATA_DBG_FEAT records without router inputs: int32 layer, position, T, flag; T x K u16 ids; T x K bf16 weights.
    None when the bytes do not end at a record's end or a record has router inputs (STRATA_DBG_FEAT_LAYERS is none here)."""
    recs, off = [], 0
    while off < len(data):
        if off + 16 > len(data):
            return None
        layer, pos, t, flag = struct.unpack_from("<4i", data, off)
        off += 16
        n = t * k
        if flag or t <= 0 or off + 4 * n > len(data):
            return None
        ids = struct.unpack_from(f"<{n}H", data, off)
        off += 2 * n
        w16 = struct.unpack_from(f"<{n}H", data, off)
        off += 2 * n
        w = [struct.unpack("<f", struct.pack("<I", b << 16))[0] for b in w16]
        recs.append((layer, pos, t, list(ids), w))
    return recs


def write_override(path, recs):
    with open(path, "wb") as f:
        for layer, pos, t, ids, w in recs:
            f.write(struct.pack("<3i", layer, pos, t))
            f.write(struct.pack(f"<{len(ids)}i", *ids))
            f.write(struct.pack(f"<{len(w)}f", *w))


def main():
    argv = sys.argv[1:]
    if not argv or "--" not in argv:
        print("SKIPPED: route_hooks_serve_test needs STRATA_GENERATE and the model arguments after --")
        return 0
    sep = argv.index("--")
    engine, opts, model_args = argv[0], argv[1:sep], argv[sep + 1:]
    k = int(opts[opts.index("--k") + 1]) if "--k" in opts else 8
    cache0 = ["--prompt-cache", "0", "--short-read", "0"]
    with tempfile.TemporaryDirectory(prefix="route_hooks_serve_") as td:
        d = Path(td)
        dump, ovr_both, ovr_first = d / "dump.bin", d / "override_both.bin", d / "override_first.bin"
        feat = {"STRATA_DBG_FEAT": str(dump), "STRATA_DBG_FEAT_LAYERS": "-1"}

        rc, _, err, _ = run(engine, model_args, cache0 + ["--batch", "1"], feat, [])
        check(rc == 2 and MSG_BATCH in err, f"1. hook with --batch 1: exit 2 and the message (rc {rc})")
        rc, _, err, _ = run(engine, model_args, [], {"STRATA_DBG_ROUTE_OVERRIDE": str(ovr_both)}, [])
        check(rc == 2 and MSG_CACHE in err, f"2. hook with --serve and the prompt cache on: exit 2 and the message (rc {rc})")
        rc, _, err, _ = run(engine, model_args, ["--prompt-cache", "0"], feat, [])
        check(rc == 2 and MSG_SHORT in err, f"2b. hook with --serve and the short reads on: exit 2 and the message (rc {rc})")

        sizes = []   # the dump's size after each answer: the records each request wrote (the dump is flushed per record)
        rc, _, err, ends = run(engine, model_args, cache0, feat, [REQ_A, REQ_B],
                               on_end=lambda: sizes.append(dump.stat().st_size if dump.exists() else 0))
        done = len(ends) == 2 and all(e and e.startswith("DONE") for e in ends)
        data = dump.read_bytes() if dump.exists() else b""
        recs = parse_dump(data, k)
        first = parse_dump(data[:sizes[0]], k) if sizes else []
        whole = recs is not None and first is not None   # a dump cut inside a record after a request is a failure, not a crash
        recs, first = recs or [], first or []
        by_layer = {}
        for r in recs:
            by_layer.setdefault(r[0], []).append(r)
        run_on = bool(by_layer) and all(v[0][1] == 0 and all(v[i + 1][1] == v[i][1] + v[i][2] for i in range(len(v) - 1))
                                        for v in by_layer.values())
        second = recs[len(first):]   # the second request's records: every layer, none at position 0
        second_on = bool(first) and bool(second) and {r[0] for r in second} == set(by_layer) and all(r[1] > 0 for r in second)
        check(whole and done and rc == 0 and run_on and second_on,
              f"3. dump of two requests: both DONE, exit 0, positions run on ({len(first)} + {len(recs) - len(first)} records, "
              f"{'whole' if whole else 'cut inside a record'}, rc {rc})")
        if not whole or not first or len(first) == len(recs):
            print("  (no dump of two requests: checks 4-6 cannot run)")
            return fails + 3
        write_override(ovr_both, recs)
        write_override(ovr_first, first)
        ovr = lambda p: {"STRATA_DBG_ROUTE_OVERRIDE": str(p)}

        rc, _, err, ends = run(engine, model_args, cache0, ovr(ovr_both), [REQ_A, REQ_B])
        done = len(ends) == 2 and all(e and e.startswith("DONE") for e in ends)
        all_in = any(ln.endswith(f"{len(recs)} of {len(recs)} in all") for ln in err)
        check(done and rc == 0 and all_in, f"4. override of both requests: both DONE, {len(recs)} of {len(recs)} in all, exit 0 (rc {rc})")

        rc, _, err, ends = run(engine, model_args, cache0, ovr(ovr_both), [REQ_A])
        unused = any("records were never applied" in ln for ln in err)
        check(rc == 1 and unused, f"5. override of both requests, only the first sent: exit 1, records never applied (rc {rc})")

        rc, _, err, ends = run(engine, model_args, cache0, ovr(ovr_first), [REQ_A, REQ_B])
        done = len(ends) == 2 and all(e and e.startswith("DONE") for e in ends)
        lines = [ln for ln in err if "applied by this prefill" in ln]
        second_none = len(lines) >= 2 and lines[-1].startswith("route override: 0 records applied by this prefill")
        check(done and rc == 0 and second_none,
              f"6. override of the first request only: second prefill applies 0, exit 0 ({len(first)} records, rc {rc})")

        rc, _, err, ends = run(engine, model_args, cache0, ovr(d / "no_such_file.bin"), [REQ_A])
        refused = len(ends) == 1 and bool(ends[0]) and ends[0].startswith("ERR")
        check(refused and "STRATA_DBG_ROUTE_OVERRIDE: the file cannot be read" in ends[0] and rc == 1,
              f"7. override file that does not exist: ERR with the reason, exit 1 (rc {rc})")
        rc, _, err, ends = run(engine, model_args, cache0, {"STRATA_DBG_FEAT": str(d), "STRATA_DBG_FEAT_LAYERS": "-1"}, [REQ_A])
        check(len(ends) == 1 and bool(ends[0]) and ends[0].startswith("ERR"), f"8. STRATA_DBG_FEAT path that cannot be written: ERR (rc {rc})")
    return fails


if __name__ == "__main__":
    sys.exit(main())
