#!/usr/bin/env python3
"""Check source headers, attribution paths, public text and repository hooks."""
import argparse
import hashlib
import json
import posixpath
import re
import subprocess
import sys
import tempfile
from pathlib import Path

BASE = "5a390ff9c9b4091b4dfa290328e0588fcdf18537"
# External PR squash messages retained in the published history.
INHERITED_SQUASH_COMMITS = {
    b"2206c098a56b9dcdb47e3d959292c01490e6fdc2",  # PR #88
    b"8537e2a2f7f0508a6e3c1de2a4dad437e3f613ce",  # PR #87
    b"fab18aa638c57b4daef664b8fe01c145103aa6b6",  # PR #83
    b"f6361360f4c7030bbbcdf8e28dd3c5bee02879b5",  # PR #92
}
ROOT = Path(__file__).resolve().parents[2]
BASELINE = ROOT / "downstream/gates/upstream-0243-license-baseline.json"
BASELINE_SHA256 = "a53ff26c9f4504978dd0d4ed61a137ee2fc9e4dce86bc6373ffafdafd1d7f346"
NOTICE_SHA256 = "89f47613211d98fb927a267b147ac12bc71712f250dde14eb5f1c8aa34449f01"
MAYA = "third_party/project-maya/"
DIGEST = "574cffb7c57769a9271043ac0c2b07c5e7e7621cfb81081b901d8981e791d121"
SOURCE = {".py", ".cpp", ".cc", ".c", ".cu", ".cuh", ".h", ".hpp", ".hh", ".hip", ".mm", ".metal", ".rs", ".js", ".tsx", ".ts", ".sh", ".cmake", ".inl", ".inc", ".mjs", ".go", ".swift"}
REF = re.compile(r"(?<![\w./-])(?:engine/)?third_party/(?:[\w.+-]+/)+(?:NOTICE|LICENSE)(?:[.\-][\w.-]+)?")
UPSTREAM_TRACES = re.compile(
    r"Co-Authored-By\s*:|via\s+Голова|Created with Perplexity|\b(?:Claude|Codex|Antigravity|Orca)\b", re.IGNORECASE
)
TRACES = re.compile(
    UPSTREAM_TRACES.pattern
    + r"|\b(?:generated|written|created|assisted)\s+(?:by|with)\s+(?:an?\s+)?(?:AI|Perplexity)\b"
    + r"|\b(?:Perplexity|ChatGPT|Copilot|GPT-\d+(?:\.\d+)*|AI[- ]generated)\b", re.IGNORECASE
)
SPDX = re.compile(r"SPDX-License-" r"Identifier:\s*([^\r\n*]+)", re.IGNORECASE)
RESTRICTED = re.compile(r"Project Maya Attribution" + r" License|(?<!zero )MITNC-1\.0|GNU (?:Affero |Lesser )?General Public License|"
                        r"licensed under (?:the )?(?:Apache|GPL|BSD|MPL|AGPL)|"
                        r"^\s*(?:[/#* -]+\s*)?(?:BSD(?:-\d-Clause)?|Apache|Mozilla Public|Proprietary) License", re.IGNORECASE | re.MULTILINE)


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def load_baseline():
    raw = BASELINE.read_bytes()
    if hashlib.sha256(raw).hexdigest() != BASELINE_SHA256:
        raise ValueError("unreviewed license baseline")
    lock = json.loads(raw)
    if "README.md" in lock["files"]:
        raise ValueError("product README cannot be exempt")
    if lock["upstream"] != BASE:
        raise ValueError("wrong upstream revision")
    return lock["files"]


def inherited_finding(lock, name, raw, reason):
    return lock.get(name) == {"reason": reason, "sha256": hashlib.sha256(raw).hexdigest()}


def commit_markers():
    # Inspect every branch merged since the upstream release.
    records = git("log", "-z", "--format=%H%x00%an %ae %cn %ce %B", BASE+"..HEAD").split(b"\0")
    for sha, body in zip(records[:-1:2], records[1::2], strict=True):
        if sha not in INHERITED_SQUASH_COMMITS and TRACES.search(body.decode("utf8", "replace")):
            yield sha.decode("ascii")


def problems(name, data, files, changed=True, added=None):
    path = Path(name)
    if changed and (path.suffix.lower() in SOURCE or path.name == "CMakeLists.txt"):
        comments = [line for line in (data.splitlines() if added is None else added) if re.search(r"//|^\s*(?:#\s|/\*|\* )", line)
                    and (TRACES.search(line) or re.search(r"[\u2014\u00ab\u00bb]", line))]
        if comments:
            yield "source marker or punctuation"
    if re.search(r"project\s+maya\s+attribution\s+license", data, re.IGNORECASE):
        yield "restricted attribution"
    if path.suffix.lower() in SOURCE or path.name == "CMakeLists.txt":
        for tag in SPDX.findall(data):
            if tag.strip(" .\t/") not in {"MIT", "MIT OR Apache-2.0"}:
                yield "license " + tag[:90]
        header = "\n".join(line for line in data[:5000].splitlines() if
                           re.match(r"^\s*(?:[/#*]|GNU |Licensed |Copyright|Apache|BSD|MITNC)", line, re.IGNORECASE))
        if RESTRICTED.search(header):
            yield "restricted source"
    public = (name.startswith(("downstream/legal/", "downstream/docs/"))
              or path.name.upper().startswith(("README", "NOTICE", "THIRD_PARTY_LICENSES", "LICENSE"))
              or (changed and path.suffix.lower() in {".md", ".rst", ".html", ".txt", ".adoc"}))
    if public:
        if changed and any(c in data for c in "\u2014\u00ab\u00bb"):
            yield "public punctuation"
        if (TRACES if changed else UPSTREAM_TRACES).search(data):
            yield "public marker"
    if "third_party/" not in data:
        return
    # Markdown links resolve relative to the document. Attribution paths in prose
    # are repository-relative or relative to the engine subtree.
    for target in re.findall(r"\]\(<?([^)\s>]*third_party/[^)\s>]+)", data if public else ""):
        if "://" in target:
            continue
        dest = target.split("#")[0]
        ref = posixpath.normpath(dest[1:] if dest.startswith("/") else (path.parent / dest).as_posix())
        if ref not in files and not any(item.startswith(ref + "/") for item in files):
            yield "missing link " + target
    refs = set(REF.findall(data))
    if changed:
        delta = data if public or added is None else "\n".join(added)
        refs.update(re.findall(r"(?<![\w./(-])(?:engine/)?third_party/[\w.+/-]+", delta))
    for ref in refs:
        ref = ref.rstrip("./")
        if {ref, "engine/" + ref} & files:
            continue
        if any(item.startswith((ref + "/", "engine/" + ref + "/")) for item in files):
            continue
        yield "missing " + ref


def check_render():
    with tempfile.TemporaryDirectory() as temp:
        stage = Path(temp) / "release"
        subprocess.run([sys.executable, str(ROOT / "downstream/legal/render.py"), str(stage)], check=True)
        for name in ("LICENSE", "NOTICE", "THIRD_PARTY_LICENSES.md"):
            text = (stage/name).read_text()
            if (text != (ROOT/name).read_text() or "{{" in text or TRACES.search(text)
                    or any(c in text for c in "\u2014\u00ab\u00bb")):
                raise ValueError("invalid release text " + name)
        credits = ("Copyright (c) 2026 Niko1221 and the Strata contributors\n"
                   "Copyright (c) 2026 Alexey Fateev (alesha-pro)")
        original = git("show", BASE + ":LICENSE").decode()
        if (stage/"LICENSE").read_text() != original.replace(credits.splitlines()[0], credits):
            raise ValueError("invalid MIT grant or credits")
        if "alesha-pro/Tundra" not in (stage/"NOTICE").read_text():
            raise ValueError("wrong repository")
        for name in ("LICENSE", "NOTICE.md"):
            if (stage/MAYA/name).read_bytes() != (ROOT/MAYA/name).read_bytes():
                raise ValueError("missing or altered Maya credit")


def audit(strict):
    tracked = git("ls-files", "-z", "--cached", "--others", "--exclude-standard").decode().split("\0")
    files = {n for n in tracked if n and (ROOT/n).is_file() and not (ROOT/n).is_symlink()}
    lock = load_baseline()
    changed = set(git("diff", "--no-renames", "--name-only", "-z", BASE).decode().split("\0"))
    original = set(git("ls-tree", "-rz", "--name-only", BASE).decode().split("\0"))
    errors = ["symlink " + n for n in tracked if n and (ROOT/n).is_symlink()]
    inherited = []
    for name in sorted(files):
        raw = (ROOT/name).read_bytes()
        if name in lock and hashlib.sha256(raw).hexdigest() != lock[name]["sha256"]:
            errors.append("modified upstream exception " + name)
        if b"\x00" in raw[:8192]:
            continue
        edited = name == "README.md" or name in changed or name not in original
        added = None
        if edited and name in original and (Path(name).suffix.lower() in SOURCE or Path(name).name == "CMakeLists.txt"):
            patch = git("diff", "--no-ext-diff", "--unified=0", BASE, "--", name)
            added = [line[1:] for line in patch.decode("utf8", "replace").splitlines() if line.startswith("+")]
        for reason in problems(name, raw.decode("utf8", "replace"), files, edited, added):
            legacy = not edited and inherited_finding(lock, name, raw, reason)
            (inherited if legacy else errors).append(f"{name}: {reason}")
    for name in (MAYA + "LICENSE", MAYA + "NOTICE.md", "LICENSE", "NOTICE", "THIRD_PARTY_LICENSES.md", "README.md"):
        if name not in files or not (ROOT/name).read_bytes().strip():
            errors.append("missing " + name)
    if MAYA + "LICENSE" in files and hashlib.sha256((ROOT/MAYA/"LICENSE").read_bytes()).hexdigest() != DIGEST:
        errors.append("Maya MIT text changed")
    if MAYA + "NOTICE.md" in files and hashlib.sha256((ROOT/MAYA/"NOTICE.md").read_bytes()).hexdigest() != NOTICE_SHA256:
        errors.append("Maya notice changed")
    for hook in ("tools/check_no_ggml.py", "tools/check_no_mmq.py"):
        if hook not in files or (ROOT/hook).read_bytes() != git("show", BASE + ":" + hook):
            errors.append("missing or changed hook " + hook)
    markers = list(commit_markers())
    errors.extend("commit marker " + sha for sha in markers)
    print(f"files={len(files)} inherited={len(inherited)} commit_markers={len(markers)} errors={len(errors)}")
    for note in inherited:
        print("UPSTREAM", note)
    for error in errors:
        print("FAIL", error)
    return bool(errors or (strict and inherited))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--strict-all", "--strict-tree", action="store_true", help="fail even on inherited public names and dpct")
    parser.add_argument("--binary", type=Path, help="also run the MMQ binary check")
    args = parser.parse_args()
    failed = audit(args.strict_all)
    if not failed:
        check_render()
        subprocess.run([sys.executable, "tools/check_no_ggml.py", "--sources"], cwd=ROOT, check=True)
        if args.binary:
            subprocess.run([sys.executable, "tools/check_no_ggml.py", "--nm", "nm", "--tool-timeout", "600",
                            str(args.binary.resolve())], cwd=ROOT, check=True)
            subprocess.run([sys.executable, "tools/check_no_mmq.py", "--tool-timeout", "600", "--nm", "nm", "--cuobjdump", "cuobjdump",
                            str(args.binary.resolve())], cwd=ROOT, check=True)
        else:
            print("Binary scan pending (--binary PATH)")
    sys.exit(int(failed))
