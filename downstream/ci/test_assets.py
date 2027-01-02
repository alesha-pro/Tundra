import json
from xml.etree import ElementTree as ET

import pytest
import validate


def test_valid():
    validate.main()


def test_preview_tagline():
    root = validate.HERE.parents[1]
    tagline = json.loads((root / "brand/brand.json").read_text())["tagline"]
    for path in ("README.md", "downstream/docs/README.tundra.md"):
        page = (root / path).read_text(encoding="utf-8")
        lines = [
            line.split(">", 1)[1].split("<", 1)[0]
            for line in page.splitlines()
            if line.startswith('<h3 align="center">')
        ]
        assert " ".join(lines) == tagline
    svg = (validate.ASSETS / "tundra-social-preview.svg").read_text()
    assert f"<title>Tundra. {tagline}</title>" in svg
    stale = svg.replace(f'aria-label="{tagline}"', 'aria-label="Old"')
    with pytest.raises(ValueError, match="preview labels"):
        validate.artwork(stale, "social-preview")


def test_wordmark_geometry_and_transparency():
    shapes = []
    for theme in ("light", "dark"):
        key = f"wordmark-{theme}"
        svg = (validate.ASSETS / f"tundra-{key}.svg").read_text()
        root = ET.fromstring(svg)
        assert len(root.findall(".//{*}path")) == 11
        shapes.append(
            [
                (
                    node.tag,
                    {
                        k: v
                        for k, v in node.items()
                        if k != "fill"
                    },
                )
                for node in root.iter()
            ]
        )
        background = '<rect x="0" y="0" width="1184" height="256" fill="#0B1220"/>'
        with pytest.raises(ValueError, match="wordmark background"):
            validate.artwork(svg.replace("</svg>", background + "</svg>"), key)
    assert shapes[0] == shapes[1]


@pytest.mark.parametrize(
    "needle",
    ["<script/>", '<image href="https://example.invalid"/>', "<text>Tundra</text>"],
)
def test_no_external(needle):
    text = (validate.ASSETS / "tundra-mark-dark.svg").read_text()
    with pytest.raises(ValueError):
        validate.artwork(text.replace("</svg>", needle + "</svg>"), "mark-dark")


@pytest.mark.parametrize(
    "old,new",
    [
        ("SpillGate", "all"),
        ("contents: read", "contents: write"),
        ("ubuntu-24.04", "self-hosted"),
    ],
)
def test_required_checks(old, new):
    text = (validate.HERE / "tundra-ci.yml").read_text()
    with pytest.raises(ValueError):
        validate.workflow(text.replace(old, new), False)


def test_contrast_is_enforced():
    """A facet that fades into the page fails, whatever the theme says."""
    theme = validate.THEMES["light"]
    for key in ("wordmark-light", "mark-light"):
        svg = (validate.ASSETS / f"tundra-{key}.svg").read_text()
        with pytest.raises(ValueError, match="mark colors"):
            validate.artwork(svg.replace(theme["ice"], "#BAE6FD"), key)
    with pytest.raises(ValueError, match="WCAG contrast"):
        validate.check_contrast("probe", "#FFFFFF", [("ice", "#BAE6FD", validate.GRAPHIC)])
    with pytest.raises(ValueError, match="WCAG contrast"):
        validate.check_contrast("probe", "#FFFFFF", [("text", theme["ice"], validate.TEXT)])


def test_product_colors_match_the_artwork():
    root = validate.HERE.parents[1]
    palette = json.loads((root / "brand/brand.json").read_text())["palette"]
    light = validate.THEMES["light"]
    assert palette == {
        "background": light["canvas"],
        "foreground": light["ink"],
        "accent": light["accent"],
    }
    tokens = (root / "terminal/serve/web/tokens.css").read_text(encoding="utf-8")
    favicon = (root / "terminal/serve/web/favicon.svg").read_text(encoding="utf-8")
    for color in (light["canvas"], light["ink"], light["accent"], light["ice"]):
        assert color.lower() in tokens.lower(), color
    assert validate.BRAND["tile"]["surface"] in favicon


def test_nightly_workflow_and_docker_smoke(tmp_path):
    import os
    import subprocess

    root = validate.HERE.parents[1]
    nightly_path = root / ".github/workflows/nightly.yml"
    text = nightly_path.read_text(encoding="utf-8")
    validate.nightly_workflow(text)
    for old, new in (
        ("branches: [main]", "branches: [main]\n    paths-ignore: ['docs/**']"),
        ("github.event_name == 'push' || ", ""),
        ("needs.docker-smoke.outputs.main_sha == github.sha", "true"),
        ("cancel-in-progress: false", "cancel-in-progress: true"),
        ("contents: read", "contents: write"),
        ("--ceiling 2.34", "--ceiling 2.35"),
        ("libssl-dev", ""),
        ("Get-FileHash", "true"),
        ("      - windows\n", ""),
        ("github.ref == 'refs/heads/main'", "true"),
        ("docker_smoke_linux.sh", "true"),
        ("publish_nightly.sh", "true"),
        ("tundra-nightly-publish", "tundra-nightly-${{ github.ref }}"),
        ("full_pair == 'true'", "true"),
    ):
        with pytest.raises(ValueError):
            validate.nightly_workflow(text.replace(old, new))

    pub_script = validate.HERE / "publish_nightly.sh"
    assert pub_script.is_file()
    assert os.access(pub_script, os.X_OK)
    subprocess.run(["bash", "-n", str(pub_script)], check=True)

    script = validate.HERE / "docker_smoke_linux.sh"
    assert script.is_file()
    assert os.access(script, os.X_OK)
    subprocess.run(["bash", "-n", str(script)], check=True)
    archive = tmp_path / "tundra-0.3.0-linux-x86_64-cuda12.8.tar.gz"
    archive.write_bytes(b"")
    done = subprocess.run([str(script), str(archive), "--dry-run"], check=True, capture_output=True, text=True)
    assert "DRY RUN: docker run" in done.stdout
    assert "nvidia/cuda:12.8.1-runtime-ubuntu22.04" in done.stdout
    script_text = script.read_text(encoding="utf-8")
    for required in ("tokenizers==", "import tokenizers", "bin/tundra --version", "ldd", "libcudart.so.12"):
        assert required in script_text


@pytest.mark.skipif(__import__("os").name == "nt", reason="Linux workflow commands")
@pytest.mark.parametrize("event", ["push", "schedule", "workflow_dispatch"])
def test_nightly_plan_and_release_assets(tmp_path, event):
    """Run the workflow's plan and packaging steps with three stand-in build artifacts."""
    import hashlib
    import os
    import subprocess
    import yaml

    root = validate.HERE.parents[1]
    jobs = yaml.load((root / ".github/workflows/nightly.yml").read_text(), Loader=yaml.BaseLoader)["jobs"]
    output = tmp_path / "plan"
    plan = next(s["run"] for s in jobs["plan"]["steps"] if s.get("id") == "plan")
    subprocess.run(["bash", "-e", "-c", plan], cwd=root, check=True,
                   env=dict(os.environ, GITHUB_OUTPUT=str(output), EVENT_NAME=event,
                            REQ_GEOMETRY="both" if event == "workflow_dispatch" else ""))
    values = dict(line.split("=", 1) for line in output.read_text().splitlines())
    version = values["version"]
    base = json.loads((root / "brand/brand.json").read_text())["version"]
    assert version.rpartition(".")[0] == base and version.rpartition(".")[2].isdigit()
    assert values["full_pair"] == "true"
    matrix = json.loads(values["matrix"])
    assert {leg["geometry"] for leg in matrix} == {"q4_lite", "flash_next"}

    def artifact(name, suffix):
        folder = tmp_path / "nightly-artifacts" / name
        folder.mkdir(parents=True)
        archive = folder / f"tundra-{version}-{suffix}"
        archive.write_bytes(name.encode())
        (folder / "SHA256SUMS").write_text(f"{hashlib.sha256(name.encode()).hexdigest()}  {archive.name}\n")

    for leg in matrix:
        artifact(leg["artifact"], "linux-x86_64-cuda12.8.tar.gz")
    artifact(jobs["windows"]["steps"][-1]["with"]["name"], "windows-x86_64-cuda12.8.zip")
    prepare = next(s["run"] for s in jobs["publish"]["steps"] if "sha256sum" in s.get("run", ""))
    subprocess.run(["bash", "-c", prepare], cwd=tmp_path, check=True, env=dict(os.environ, NIGHTLY_VERSION=version))
    sums = (tmp_path / "release-assets/SHA256SUMS").read_text()
    assert {line.split()[1] for line in sums.splitlines()} == {
        f"tundra-{version}-q4_lite-linux-x86_64-cuda12.8.tar.gz",
        f"tundra-{version}-flash_next-linux-x86_64-cuda12.8.tar.gz",
        f"tundra-{version}-windows-x86_64-cuda12.8.zip",
    }


@pytest.mark.skipif(__import__("os").name == "nt", reason="POSIX shell test for publish_nightly.sh")
def test_publish_nightly_create_replace_and_rollback(tmp_path):
    """P1-2: test creation, same-day/next-day replacement, and verified rollback on upload/cleanup/ref failures."""
    import hashlib
    import os
    from pathlib import Path
    import shutil
    import subprocess
    import sys
    import yaml

    root = validate.HERE.parents[1]
    jobs = yaml.load((root / ".github/workflows/nightly.yml").read_text(), Loader=yaml.BaseLoader)["jobs"]
    read_tip = next(s["run"] for s in jobs["docker-smoke"]["steps"] if s.get("id") == "tip")
    publish = jobs["publish"]["steps"][-1]["run"]
    term_dir = str(root / "terminal")
    if term_dir not in sys.path:
        sys.path.insert(0, term_dir)
    from strata_cli import updater

    state_dir = tmp_path / "gh-state"
    state_dir.mkdir()
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()

    # Stateful mock `gh` supporting `api` (refs/tags & releases/tags) and `release` (create/view/upload/download/delete-asset/edit/delete).
    fake_gh = bin_dir / "gh"
    fake_gh.write_text(
        f"#!{sys.executable}\n"
        "import json, os, shutil, sys\n"
        "from pathlib import Path\n"
        "STATE = Path(os.environ['MOCK_GH_STATE'])\n"
        "FAIL_TAGS = [t for t in os.environ.get('MOCK_GH_FAIL_ON', '').split(',') if t]\n"
        "def maybe_fail(tag, code=1):\n"
        "    marker = STATE / f'fail_consumed_{tag}'\n"
        "    if tag in FAIL_TAGS and not marker.exists():\n"
        "        marker.write_text(tag)\n"
        "        sys.stderr.write(f'mock injected failure: {tag}\\n')\n"
        "        sys.exit(code)\n"
        "def load():\n"
        "    p = STATE / 'db.json'\n"
        "    return json.loads(p.read_text()) if p.exists() else {'refs': {}, 'releases': {}}\n"
        "def save(db):\n"
        "    (STATE / 'db.json').write_text(json.dumps(db, indent=2))\n"
        "args = sys.argv[1:]\n"
        "db = load()\n"
        "if args[0] == 'api':\n"
        "    method = 'GET'\n"
        "    fields = {}\n"
        "    jq = None\n"
        "    path = None\n"
        "    i = 1\n"
        "    while i < len(args):\n"
        "        a = args[i]\n"
        "        if a == '-X':\n"
        "            method = args[i + 1]; i += 2\n"
        "        elif a in ('-f', '-F'):\n"
        "            k, v = args[i + 1].split('=', 1); fields[k] = v; i += 2\n"
        "        elif a == '--jq':\n"
        "            jq = args[i + 1]; i += 2\n"
        "        else:\n"
        "            path = a; i += 1\n"
        "    assert path and path.startswith('repos/alesha-pro/Tundra/'), f'bad repo path: {path}'\n"
        "    tail = path[len('repos/alesha-pro/Tundra/'):]\n"
        "    if tail == 'git/ref/heads/main' and method == 'GET':\n"
        "        assert jq == '.object.sha'\n"
        "        maybe_fail('read_main')\n"
        "        print(os.environ['MOCK_MAIN_SHA'])\n"
        "    elif tail.startswith('git/ref/tags/') and method == 'GET':\n"
        "        tag = tail.split('/')[-1]\n"
        "        if tag not in db['refs']:\n"
        "            sys.stderr.write('gh: Not Found (HTTP 404)\\n'); sys.exit(1)\n"
        "        sha = db['refs'][tag]\n"
        "        print(sha if jq == '.object.sha' else json.dumps({'object': {'sha': sha}}))\n"
        "    elif tail == 'git/refs' and method == 'POST':\n"
        "        maybe_fail('ref_post')\n"
        "        tag = fields['ref'].split('/')[-1]\n"
        "        db['refs'][tag] = fields['sha']; save(db)\n"
        "        maybe_fail('ref_post_lost_response', code=42)\n"
        "    elif tail.startswith('git/refs/tags/') and method == 'PATCH':\n"
        "        maybe_fail('ref_patch')\n"
        "        tag = tail.split('/')[-1]\n"
        "        db['refs'][tag] = fields['sha']; save(db)\n"
        "    elif tail.startswith('git/refs/tags/') and method == 'DELETE':\n"
        "        tag = tail.split('/')[-1]\n"
        "        db['refs'].pop(tag, None); save(db)\n"
        "    elif tail.startswith('releases/tags/') and method == 'GET':\n"
        "        tag = tail.split('/')[-1]\n"
        "        if tag not in db['releases']:\n"
        "            sys.stderr.write('gh: Not Found (HTTP 404)\\n'); sys.exit(1)\n"
        "        print(json.dumps(db['releases'][tag]))\n"
        "    else:\n"
        "        raise SystemExit(f'unhandled api: {method} {tail}')\n"
        "elif args[0] == 'release':\n"
        "    sub = args[1]\n"
        "    assert '-R' in args and args[args.index('-R') + 1] == 'alesha-pro/Tundra', f'missing -R: {args}'\n"
        "    tag = args[2]\n"
        "    adir = STATE / 'assets' / tag\n"
        "    adir.mkdir(parents=True, exist_ok=True)\n"
        "    if sub == 'create':\n"
        "        db['releases'][tag] = {\n"
        "            'tag': tag,\n"
        "            'draft': '--draft' in args,\n"
        "            'prerelease': '--prerelease' in args,\n"
        "            'target': args[args.index('--target') + 1],\n"
        "            'name': args[args.index('--title') + 1],\n"
        "            'body': args[args.index('--notes') + 1],\n"
        "        }\n"
        "        save(db)\n"
        "        maybe_fail('create_lost_response', code=42)\n"
        "    elif sub == 'upload':\n"
        "        files = [a for a in args[3:] if not a.startswith('-') and a != 'alesha-pro/Tundra']\n"
        "        if any(Path(f).name == 'SHA256SUMS' for f in files):\n"
        "            maybe_fail('upload_sums')\n"
        "        else:\n"
        "            maybe_fail('upload_archive')\n"
        "        for f in files:\n"
        "            shutil.copy2(f, adir / Path(f).name)\n"
        "    elif sub == 'download':\n"
        "        dst = Path(args[args.index('-D') + 1])\n"
        "        dst.mkdir(parents=True, exist_ok=True)\n"
        "        for p in sorted(adir.iterdir()):\n"
        "            shutil.copy2(p, dst / p.name)\n"
        "    elif sub == 'delete-asset':\n"
        "        maybe_fail('delete_asset')\n"
        "        name = args[3]\n"
        "        (adir / name).unlink()\n"
        "    elif sub == 'edit':\n"
        "        rel = db['releases'][tag]\n"
        "        if '--draft=false' in args: rel['draft'] = False\n"
        "        if '--target' in args: rel['target'] = args[args.index('--target') + 1]\n"
        "        if '--title' in args: rel['name'] = args[args.index('--title') + 1]\n"
        "        if '--notes' in args: rel['body'] = args[args.index('--notes') + 1]\n"
        "        save(db)\n"
        "    elif sub == 'delete':\n"
        "        maybe_fail('delete_release_fail', code=1)\n"
        "        db['releases'].pop(tag, None)\n"
        "        shutil.rmtree(adir, ignore_errors=True)\n"
        "        save(db)\n"
        "    elif sub == 'view':\n"
        "        if tag not in db['releases']:\n"
        "            sys.stderr.write('release not found (HTTP 404)\\n'); sys.exit(1)\n"
        "        rel = db['releases'][tag]\n"
        "        field = args[args.index('--json') + 1]\n"
        "        if field == 'assets':\n"
        "            for p in sorted(adir.iterdir()):\n"
        "                print(p.name)\n"
        "        elif field == 'name':\n"
        "            print(rel['name'])\n"
        "        elif field == 'body':\n"
        "            print(rel['body'])\n"
        "        elif field == 'isDraft':\n"
        "            print(json.dumps({'isDraft': rel['draft']}))\n"
        "    else:\n"
        "        raise SystemExit(f'unhandled release sub: {sub}')\n"
        "else:\n"
        "    raise SystemExit(f'unhandled gh: {args}')\n",
        encoding="utf-8",
    )
    fake_gh.chmod(0o755)

    # Provide sha256sum wrapper if running on macOS where only shasum exists.
    if not shutil.which("sha256sum"):
        s256 = bin_dir / "sha256sum"
        s256.write_text("#!/bin/sh\nexec shasum -a 256 \"$@\"\n", encoding="utf-8")
        s256.chmod(0o755)

    def make_assets(folder: Path, version: str, tag_bytes: bytes):
        folder.mkdir(parents=True, exist_ok=True)
        lines = []
        for suffix in ("q4_lite-linux-x86_64-cuda12.8.tar.gz", "flash_next-linux-x86_64-cuda12.8.tar.gz",
                       "windows-x86_64-cuda12.8.zip"):
            name = f"tundra-{version}-{suffix}"
            data = tag_bytes + name.encode()
            (folder / name).write_bytes(data)
            lines.append(f"{hashlib.sha256(data).hexdigest()}  {name}\n")
        (folder / "SHA256SUMS").write_text("".join(lines), encoding="utf-8")

    def run_publish(assets_dir: Path, version: str, sha: str, fail_on: str = "", main_sha=None):
        for fc in state_dir.glob("fail_consumed*"):
            fc.unlink()
        env = dict(os.environ)
        env["PATH"] = f"{bin_dir}:{env.get('PATH', '')}"
        env["MOCK_GH_STATE"] = str(state_dir)
        env["MOCK_GH_FAIL_ON"] = fail_on
        env["GH_TOKEN"] = "test-token"
        env["GH_REPO"] = "alesha-pro/Tundra"
        env["GITHUB_SHA"] = sha
        env["MOCK_MAIN_SHA"] = main_sha or sha
        env["NIGHTLY_VERSION"] = version
        env["ASSETS_DIR"] = str(assets_dir)
        return subprocess.run(
            ["bash", "-e", "-c", publish],
            cwd=root,
            env=env,
            capture_output=True,
            text=True,
        )

    def assert_updater_sees(expected_version: str, expected_sha: str):
        db = json.loads((state_dir / "db.json").read_text())
        assert db["refs"]["nightly"] == expected_sha
        rel_rec = db["releases"]["nightly"]
        assert rel_rec["draft"] is False
        assert rel_rec["prerelease"] is True
        adir = state_dir / "assets/nightly"
        files = sorted(p.name for p in adir.iterdir())
        assert files == sorted([
            f"tundra-{expected_version}-q4_lite-linux-x86_64-cuda12.8.tar.gz",
            f"tundra-{expected_version}-flash_next-linux-x86_64-cuda12.8.tar.gz",
            f"tundra-{expected_version}-windows-x86_64-cuda12.8.zip",
            "SHA256SUMS",
        ])
        assets = [
            updater.Asset(name=p.name, size=p.stat().st_size, browser_url=f"file://{p}", api_url=None)
            for p in sorted(adir.iterdir())
        ]
        release = updater.Release(
            tag="nightly", name=rel_rec["name"], prerelease=True, body=rel_rec["body"],
            commit=expected_sha, published="2026-12-31T03:00:00Z", url="https://example.invalid", assets=assets,
        )
        assert release.version == expected_version

        class _LocalHttp:
            token = None

            def read(self, url, limit, accept=None):
                return Path(url.removeprefix("file://")).read_bytes()

        for platform, geom in (("linux", "q4_lite"), ("linux", "flash_next"), ("windows", "q4_lite")):
            install = updater.Install(
                root=tmp_path, version="0.3.2", commit="0" * 40, channel="nightly",
                platform=platform, arch="x86_64", cuda="cuda12.8", geometry=geom,
                managed_paths=["bin"], owned_files=None, inferred=False,
            )
            matched = updater.match_asset(release, install)
            if platform == "linux":
                assert matched.name == f"tundra-{expected_version}-{geom}-linux-x86_64-cuda12.8.tar.gz"
            else:
                assert matched.name == f"tundra-{expected_version}-windows-x86_64-cuda12.8.zip"
            got_hash, _ = updater.expected_sha256(_LocalHttp(), release, matched, platform)
            actual_hash = hashlib.sha256((adir / matched.name).read_bytes()).hexdigest()
            assert got_hash == actual_hash

    # 1. Failed first-time creation: upload failure + BOTH lost-response mutations (draft create & ref POST)
    # must reconcile live remote state back to clean (no release/draft, no ref).
    v1_dir = tmp_path / "assets-v1"
    make_assets(v1_dir, "0.3.0.20261230", b"build-1")
    sha1 = "1" * 40
    windows = next(v1_dir.glob("*.zip"))
    parked = windows.rename(tmp_path / windows.name)
    incomplete = run_publish(v1_dir, "0.3.0.20261230", sha1)
    assert incomplete.returncode != 0 and "missing required release asset" in incomplete.stderr
    assert not (state_dir / "db.json").exists()
    parked.rename(windows)
    for fail_mode, want_rc in (
        ("upload_sums", 1),
        ("create_lost_response", 42),
        ("ref_post_lost_response", 42),
    ):
        res = run_publish(v1_dir, "0.3.0.20261230", sha1, fail_on=fail_mode)
        assert res.returncode == want_rc, f"{fail_mode}: rc={res.returncode} stderr={res.stderr}"
        assert "Rollback verified" in res.stderr, f"{fail_mode}: {res.stderr}"
        db = json.loads((state_dir / "db.json").read_text())
        assert "nightly" not in db["releases"], f"{fail_mode}: orphan release left behind"
        assert "nightly" not in db["refs"], f"{fail_mode}: orphan ref left behind"

    # 1b. If cleanup itself fails during initial creation rollback, it must report errors loudly (not swallow them).
    res_cleanup_err = run_publish(
        v1_dir, "0.3.0.20261230", sha1, fail_on="create_lost_response,delete_release_fail"
    )
    assert res_cleanup_err.returncode == 42
    assert "rollback reported errors" in res_cleanup_err.stderr
    assert "Rollback verified" not in res_cleanup_err.stderr
    # Clean up the intentionally stranded draft in mock state before testing normal creation.
    (state_dir / "db.json").write_text(json.dumps({"refs": {}, "releases": {}}))
    shutil.rmtree(state_dir / "assets", ignore_errors=True)

    # 2. Successful first-time creation.
    res = run_publish(v1_dir, "0.3.0.20261230", sha1)
    assert res.returncode == 0, res.stderr
    assert_updater_sees("0.3.0.20261230", sha1)

    # 3. Same-day replacement (identical archive filenames, new commit + new content).
    v1b_dir = tmp_path / "assets-v1b"
    make_assets(v1b_dir, "0.3.0.20261230", b"build-1b-same-day")
    sha1b = "2" * 40
    res = run_publish(v1b_dir, "0.3.0.20261230", sha1b)
    assert res.returncode == 0, res.stderr
    assert_updater_sees("0.3.0.20261230", sha1b)

    # An older run reaching the lock late or unable to read main must not change the release.
    tip = tmp_path / "tip"
    subprocess.run(["bash", "-e", "-c", read_tip], check=True,
                   env=dict(os.environ, PATH=f"{bin_dir}:{os.environ['PATH']}", MOCK_GH_STATE=str(state_dir),
                            GH_REPO="alesha-pro/Tundra", GITHUB_OUTPUT=str(tip), MOCK_MAIN_SHA=sha1b))
    assert tip.read_text().strip() == f"sha={sha1b}"
    res = run_publish(v1_dir, "0.3.0.20261230", sha1, main_sha=sha1b)
    assert res.returncode == 0 and "Skipping superseded build" in res.stdout
    assert_updater_sees("0.3.0.20261230", sha1b)
    res = run_publish(v1_dir, "0.3.0.20261230", sha1, fail_on="read_main")
    assert res.returncode != 0 and "read_main" in res.stderr
    assert_updater_sees("0.3.0.20261230", sha1b)

    # 4. Simulated failures during next-day replacement at EVERY critical step roll back cleanly.
    v2_dir = tmp_path / "assets-v2"
    make_assets(v2_dir, "0.3.0.20261231", b"build-2-next-day")
    sha2 = "3" * 40
    for fail_point in ("upload_archive", "upload_sums", "delete_asset", "ref_patch"):
        res = run_publish(v2_dir, "0.3.0.20261231", sha2, fail_on=fail_point)
        assert res.returncode != 0, f"expected failure at {fail_point}"
        assert_updater_sees("0.3.0.20261230", sha1b)

    # 5. Successful next-day replacement retires old archives and updates tag + checksums cleanly.
    res = run_publish(v2_dir, "0.3.0.20261231", sha2)
    assert res.returncode == 0, res.stderr
    assert_updater_sees("0.3.0.20261231", sha2)


@pytest.mark.skipif(__import__("os").name == "nt", reason="POSIX shell test for docker_smoke_linux.sh")
def test_docker_smoke_mandatory_elf_and_exact_libcuda_driver_check(tmp_path):
    """P2-4: empty mandatory binary or missing libcuda.so.12 fails; exact libcuda.so.1 absence passes."""
    import os
    import re
    import subprocess

    src = (validate.HERE / "docker_smoke_linux.sh").read_text(encoding="utf-8")
    dockerfile = (validate.HERE.parents[1] / "packaging/docker/Dockerfile").read_text(encoding="utf-8")
    for runtime in (src, dockerfile):
        assert re.search(r"apt-get install [^\n]*python3-venv [^\n]*libgomp1", runtime)
    m = re.search(r"(missing_libs=0\nelf_count=0.*echo \"Tundra Linux CUDA Docker smoke PASS[^\n]*\")", src, re.S)
    assert m, "ELF check block not found in docker_smoke_linux.sh"
    snippet = "set -euo pipefail\nAPP=\"$PWD\"\n" + m.group(1).replace("'\\''", "'") + "\n"

    mandatory = ("tundra", "tundra-hy4", "tundra-inkling", "tundra-glimmer", "tundra-dsv41", "tundra-nemochonk", "tundra-vision")

    def run_fixture(name: str, ldd_body: str, empty_tundra: bool = False, manifest_extra=()):
        case = tmp_path / name
        case.mkdir()
        fake_bin = case / "fakebin"
        fake_bin.mkdir()
        fake_ldd = fake_bin / "ldd"
        fake_ldd.write_text("#!/bin/sh\n" + ldd_body + "\n", encoding="utf-8")
        fake_ldd.chmod(0o755)
        for prog in mandatory:
            (case / prog).write_bytes(b"" if (empty_tundra and prog == "tundra") else b"\x7fELFdummy")
        if manifest_extra:
            (case / "engine-component.json").write_text(
                json.dumps({"files": [{"path": p} for p in manifest_extra]}),
                encoding="utf-8",
            )
        env = dict(os.environ, PATH=f"{fake_bin}:{os.environ.get('PATH', '')}")
        return subprocess.run(["bash", "-c", snippet], cwd=case, env=env, capture_output=True, text=True)

    # Exact libcuda.so.1 missing on CPU Docker host with all 7 mandatory ELFs -> PASS.
    ok = run_fixture(
        "ok-cpu-driver-only",
        "printf '\tlibcudart.so.12 => /usr/local/cuda-12.8/lib64/libcudart.so.12 (0x1)\\n\tlibcuda.so.1 => not found\\n'",
    )
    assert ok.returncode == 0, ok.stderr

    # Empty mandatory tundra binary -> FAIL even though 6 other ELFs exist.
    bad_empty = run_fixture(
        "bad-empty-tundra",
        "printf '\tlibcudart.so.12 => /usr/local/cuda-12.8/lib64/libcudart.so.12 (0x1)\\n'",
        empty_tundra=True,
    )
    assert bad_empty.returncode != 0
    assert "empty or not ELF: tundra" in bad_empty.stderr

    # Missing libcuda.so.12 must NOT be excused by the exact libcuda.so.1 filter -> FAIL.
    bad_cu12 = run_fixture(
        "bad-libcuda12",
        "printf '\tlibcuda.so.12 => not found\\n'",
    )
    assert bad_cu12.returncode != 0
    assert "libcuda.so.12" in bad_cu12.stderr

    # Manifest-listed optional binary missing on disk -> FAIL.
    bad_manifest = run_fixture(
        "bad-manifest-optional",
        "printf '\tlibcudart.so.12 => /usr/local/cuda-12.8/lib64/libcudart.so.12 (0x1)\\n'",
        manifest_extra=("tundra-glimmer-sm86",),
    )
    assert bad_manifest.returncode != 0
    assert "mandatory binary missing: tundra-glimmer-sm86" in bad_manifest.stderr
