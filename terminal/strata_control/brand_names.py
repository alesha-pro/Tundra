"""Public names. Internal protocols and configuration keys stay stable."""

import json
import os
import re
import shutil
from html import escape
from pathlib import Path

# A standalone Terminal bundle owns its manifest even inside another checkout.
_manifest = Path(__file__).with_name("brand.json")
if not _manifest.is_file():
    _manifest = Path(__file__).resolve().parents[2] / "brand" / "brand.json"
_config = json.loads(_manifest.read_text(encoding="utf-8"))
APP_NAME = _config["app_name"]
CLI_PROG = _config["cli_prog"]
ENV_PREFIX = _config["env_prefix"]
LEGACY_ENV_PREFIX = "STRATA_"
REPO_SLUG = _config["repo_slug"]
UPDATE_FEED_URL = _config["update_feed_url"]
API_OWNED_BY = _config["api_owned_by"]
#: The release number people are told (`--version`, the page's badge, the archive's name). The engine's build number is another thing.
VERSION = _config.get("version", "")
TAGLINE = _config.get("tagline", "")
PALETTE = _config.get("palette", {})
if PALETTE and (
    set(PALETTE) != {"background", "foreground", "accent"}
    or any(not re.fullmatch("#[0-9a-fA-F]{6}", v) for v in PALETTE.values())
):
    raise ValueError("Invalid product colors")
if VERSION and not re.fullmatch(r"[0-9]+(?:\.[0-9]+){2,3}", VERSION):
    raise ValueError("Invalid product version")
if (
    not re.fullmatch("[a-z][a-z0-9-]*", CLI_PROG)
    or CLI_PROG in ("strata", "mock")
    or not re.fullmatch("[A-Z][A-Z0-9]*_", ENV_PREFIX)
    or ENV_PREFIX == LEGACY_ENV_PREFIX
    or (REPO_SLUG and not re.fullmatch(r"[\w.-]+/[\w.-]+", REPO_SLUG))
    or (UPDATE_FEED_URL and not UPDATE_FEED_URL.startswith("https://"))
    or "niko1221/strata" in (REPO_SLUG + UPDATE_FEED_URL).lower()
):
    raise ValueError("Invalid brand manifest")


def engine_name(value):
    return "strata" if value in (CLI_PROG, "strata") else value


#: Names whose empty value is not set (terminal/modular_flags.py): an empty one does not replace the older spelling.
_EMPTY_IS_UNSET = ("KV_TYPE", "LORA", "LORA_SCALE", "LORA_SCALE_FLAG")


def internal_env(values):
    """Collapse aliases before applying defaults, policy and overrides."""
    result = {k: v for k, v in values.items() if not k.startswith(ENV_PREFIX)}
    result.update(
        {
            LEGACY_ENV_PREFIX + k[len(ENV_PREFIX) :]: v
            for k, v in values.items()
            if k.startswith(ENV_PREFIX)
            and not (k[len(ENV_PREFIX) :] in _EMPTY_IS_UNSET and not str(v).strip()
                     and str(result.get(LEGACY_ENV_PREFIX + k[len(ENV_PREFIX) :]) or "").strip())
        }
    )
    return result


def merge_config(parent, profile, *, update_test=False):
    """The isolated update probe tests the saved settings. Normal launches prefer process overrides."""
    values = internal_env(parent)
    for k, v in internal_env({str(k): str(v) for k, v in profile.items()}).items():
        if not update_test and k.startswith(LEGACY_ENV_PREFIX):
            values.setdefault(k, v)
        else:
            values[k] = v
    return values


def export_env(values):
    result = internal_env(values)
    result.update(
        {
            ENV_PREFIX + k[len(LEGACY_ENV_PREFIX) :]: v
            for k, v in list(result.items())
            if k.startswith(LEGACY_ENV_PREFIX)
        }
    )
    return result


def init_env():
    os.environ.update(internal_env(os.environ))


def render_help(text):
    return re.sub(r"(?<![\\/])\bStrata\b(?![\\/])", lambda m: APP_NAME, text)


#: What the static page (serve/web) says about itself. It is Tundra's own page; a changed manifest still reaches it.
_PAGE_NAME = "Tundra"
_PAGE_REPO = "https://github.com/alesha-pro/Tundra"


def render_index(body):
    # Keep the static file usable outside the server.
    text = body.decode("utf-8")
    text = text.replace(_PAGE_REPO, "https://github.com/" + REPO_SLUG if REPO_SLUG else "/")
    if not REPO_SLUG:
        text = text.replace(_PAGE_NAME + " on GitHub", _PAGE_NAME)
    if VERSION:
        text = re.sub(r"(data-product-version[^>]*>v)[0-9.]+", lambda m: m[1] + VERSION, text)
    if TAGLINE:
        text = re.sub(r'(<meta name="description" content=")[^"]*', lambda m: m[1] + escape(TAGLINE), text)
    if APP_NAME != _PAGE_NAME:
        text = text.replace(_PAGE_NAME, escape(APP_NAME))
    return text.encode("utf-8")


def render_tokens(body):
    """The page's palette is its own (serve/web/tokens.css): Arctic Light and Polar Night. Nothing is derived here."""
    return body


def render_locale(body):
    data = json.loads(body)
    if "header.github" in data:
        data["header.github"] = data["header.github"].replace(_PAGE_NAME, APP_NAME) if REPO_SLUG else APP_NAME
    return json.dumps(data, ensure_ascii=False).encode("utf-8")


def package_name(version, target):
    return f"{CLI_PROG}-terminal-{version}-{target}"


def stage_package(root, launchers):
    """Leave the original launchers available for existing integrations."""
    shutil.copy2(_manifest, root / "strata_control" / "brand.json")
    for launcher in launchers:
        original = root / "bin" / launcher
        public = original.with_name(launcher.replace("strata", CLI_PROG, 1))
        shutil.copy2(original, public)
        if launcher == "strata.cmd":
            text = public.read_text(encoding="utf-8")
            override = ENV_PREFIX + "PYTHON"
            public.write_text(text.replace("setlocal\n", "setlocal\n" +
                              f'if defined {override} set "STRATA_PYTHON=%{override}%"\n', 1), encoding="utf-8")
        if launcher == "strata":
            text = public.read_text(encoding="utf-8")
            override = ENV_PREFIX + "PYTHON"
            text = text.replace(
                "set -eu\n",
                "set -eu\n" + 'export STRATA_PYTHON="${' + override + ':-${STRATA_PYTHON:-}}"\n',
                1,
            )
            public.write_text(text, encoding="utf-8")


def package_readme(text, version, target):
    text = text.replace(f"strata-terminal-{version}-{target}", package_name(version, target))
    text = re.sub(r"(?<![.\w-])strata(?=\s|\.cmd)", lambda m: CLI_PROG, text)
    return TAGLINE + "\n\n" + render_help(text)


def native_path(path, *, files=None):
    """Resolve a native engine or companion within its original directory.

    Component lookups must stay within the verified file list. Explicit
    paths to other programs and internal component IDs are left alone.
    """
    path = Path(path)
    match = re.fullmatch(r"(?:strata|" + re.escape(CLI_PROG) + r")(-[\w.-]+|\.exe)?", path.name, re.I)
    if not match:
        return path
    tail = match[1] or ""
    allowed = None if files is None else {name for name, _, _ in files}
    for base in (CLI_PROG, "strata"):
        candidate = path.with_name(base + tail)
        if (allowed is None or candidate.name in allowed) and candidate.is_file():
            return candidate
    if allowed is not None and path.name not in allowed and path.is_file():
        raise ValueError(f"Program absent from the component manifest: {path.name}")
    return path


def native_config(cfg):
    """Select matching local programs without rewriting a saved run config."""
    cwd = Path(cfg.get("cwd") or ".")
    def select(value):
        if not isinstance(value, str) or not value or value.startswith("component:"):
            return value
        path = cwd / value
        selected = native_path(path)
        return str(Path(value).with_name(selected.name)) if selected != path else value

    result = cfg
    if "exe" in cfg:
        exe = select(cfg["exe"])
        if exe != cfg["exe"]:
            result = {**cfg, "exe": exe}
    if isinstance(cfg.get("vision"), dict):
        vision = cfg["vision"]
        for key in ("exe", "cpu_exe"):
            if key in vision:
                selected = select(vision[key])
                if selected != vision[key]:
                    vision = {**vision, key: selected}
        if vision is not cfg["vision"]:
            result = {**result, "vision": vision}
    return result


def install_cuda_component(tmp, version, program):
    """Verify the extracted Linux component before the source installer uses it."""
    from strata_control import engine_component

    component = engine_component.read_manifest(tmp)
    if (component.version, component.platform, component.backend, component.variant, component.entrypoint) != (
            version, "linux-x86_64", "cuda", "cuda12", native_path(tmp / program, files=component.files).name):
        raise ValueError("wrong Linux engine component")
    engine_component.verify(component, full=True)
    build = (tmp / "terminal/VERSION").read_text(encoding="utf-8").strip()
    meta = dict(version=build, release=component.version, backend="cuda", cuda="12.8",
                cuda_major=12, archs=component.archs, vision_archs=component.archs)
    (tmp / "BUILD.json").write_text(json.dumps(meta), encoding="utf-8")
    return meta
