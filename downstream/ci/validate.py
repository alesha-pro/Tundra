"""Offline validation of the artwork and workflow contracts."""

import json
from pathlib import Path
from xml.etree import ElementTree as ET

import yaml

HERE = Path(__file__).resolve().parent
ASSETS = HERE.parent / "brand/assets"
BRAND = json.loads((ASSETS.parent / "brand.json").read_text(encoding="utf-8"))
THEMES = BRAND["themes"]
TAGLINE = json.loads((HERE.parents[1] / "brand/brand.json").read_text(encoding="utf-8"))[
    "tagline"
]
DIMS = {
    "mark-16": (16, 16),
    "mark-dark": (256, 256),
    "mark-light": (256, 256),
    "wordmark-dark": (1184, 256),
    "wordmark-light": (1184, 256),
    "social-preview": (1280, 640),
}
# The crystal's facets from the lit crown to the shaded stem.
FACETS = ("ice", "accent", "deep", "shade", "ink")
CHIPS = ("sm_86 native", "CUDA 12.8", "MIT")
# WCAG 2.2: 4.5:1 for text (1.4.3), 3:1 for the parts of a graphic (1.4.11).
TEXT, GRAPHIC = 4.5, 3.0


def require(condition, text):
    if not condition:
        raise ValueError(text)


def contrast(a, b):
    def lum(value):
        channels = [int(value[i : i + 2], 16) / 255 for i in (1, 3, 5)]
        return sum(
            k * (x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4)
            for k, x in zip((0.2126, 0.7152, 0.0722), channels)
        )

    low, high = sorted([lum(a), lum(b)])
    return (high + 0.05) / (low + 0.05)


def check_contrast(name, surface, pairs):
    """Every (role, color, minimum) must stand out from `surface`."""
    shown = []
    for role, color, minimum in pairs:
        ratio = contrast(surface, color)
        require(ratio >= minimum, f"WCAG contrast: {name} {role} {ratio:.2f}:1")
        shown.append(f"{role} {ratio:.2f}:1")
    print(name, "on", surface, *shown, "PASS")


def artwork(text, name):
    w, h = DIMS[name]
    require("<!" not in text and "<?" not in text, "unexpected XML directive")
    root = ET.fromstring(text)
    ns = "{http://www.w3.org/2000/svg}"
    require(root.tag == ns + "svg" and root.get("viewBox") == f"0 0 {w} {h}", "viewBox")
    require((root.get("width"), root.get("height")) == (str(w), str(h)), "dimensions")
    require(
        root.findtext(ns + "title", "").startswith("Tundra"),
        "missing accessible title",
    )
    allowed = {
        "width",
        "height",
        "viewBox",
        "role",
        "aria-label",
        "fill",
        "stroke",
        "stroke-width",
        "stroke-linejoin",
        "stroke-linecap",
        "transform",
        "x",
        "y",
        "rx",
        "d",
    }
    colors = set()
    for node in root.iter():
        require(
            node.tag in {ns + t for t in ("svg", "g", "title", "path", "rect")},
            "unexpected SVG element",
        )
        require(
            set(node.attrib) <= allowed
            and all("url(" not in v.lower() for v in node.attrib.values()),
            "external or unsupported attribute",
        )
        colors.update(
            node.attrib[k]
            for k in ("fill", "stroke")
            if k in node.attrib and node.attrib[k] != "none"
        )
    mark = root.find(f".//{ns}g[@aria-label='T']")
    require(mark is not None, "missing T mark")
    fills = [p.get("fill") for p in mark]
    if name == "mark-16":
        tile = BRAND["tile"]
        background = root.find(ns + "rect")
        require(
            background is not None and background.get("fill") == tile["surface"],
            "tile background",
        )
        require(
            fills == [tile["ink"]] * 2 and colors == set(tile.values()), "wrong palette"
        )
        check_contrast(name, tile["surface"], [("ink", tile["ink"], TEXT)])
        return
    theme = THEMES["dark" if name.endswith("-dark") else "light"]
    require(fills == [theme[k] for k in FACETS], "mark colors")
    palette = {theme[k] for k in FACETS}
    facets = [(k, theme[k], TEXT if k in ("ink", "accent") else GRAPHIC) for k in FACETS]
    if name.startswith("mark-"):
        background = root.find(ns + "rect")
        require(
            colors == palette | {theme["canvas"]}
            and background is not None
            and background.get("fill") == theme["canvas"],
            "wrong palette",
        )
        check_contrast(name, theme["canvas"], facets)
        return
    logo = root.find(f".//{ns}g[@aria-label='Tundra']")
    require(logo is not None and len(logo.findall(ns + "path")) == 6, "wordmark letters")
    require(logo.get("fill") == theme["ink"], "wordmark ink")
    if name.startswith("wordmark-"):
        require(theme["file"] == f"assets/tundra-{name}.svg", "wordmark path")
        require(root.find(f".//{ns}rect") is None, "wordmark background")
        require(colors == palette, "wordmark palette")
        # The README shows it on the page itself, the app on its canvas.
        for surface in (theme["surface"], theme["canvas"]):
            check_contrast(name, surface, facets)
        return
    # The social card: a snow field, the wordmark, one line and three chips.
    background = root.find(ns + "rect")
    require(
        background is not None
        and background.get("fill") == theme["canvas"]
        and colors <= palette | set(BRAND["snow"]) | {theme["canvas"]},
        "wrong palette",
    )
    require(root.findtext(ns + "title") == "Tundra. " + TAGLINE, "preview title")
    labelled = [p for p in root.findall(ns + "path") if p.get("aria-label")]
    require(
        [p.get("aria-label") for p in labelled] == [TAGLINE, *CHIPS], "preview labels"
    )
    require(
        [p.get("fill") for p in labelled] == [theme["shade"]] + [theme["accent"]] * 3,
        "preview text colors",
    )
    chips = [r for r in root.findall(ns + "rect") if r is not background]
    require(
        len(chips) == len(CHIPS) and {r.get("fill") for r in chips} == {theme["surface"]},
        "preview chips",
    )
    check_contrast(name, theme["canvas"], facets)
    check_contrast(name, theme["canvas"], [("line", theme["shade"], TEXT)])
    check_contrast(name, theme["surface"], [("chip", theme["accent"], TEXT)])


def workflow(text, release):
    data = yaml.load(text, Loader=yaml.BaseLoader)
    expected = {"linux", "windows"} if release else {"linux"}
    events = (
        {"workflow_dispatch"} if release else {"pull_request", "merge_group", "push"}
    )
    require(
        set(data["on"]) == events and set(data["jobs"]) == expected, "jobs or events"
    )
    require(data["permissions"] == {"contents": "read"}, "permissions")
    for key, job in data["jobs"].items():
        require(
            job["runs-on"] == ("ubuntu-24.04" if key == "linux" else "windows-2022"),
            "runner",
        )
        if key == "linux":
            require(
                job["container"] == "nvidia/cuda:12.8.1-devel-ubuntu22.04", "container"
            )
        require(
            {**data.get("env", {}), **job.get("env", {})}.get("CUDA_VISIBLE_DEVICES")
            == "",
            "CPU build",
        )
        steps = job["steps"]
        require(
            all(bool(s.get("run")) != bool(s.get("uses")) for s in steps),
            "invalid step",
        )
        require(any(s.get("uses") == "actions/checkout@v4" for s in steps), "checkout")
        require(steps[-1]["uses"] == "actions/upload-artifact@v4", "artifacts")
        commands = "\n".join(s.get("run", "") for s in steps)
        checks = (
            ["ampere-pair", "package.py", "SHA256SUMS", "--version"]
            if release
            else [
                "ampere-first",
                "modular_check.py",
                "validate_profiles.py",
                "tundra_modular",
                "pytest -q tools/ampere_gate",
                "downstream/gate/check_licenses.py",
                "downstream/profiles/validate.py",
                "check_products.py",
            ]
        )
        if key == "linux":
            checks += ["SpillGate", "--ceiling 2.34", "package.py --scan"]
            require("--ceiling 2.35" not in commands, "loose ABI ceiling")
            legs = job["strategy"]["matrix"]["include"]
            shapes = {leg.get("geometry") or leg.get("target") for leg in legs}
            require(len(legs) == 2 and "flash_next" in shapes, "Flash-Next leg")
        for cmd in checks:
            require(cmd in commands, "missing " + cmd)


def nightly_workflow(text):
    data = yaml.load(text, Loader=yaml.BaseLoader)
    require(set(data["on"]) == {"push", "schedule", "workflow_dispatch"}, "nightly events")
    require(data["on"]["push"] == {"branches": ["main"]}, "nightly must build every push to main")
    require("concurrency" not in data, "nightly builds must not replace queued runs")
    inputs = data["on"]["workflow_dispatch"]["inputs"]
    require(inputs["geometry"]["default"] == "both" and inputs["publish"]["default"] == "true",
            "nightly dispatch defaults")
    require(set(data["jobs"]) == {"plan", "linux", "windows", "docker-smoke", "publish"}, "nightly jobs")
    require(data["permissions"] == {"contents": "read"}, "nightly permissions")
    require(data.get("env", {}).get("CUDA_VISIBLE_DEVICES") == "", "nightly CPU build")

    plan = data["jobs"]["plan"]
    require(plan["runs-on"] == "ubuntu-24.04", "nightly plan runner")
    plan_cmds = "\n".join(s.get("run", "") for s in plan["steps"])
    for token in ("q4_lite", "flash_next", "full_pair", "GITHUB_OUTPUT"):
        require(token in plan_cmds, "nightly plan missing " + token)

    linux = data["jobs"]["linux"]
    require(linux["runs-on"] == "ubuntu-24.04", "nightly linux runner")
    require(linux["container"] == "nvidia/cuda:12.8.1-devel-ubuntu22.04", "nightly container")
    require("matrix." not in str(linux.get("if", "")), "nightly job-level matrix if is invalid")
    steps = linux["steps"]
    require(all(bool(s.get("run")) != bool(s.get("uses")) for s in steps), "nightly invalid step")
    require(any(s.get("uses") == "actions/checkout@v4" for s in steps), "nightly checkout")
    require(steps[-1]["uses"] == "actions/upload-artifact@v4", "nightly artifacts")
    commands = "\n".join(s.get("run", "") for s in steps)
    for cmd in ("libssl-dev", "SpillGate", "--ceiling 2.34", "--channel nightly", "package.py --scan", "SHA256SUMS", "tokenizers=="):
        require(cmd in commands, "nightly missing " + cmd)
    require("--ceiling 2.35" not in commands, "nightly loose ABI ceiling")

    windows = data["jobs"]["windows"]
    require(windows["runs-on"] == "windows-2022", "nightly Windows runner")
    require(windows["steps"][-1]["uses"] == "actions/upload-artifact@v4", "nightly Windows artifact")
    win_cmds = "\n".join(s.get("run", "") for s in windows["steps"])
    for cmd in ("ampere-first", "ampere-products", "--channel nightly", "Get-FileHash", "tundra.cmd --version"):
        require(cmd in win_cmds, "nightly Windows missing " + cmd)

    smoke = data["jobs"]["docker-smoke"]
    require(smoke["runs-on"] == "ubuntu-24.04", "nightly smoke runner")
    require(set(smoke["needs"]) == {"linux", "windows"}, "check main after both builds")
    smoke_cmds = "\n".join(s.get("run", "") for s in smoke["steps"])
    require("docker_smoke_linux.sh" in smoke_cmds, "nightly missing docker_smoke_linux.sh")

    publish = data["jobs"]["publish"]
    require(publish["runs-on"] == "ubuntu-24.04", "nightly publish runner")
    require(publish.get("permissions") == {"contents": "write"}, "nightly publish permissions")
    require(set(publish["needs"]) == {"plan", "linux", "windows", "docker-smoke"}, "nightly publish dependencies")
    require("github.ref == 'refs/heads/main'" in publish["if"], "nightly publish must use main")
    require("github.event_name == 'push' || github.event_name == 'schedule' || inputs.publish == true"
            in publish["if"], "nightly publish events")
    require("full_pair == 'true'" in str(publish.get("if", "")), "nightly publish must require full pair")
    require("needs.docker-smoke.outputs.main_sha == github.sha" in publish["if"],
            "only queue publication for the current main commit")
    pub_conc = publish.get("concurrency") or {}
    require(
        isinstance(pub_conc, dict)
        and pub_conc.get("group") == "tundra-nightly-publish"
        and pub_conc.get("cancel-in-progress") in (False, "false"),
        "nightly publish single concurrency group",
    )
    pub_env = publish.get("env") or {}
    require("GH_REPO" in pub_env and "GH_TOKEN" in pub_env, "nightly publish explicit repo env")
    pub_cmds = "\n".join(s.get("run", "") for s in publish["steps"])
    for token in (
        "SHA256SUMS",
        "publish_nightly.sh",
        "tundra-${NIGHTLY_VERSION}-${geom}-linux-x86_64-cuda12.8.tar.gz",
        "tundra-${NIGHTLY_VERSION}-windows-x86_64-cuda12.8.zip",
    ):
        require(token in pub_cmds, "nightly publish missing " + token)
    pub_script = (HERE / "publish_nightly.sh").read_text(encoding="utf-8")
    for token in ("--prerelease", '-R "$GH_REPO"', "git/refs/tags/", "delete-asset", "rollback_update", "--draft"):
        require(token in pub_script, "publish_nightly.sh missing " + token)


def main():
    for key in DIMS:
        artwork((ASSETS / f"tundra-{key}.svg").read_text(), key)
    for name in ("ci", "release"):
        workflow((HERE / f"tundra-{name}.yml").read_text(), name == "release")
        print(name, "OK")
    nightly = HERE.parents[1] / ".github/workflows/nightly.yml"
    nightly_workflow(nightly.read_text(encoding="utf-8"))
    print("nightly OK")


if __name__ == "__main__":
    main()
