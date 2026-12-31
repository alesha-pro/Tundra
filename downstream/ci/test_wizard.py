# SPDX-License-Identifier: MIT
"""The setup wizard on computers nobody here owns: the probe with canned answers, the advice for
twelve hardware files, and every generated command and profile checked by Tundra's own tools."""
import ast
import fnmatch
import io
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
for folder in ("configs", "terminal"):
    if str(ROOT / folder) not in sys.path:
        sys.path.insert(0, str(ROOT / folder))

import hardware_probe  # noqa: E402
import modular_flags  # noqa: E402
import prepare  # noqa: E402
import recommend  # noqa: E402
import wizard  # noqa: E402
from serve import modular_env  # noqa: E402

HARDWARE = Path(__file__).with_name("wizard") / "hardware"
CATALOG = recommend.load_catalog()
FAMILIES = {family["id"]: family for family in CATALOG["families"]}
OPTIONS = {option["id"]: (family, option) for family in CATALOG["families"] for option in family["options"]}
DOWNLOADS = json.loads((Path(__file__).with_name("wizard") / "downloads.json").read_text(encoding="utf-8"))["files"]
SCENARIOS = sorted(path.stem for path in HARDWARE.glob("*.json"))
NOT_MEASURED = "estimated / not measured"


def hardware(name):
    return hardware_probe.load(HARDWARE / (name + ".json"))


def advice(name, **choice):
    return recommend.plan(hardware(name), **choice)


def picks(result):
    return {tier["tier"]: tier["pick"]["id"] if tier["pick"] else None for tier in result["tiers"]}


def offered(result):
    return [found["id"] for found in result["options"]]


def every_plan():
    """Each catalog setup once, planned on the first hardware file that can run it."""
    seen = {}
    for name in SCENARIOS:
        for found in advice(name)["options"]:
            seen.setdefault(found["id"], (name, found))
    return seen


PLANS = every_plan()


# ---------------------------------------------------------------- the probe

RIG_GPUS = """0, 00000000:01:00.0, NVIDIA GeForce RTX 3090, 24576, 326, 23799, Disabled, 610.43.02, 8.6
1, 00000000:41:00.0, NVIDIA GeForce RTX 3090, 24576, 58, 24067, Disabled, 610.43.02, 8.6
2, 00000000:81:00.0, NVIDIA GeForce RTX 3090, 24576, 10038, 14087, Disabled, 610.43.02, 8.6
3, 00000000:C5:00.0, NVIDIA GeForce RTX 3090, 24576, 58, 24067, Disabled, 610.43.02, 8.6
"""
RIG_APPS = "00000000:01:00.0, 268\n00000000:81:00.0, 10198\n"
RIG_P2P = ("\t\x1b[4mGPU0\tGPU1\tGPU2\tGPU3\t\x1b[0m\n"
           " GPU0\tX\tOK\tOK\tOK\t\n GPU1\tOK\tX\tOK\tOK\t\n GPU2\tOK\tOK\tX\tOK\t\n GPU3\tOK\tOK\tOK\tX\t\n"
           "\nLegend:\n\n  X    = Self\n  OK   = Status Ok\n  CNS  = Chipset not supported\n"
           "  GNS  = GPU not supported\n  TNS  = Topology not supported\n  NS   = Not supported\n"
           "  DR   = Disabled by Regkey\n  U    = Unknown\n")
RIG_HEADER = ("+---------------------------------------------------------------------------------------+\n"
              "| NVIDIA-SMI 610.43.02    KMD Version: 610.43.02    CUDA UMD Version: 13.3     |\n")
RIG_MEMINFO = "MemTotal:       527999864 kB\nMemFree:        12345678 kB\nMemAvailable:   470426816 kB\n"
RIG_CPUINFO = ("processor\t: 0\nmodel name\t: AMD EPYC 7642 48-Core Processor\n"
               "flags\t\t: fpu vme de pse sse sse2 ssse3 fma avx avx2 bmi1 bmi2 sha_ni\n")
RIG_LSBLK = "nvme0n1p1 part 0 nvme\n└─nvme0n1 disk 0 nvme\n"


class FakeSystem(hardware_probe.System):
    """A computer made of canned answers. Nothing here touches the real one."""

    def __init__(self, os_name="Linux", commands=None, files=None, programs=(), threads=8, free_gib=100,
                 memory=None, features=None, cpu="", environ=None, paths=()):
        super().__init__(environ or {})
        self._os, self.commands, self.files, self.programs = os_name, commands or {}, files or {}, set(programs)
        self.threads, self.free_gib, self.memory, self.features = threads, free_gib, memory, features or {}
        self.cpu, self.paths, self.asked = cpu, set(paths), []

    def os_name(self):
        return self._os

    def run(self, argv, timeout=20):
        self.asked.append(list(argv))
        line = " ".join(os.path.basename(argv[0]).replace(".exe", "") if i == 0 else word for i, word in enumerate(argv))
        for key, answer in self.commands.items():
            if key in line:
                return answer if isinstance(answer, tuple) else (0, answer)
        return -1, ""

    def read(self, path):
        return self.files.get(path)

    def which(self, name):
        return "/usr/bin/" + name if name in self.programs else None

    def exists(self, path):
        return path in self.paths or path in ("/", "C:\\")

    def glob(self, pattern):
        return []

    def cpu_threads(self):
        return self.threads

    def cpu_name(self):
        return self.cpu

    def disk_free_bytes(self, path):
        return int(self.free_gib * 2 ** 30)

    def windows_memory(self):
        return self.memory

    def windows_cpu_feature(self, number):
        return self.features.get(number)


def rig():
    """The four-card test computer, from the text its own tools printed."""
    return FakeSystem(
        programs={"nvidia-smi", "nvcc"}, threads=94, free_gib=812.4, paths={"/usr/bin/nvcc"},
        commands={
            "--query-gpu=": RIG_GPUS, "--query-compute-apps=": RIG_APPS, "topo -p2p r": RIG_P2P,
            "nvcc --version": "nvcc: NVIDIA (R) Cuda compiler driver\nCuda compilation tools, release 12.8, V12.8.93\n",
            "ldconfig -p": "\tlibcudart.so.12 (libc6,x86-64) => /usr/local/cuda/lib64/libcudart.so.12\n"
                           "\tlibcublas.so.12 (libc6,x86-64) => /usr/local/cuda/lib64/libcublas.so.12\n",
            "findmnt": "/dev/nvme0n1p1\n", "lsblk": RIG_LSBLK, "nvidia-smi": RIG_HEADER,
        },
        files={"/proc/meminfo": RIG_MEMINFO, "/proc/cpuinfo": RIG_CPUINFO,
               "/etc/os-release": 'NAME="Ubuntu"\nPRETTY_NAME="Ubuntu 22.04.5 LTS"\n',
               "/proc/version": "Linux version 5.15.0-generic (buildd@lcy02)"})


def test_probe_reads_the_four_card_rig():
    hw = hardware_probe.probe(rig(), "/models")
    assert [card["arch"] for card in hw["gpus"]] == ["sm_86"] * 4
    assert [card["total_mib"] for card in hw["gpus"]] == [24576] * 4
    assert hw["gpus"][2]["free_mib"] == 14087 and hw["gpus"][2]["compute_mib"] == 10198
    assert hw["gpus"][0]["desktop_mib"] == 326 - 268 and hw["gpus"][1]["desktop_mib"] == 58
    assert hw["p2p"]["status"] == "yes" and len(hw["p2p"]["pairs"]) == 6 and all(hw["p2p"]["pairs"].values())
    assert (hw["driver"], hw["cuda_driver"], hw["cuda_toolkit"]) == ("610.43.02", "13.3", "12.8")
    assert hw["cuda_runtime"] == {"cudart": True, "cublas": True}
    assert hw["ram"] == {"total_gib": 503.5, "available_gib": 448.6}
    assert hw["cpu"] == {"name": "AMD EPYC 7642 48-Core Processor", "threads": 94, "isa": ["AVX2"], "isa_checked": "yes"}
    assert hw["disk"]["type"] == "nvme" and hw["disk"]["free_gib"] == 812.4
    assert hw["os"] == {"name": "Linux", "detail": "Ubuntu 22.04.5 LTS", "wsl": False}
    assert hw["warnings"] == [] and hw["source"] == "live"
    assert "\n".join(hardware_probe.summary(hw)).count("RTX 3090") == 4
    # The live shape goes through --mock-hardware unchanged, so a saved probe can be replayed.
    again = hardware_probe.normalize(json.loads(json.dumps(hw)))
    assert {key: again[key] for key in hw if key != "source"} == {key: hw[key] for key in hw if key != "source"}


def test_probe_only_asks_read_only_questions():
    system = rig()
    hardware_probe.probe(system, "/models")
    programs = {os.path.basename(argv[0]) for argv in system.asked}
    assert programs <= {"nvidia-smi", "nvcc", "ldconfig", "findmnt", "lsblk"}
    for argv in system.asked:
        if os.path.basename(argv[0]) == "nvidia-smi":
            assert not any(word in ("-r", "--gpu-reset", "-pm", "-pl", "-c", "-e") for word in argv)


def test_probe_on_windows():
    system = FakeSystem(
        "Windows", programs={"nvidia-smi"}, threads=20, free_gib=512, memory=(34252615680, 24051816448),
        features={40: True, 41: False}, cpu="Intel64 Family 6 Model 151 Stepping 2, GenuineIntel",
        commands={"--query-gpu=": "0, 00000000:01:00.0, NVIDIA GeForce RTX 3080 Ti, 12288, 1350, 10938, Enabled, 591.44, 8.6\n",
                  "--query-compute-apps=": "", "powershell": "NVMe|SSD\n",
                  "nvidia-smi": "| NVIDIA-SMI 591.44    Driver Version: 591.44    CUDA Version: 13.1 |\n"})
    hw = hardware_probe.probe(system, "C:\\tundra\\models")
    card = hw["gpus"][0]
    assert (card["name"], card["arch"], card["display"], card["desktop_mib"]) == ("NVIDIA GeForce RTX 3080 Ti", "sm_86", True, 1350)
    assert hw["os"]["name"] == "Windows" and hw["cuda_runtime"] is None and hw["cuda_driver"] == "13.1"
    assert hw["ram"] == {"total_gib": 31.9, "available_gib": 22.4}
    assert hw["cpu"]["isa"] == ["AVX2"] and hw["cpu"]["isa_checked"] == "partial" and hw["cpu"]["threads"] == 20
    assert hw["p2p"]["status"] == "n/a"
    assert "does not report VNNI" in "\n".join(hardware_probe.summary(hw))


def test_probe_without_a_driver_and_with_an_old_one():
    bare = hardware_probe.probe(FakeSystem(files={"/proc/meminfo": "MemTotal: 16000000 kB\n"}), "/models")
    assert bare["gpus"] == [] and bare["driver"] is None and bare["cuda_runtime"] is None
    assert any("nvidia-smi was not found" in note for note in bare["warnings"])
    # A driver from before compute_cap: the first question fails, the card name decides.
    old = FakeSystem(programs={"nvidia-smi"}, commands={
        ",compute_cap": (1, ""), "--query-gpu=": "0, 00000000:01:00.0, NVIDIA GeForce RTX 3060, 12288, 1, 12287, Disabled, 470.10\n",
        "nvidia-smi": "| NVIDIA-SMI 470.10   Driver Version: 470.10   CUDA Version: 11.4 |\n"})
    hw = hardware_probe.probe(old, "/models")
    assert hw["gpus"][0]["compute_cap"] == "8.6" and hw["gpus"][0]["arch"] == "sm_86"
    assert any("CUDA up to 11.4" in note for note in hw["warnings"])
    assert any("CUDA 12 runtime was not found" in note for note in hw["warnings"])


def test_parsers():
    flags = "fpu avx avx2 avx512f avx512bw avx512_vnni avx512_bf16".split()
    assert hardware_probe.isa_from_flags(flags) == ["AVX-512 VNNI", "AVX-512 BF16", "AVX-512BW", "AVX2"]
    assert hardware_probe.isa_from_flags(["avx", "avx2", "avx512bw"]) == ["AVX-512BW", "AVX2"]
    assert hardware_probe.isa_from_flags(["sse4_2", "avx"]) == []
    assert hardware_probe.parse_lsblk(RIG_LSBLK) == ("nvme", "nvme0n1")
    assert hardware_probe.parse_lsblk("sdb1 part 0\n└─sdb disk 0 sata\n") == ("sata-ssd", "sdb")
    assert hardware_probe.parse_lsblk("sda1 part 1\n└─sda disk 1 sata\n") == ("hdd", "sda")
    assert hardware_probe.parse_lsblk("") == ("unknown", "")
    mixed = hardware_probe.parse_p2p(" GPU0\tX\tOK\tCNS\n GPU1\tOK\tX\tCNS\n GPU2\tCNS\tCNS\tX\n")
    assert mixed == {"0-1": True, "0-2": False, "1-2": False} and hardware_probe.p2p_status(mixed, 3) == "some"
    assert hardware_probe.p2p_status({}, 2) == "unknown" and hardware_probe.p2p_status({}, 1) == "n/a"
    assert [hardware_probe.arch_of(cap) for cap in ("8.6", "8.0", "8.9", None)] == ["sm_86", "sm_80", "sm_89", None]
    assert hardware_probe.cap_from_name("NVIDIA A100-SXM4-80GB") == "8.0"
    assert hardware_probe.cap_from_name("NVIDIA GeForce RTX 4090") == "8.9"
    assert hardware_probe.cuda_from_header(RIG_HEADER) == "13.3"
    assert hardware_probe.parse_compute_apps("b, 100\nb, 50\nc, [N/A]\n") == {"b": 150, "c": None}


def test_mock_hardware_files():
    assert len(SCENARIOS) >= 12
    for name in SCENARIOS:
        hw = hardware(name)
        assert hw["source"] == "mock" and hw["schema"] == hardware_probe.SCHEMA
        assert hardware_probe.normalize(json.loads(json.dumps(hw))) == hw
    for wrong in ([], {"gpus": [{"total_mib": 1}]}, {"gpus": [{"name": "x"}]}, {"disk": {"type": "floppy"}},
                  {"gpus": [{"name": "a", "total_mib": 1}, {"name": "b", "total_mib": 1}], "p2p": "maybe"}):
        with pytest.raises(ValueError):
            hardware_probe.normalize(wrong)


def test_probe_command_line(capsys):
    assert hardware_probe.main(["--mock-hardware", str(HARDWARE / "a100-80gb-sm80.json"), "--json"]) == 0
    hw = json.loads(capsys.readouterr().out)
    assert hw["gpus"][0]["arch"] == "sm_80"
    assert hardware_probe.main(["--mock-hardware", str(HARDWARE / "a100-80gb-sm80.json")]) == 0
    assert "sm_80" in capsys.readouterr().out


# ---------------------------------------------------------------- the catalog

def test_catalog_knows_the_seven_models():
    assert [family["name"] for family in CATALOG["families"]] == [
        "Qwen4-35B-A3B", "Muse-Glimmer-1.5-30B", "Qwen3.8-Flash-Next", "Hy4.1-Flash", "Inkling-2-Mini",
        "Mistral-5-Nano", "DeepSeek-V4.1-Flash"]
    cards = {path.name for path in (ROOT / "docs/models").glob("*.md")}
    assert {Path(family["card"]).name for family in CATALOG["families"]} == cards
    assert len(OPTIONS) == sum(len(family["options"]) for family in CATALOG["families"])
    for family in CATALOG["families"]:
        assert family["flags_family"] in modular_flags.FAMILIES
        assert family["options"], family["id"]
    order = sorted(CATALOG["sources"], key=lambda key: CATALOG["sources"][key]["rank"])
    assert order[:3] == ["ista", "unsloth", "gyro"]
    assert wizard.KV_FORMATS == modular_flags.KV_TYPES[1:]


def test_catalog_matches_the_setup_tools():
    names = set(re.search(r'choices=\(("qwen4".*?)\)', (ROOT / "configs/prepare.py").read_text(encoding="utf-8"))[1]
                .replace('"', "").replace(" ", "").split(","))
    for family, option in OPTIONS.values():
        setup = option["setup"]
        assert option["source"] in CATALOG["sources"]
        if setup["tool"] == "prepare":
            assert setup["name"] in names and option["profile"] == setup["name"] + ".json", option["id"]
            assert option["download"][0]["local_dir"] == "models/" + setup["name"], option["id"]
        else:
            assert setup["tool"] == "launch" and setup["cards"] in (1, 2, 4) and option["cards"] == [setup["cards"]]
            assert setup["args"][:2] == ["--weights", option["download"][0]["local_dir"]], option["id"]
        assert option["id"] in DOWNLOADS, option["id"]


def test_every_repository_is_one_the_docs_name():
    docs = "".join((ROOT / name).read_text(encoding="utf-8") for name in ("README.md", "downstream/docs/BUILDING.md"))
    for family, option in OPTIONS.values():
        pages = docs + (ROOT / family["card"]).read_text(encoding="utf-8")
        for part in option["download"]:
            assert part["repo"] in pages, (option["id"], part["repo"])


def numbers(text):
    return [word.replace(",", "").rstrip(".") for word in re.findall(r"\d[\d,]*\.?\d*", text)]


def test_every_quoted_speed_stands_in_the_docs():
    """No number is made up: each figure of a quoted run is found in the page it names or in the model guide."""
    checked = 0
    for family, option in OPTIONS.values():
        guide = (ROOT / family["card"]).read_text(encoding="utf-8").replace(",", "")
        rows = list(option["measured"])
        if option.get("reference"):
            rows.append({"where": family["card"], "text": option["reference"]})
        for row in rows:
            page = row["where"].split("#")[0]
            assert page.startswith("docs/models/") or page == "downstream/docs/BENCHMARKS.md", option["id"]
            text = (ROOT / page).read_text(encoding="utf-8").replace(",", "")
            for number in numbers(row["text"]):
                checked += 1
                near = number == "970" and "969" in guide and "978" in guide      # "about 970 tokens": rows of 969 and 978
                assert number in text or number in guide or near, (option["id"], number, row["where"])
            for key in ("general", "code", "long"):
                if key in row:
                    assert ("%g" % row[key]) in row["text"].replace(",", ""), (option["id"], key)
    assert checked > 200


def test_download_lists_always_bring_the_image_file():
    """The owner's rule: every setup downloads its vision file. The lists are checked against the file
    names Hugging Face showed for each repository (downstream/ci/wizard/downloads.json)."""
    for family, option in OPTIONS.values():
        got = [name for part in DOWNLOADS[option["id"]] for name in part]
        assert option["vision_files"], option["id"]
        for wanted in option["vision_files"]:
            assert fnmatch.filter(got, wanted), (option["id"], wanted)
        lines = recommend.download_commands(option)
        assert len(lines) == len(option["download"]) == len(DOWNLOADS[option["id"]])
        asked = [word for line in lines for word in line[3:line.index("--local-dir")] if word != "--include"]
        for wanted in option["vision_files"]:
            assert any(fnmatch.fnmatch(wanted, pattern) or wanted == pattern for pattern in asked), (option["id"], wanted)
        for line, files in zip(lines, DOWNLOADS[option["id"]]):
            assert line[:2] == ["hf", "download"] and line[-2] == "--local-dir" and line[-1].startswith("models/")
            patterns = [word for word in line[3:-2] if word != "--include"]
            assert patterns, option["id"]
            for pattern in patterns:                       # no pattern that matches nothing
                assert fnmatch.filter(files, pattern), (option["id"], pattern)
        text = " ".join(recommend.show(line) for line in lines)
        assert "mmproj" in text or "consolidated" in text, option["id"]


# ---------------------------------------------------------------- the advice

EXPECTED = {
    "rtx3060-12gb-32gb": dict(
        best_overall="qwen4-ud-iq2xs", fastest_coding="qwen4-ud-iq2xs", biggest_model="hy41-gsq-iq2xxs-12g",
        longest_context="qwen4-ud-iq2xs", multi_agent="inkling-iq3xxs-12g", desktop_friendly="qwen4-ud-iq2xs"),
    "rtx3070-8gb-32gb": dict(
        best_overall="qwen4-ud-iq2xs-small", fastest_coding=None, biggest_model="qwen4-ud-iq2xs-small",
        longest_context=None, multi_agent="inkling-iq2s-small", desktop_friendly=None),
    "rtx3080ti-12gb-windows-32gb": dict(
        best_overall="qwen4-ud-iq2xs", fastest_coding="qwen4-ud-iq2xs", biggest_model="hy41-gsq-iq2xxs-12g",
        longest_context="qwen4-ud-iq2xs", multi_agent="inkling-iq3xxs-12g", desktop_friendly=None),
    "rtx3090-24gb-64gb-nvme": dict(
        best_overall="qwen4-gsq-iq3xxs", fastest_coding="qwen4-gsq-iq3xxs", biggest_model="nano-mxfp4-1x",
        longest_context="qwen4-ud-iq2xs", multi_agent="inkling-iq3xxs", desktop_friendly="qwen4-ud-iq2xs"),
    "2x-rtx3090-p2p-128gb": dict(
        best_overall="qwen4-gsq-iq3xxs", fastest_coding="qwen4-gsq-iq3xxs", biggest_model="nano-mxfp4-2x",
        longest_context="qwen4-ud-iq2xs", multi_agent="inkling-iq3xxs", desktop_friendly="qwen4-ud-iq2xs"),
    "2x-rtx3090-no-p2p-128gb": dict(
        best_overall="qwen4-gsq-iq3xxs", fastest_coding="qwen4-gsq-iq3xxs", biggest_model="nano-mxfp4-2x",
        longest_context="qwen4-ud-iq2xs", multi_agent="inkling-iq3xxs", desktop_friendly="qwen4-ud-iq2xs"),
    "3x-rtx3090-192gb-nvme": dict(
        best_overall="qwen4-gsq-iq3xxs", fastest_coding="qwen4-gsq-iq3xxs", biggest_model="nano-mxfp4-2x",
        longest_context="qwen4-ud-iq2xs", multi_agent="inkling-iq3xxs", desktop_friendly="qwen4-ud-iq2xs"),
    "4x-rtx3090-512gb-nvme": dict(
        best_overall="qwen4-gsq-iq3xxs", fastest_coding="qwen4-gsq-iq3xxs", biggest_model="nano-mxfp4-4x-tp",
        longest_context="qwen4-ud-iq2xs", multi_agent="inkling-iq3xxs", desktop_friendly="qwen4-ud-iq2xs"),
    "a100-80gb-sm80": dict(
        best_overall="qwen4-gsq-iq3xxs", fastest_coding="qwen4-gsq-iq3xxs", biggest_model="hy41-maya-s-1x",
        longest_context="qwen4-ud-iq2xs", multi_agent="inkling-iq3xxs", desktop_friendly="qwen4-ud-iq2xs"),
    "rtx3090-low-ram-16gb": dict(
        best_overall="inkling-iq3xxs", fastest_coding="inkling-iq2s", biggest_model="qwen4-gsq-iq3xxs",
        longest_context="glimmer-iq3xxs", multi_agent="inkling-iq3xxs", desktop_friendly="inkling-iq3xxs-12g"),
    "rtx3090-sata-only": dict(
        best_overall="qwen4-gsq-iq3xxs", fastest_coding="qwen4-gsq-iq3xxs", biggest_model="nano-mxfp4-1x",
        longest_context="qwen4-ud-iq2xs", multi_agent="inkling-iq3xxs", desktop_friendly="qwen4-ud-iq2xs"),
    "no-nvidia-gpu": {},
}


def test_every_hardware_file_has_an_expectation():
    assert set(SCENARIOS) == set(EXPECTED)


@pytest.mark.parametrize("name", SCENARIOS)
def test_tier_picks(name):
    result = advice(name)
    assert picks(result) == EXPECTED[name]
    if EXPECTED[name]:
        assert [tier["tier"] for tier in result["tiers"]] == [tier[0] for tier in recommend.TIERS]
        assert result["recommended"] == EXPECTED[name]["best_overall"]
    for tier in result["tiers"]:
        assert tier["pick"] or tier["empty"], tier["tier"]


@pytest.mark.parametrize("name", SCENARIOS)
def test_every_offer_is_complete(name):
    """Each offer names its quant, footprint, flags, KV format, window, drafter, commands and profile."""
    result, hw = advice(name), hardware(name)
    windows = hw["os"]["name"] == "Windows"
    for found in result["options"]:
        family, option = OPTIONS[found["id"]]
        for key in ("quant", "kv", "context", "drafter", "vision", "offload", "parallel", "flags", "profile",
                    "source_label", "label", "family_name", "card"):
            assert found[key] not in (None, ""), (found["id"], key)
        assert found["speed"]["status"] in ("measured", NOT_MEASURED), found["id"]
        assert found["vram"]["need_mib_per_card"] > 0 and found["ram"]["need_gib"] > 0 and found["disk"]["download_gb"] > 0
        assert len(found["gpus"]) in option["cards"] and set(found["gpus"]) <= set(result["cards"])
        commands = found["commands"]
        assert commands["download"] and all(line.startswith("hf download ") for line in commands["download"])
        assert any("mmproj" in line or "consolidated" in line for line in commands["download"]), found["id"]
        tool = "configs\\" if windows else "configs/"
        assert commands["setup"].split("&& ")[-1].split(" ", 1)[1].startswith(tool) or tool in commands["setup"]
        launcher = "bin\\tundra.cmd" if windows else "bin/tundra"
        assert commands["serve"].startswith("%s serve --config %s" % (launcher, found["profile"])), found["id"]
        assert found["profile"].endswith(".json") and "/" not in found["profile"]
        # The serve flags are read by the parser `tundra serve` uses, and the family's engine takes them.
        config, rest = modular_flags.parse(commands["serve_argv"][2:], {}, check_files=False)
        assert modular_flags.family_errors(family["flags_family"], config) == [], found["id"]
        leftover = [word for word in rest if word.startswith("--")]
        assert set(leftover) <= {"--config", "--ubatch"}, (found["id"], leftover)
        text = "\n".join(recommend.describe(found))
        for line in commands["download"] + [commands["setup"], commands["serve"]]:
            assert line in text, found["id"]
        assert found["speed"]["status"] in text


def test_one_rtx3060_gets_the_four_12gb_models():
    result = advice("rtx3060-12gb-32gb")
    assert offered(result) == ["qwen4-ud-iq2xs", "glimmer-iq3xxs-12g", "hy41-gsq-iq2xxs-12g", "inkling-iq3xxs-12g"]
    assert {found["family_name"] for found in result["options"]} == {
        "Qwen4-35B-A3B", "Muse-Glimmer-1.5-30B", "Hy4.1-Flash", "Inkling-2-Mini"}
    hy = recommend.find(result, "hy41-gsq-iq2xxs-12g")
    assert hy["context"] == 32768 and "--expert-vram 2.0" in hy["commands"]["setup"]
    assert "--context 32768" in hy["commands"]["setup"] and "--vision-mode cpu" in hy["commands"]["setup"]
    assert hy["vram"]["peak_mib"] == 12234 and any("RAM is short" in note for note in hy["warnings"])
    # The 12 GiB runs were made on an RTX 3090 held to a budget, so a real 12 GB card is not "measured".
    assert all(found["speed"]["status"] == NOT_MEASURED for found in result["options"])
    assert all("held to a 12 GiB budget" in " ".join(found["speed"]["why"]) for found in result["options"])
    assert [m["family"] for m in result["not_offered"]] == ["flash", "nano", "dsv41"]


def test_an_8gb_card_gets_only_experimental_setups():
    result = advice("rtx3070-8gb-32gb")
    assert offered(result) == ["qwen4-ud-iq2xs-small", "inkling-iq2s-small"]
    assert all(found["experimental"] and found["speed"]["status"] == NOT_MEASURED for found in result["options"])
    assert result["recommended_experimental"] is True
    assert any("12 GB" in note or "12 GiB" in note for note in result["warnings"])
    small = recommend.find(result, "qwen4-ud-iq2xs-small")
    assert small["context"] == 32768 and "--max-context 32768" in small["commands"]["serve"]


def test_windows_keeps_to_what_windows_can_run():
    result = advice("rtx3080ti-12gb-windows-32gb")
    assert offered(result) == ["qwen4-ud-iq2xs", "glimmer-iq3xxs-12g", "hy41-gsq-iq2xxs-12g", "inkling-iq3xxs-12g"]
    flash = next(m for m in result["not_offered"] if m["family"] == "flash")
    assert "Windows" in flash["reason"]
    qwen = recommend.find(result, "qwen4-ud-iq2xs")
    assert qwen["commands"]["setup"] == "python configs\\prepare.py ud"
    assert qwen["commands"]["serve"] == "bin\\tundra.cmd serve --config ud.json"
    assert '--include "UD-IQ2_XS/*.gguf"' in qwen["commands"]["download"][0]
    # 1,350 MiB are held by the desktop, so no 12 GiB setup fits next to it right now.
    assert picks(result)["desktop_friendly"] is None
    assert any("Close other GPU programs" in note for note in qwen["warnings"])
    for name in SCENARIOS:
        if hardware(name)["os"]["name"] == "Windows":
            continue
        assert "\\" not in json.dumps([found["commands"]["serve"] for found in advice(name)["options"]])
    # The four-card Nano tensor-parallel runner is Linux only.
    hw = hardware("4x-rtx3090-512gb-nvme")
    hw["os"] = {"name": "Windows", "detail": "Windows 11", "wsl": False}
    hw["cuda_runtime"] = None
    assert "nano-mxfp4-4x-tp" not in offered(recommend.plan(hw)) and "flash-gsq-iq3s" not in offered(recommend.plan(hw))


def test_one_rtx3090_is_measured():
    result = advice("rtx3090-24gb-64gb-nvme")
    best = recommend.find(result, "qwen4-gsq-iq3xxs")
    assert best["speed"]["status"] == "measured" and best["source"] == "ista"
    assert "358.8" in best["speed"]["runs"][0]["text"] and best["speed"]["metrics"]["general"] == 239.7
    assert best["speed"]["runs"][0]["where"] == "docs/models/qwen4-35b-a3b.md#verified-performance"
    # The README's own download line, without the optional steering vector.
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    line = next(line for line in readme.splitlines() if line.startswith("hf download alesha-pro/Qwen4-35B-A3B-GSQ-RCO"))
    assert best["commands"]["download"] == [line.replace(' --include "qwen4-35b-a3b-cvec-nht.gguf"', "")]
    assert '--include "mmproj-F16.gguf"' in line
    assert best["commands"]["setup"] == "python configs/prepare.py qwen4"
    assert best["commands"]["serve"] == "bin/tundra serve --config qwen4.json"
    assert not any(found["experimental"] for found in result["options"])
    assert all(len(found["gpus"]) == 1 for found in result["options"])
    # Several chats at once: the flag is added, and that form has no published speed.
    multi = next(tier["pick"] for tier in result["tiers"] if tier["tier"] == "multi_agent")
    assert multi["flags"].endswith("--parallel 2") and multi["speed"]["status"] == NOT_MEASURED


def test_source_order_inside_one_model():
    """ISTA-DASLab first, then Unsloth, then Gyro, when more than one pack of a model fits."""
    result = advice("rtx3090-24gb-64gb-nvme")
    assert result["source_order"][:3] == ["ISTA-DASLab GSQ-RCO", "Unsloth Dynamic", "Gyro"]
    for model in FAMILIES:
        ranks = [CATALOG["sources"][found["source"]]["rank"] for found in advice("4x-rtx3090-512gb-nvme", model=model)["options"]]
        best = recommend.find(advice("4x-rtx3090-512gb-nvme", model=model),
                              advice("4x-rtx3090-512gb-nvme", model=model)["recommended"])
        measured = [r for r, f in zip(ranks, advice("4x-rtx3090-512gb-nvme", model=model)["options"])
                    if f["speed"]["status"] == best["speed"]["status"]]
        assert CATALOG["sources"][best["source"]]["rank"] == min(measured), model
    assert advice("rtx3090-24gb-64gb-nvme", model="qwen4")["recommended"] == "qwen4-gsq-iq3xxs"
    # No Gyro pack has a layout configs/prepare.py reads, and the catalog says so instead of inventing one.
    assert not [o for _, o in OPTIONS.values() if o["source"] == "gyro"]
    assert "prepare.py" in CATALOG["sources"]["gyro"]["note"]


def test_two_cards_with_and_without_direct_access():
    with_p2p, without = advice("2x-rtx3090-p2p-128gb"), advice("2x-rtx3090-no-p2p-128gb")
    tp = [found["id"] for found in with_p2p["options"] if found["parallel"] == "tp"]
    assert tp == ["hy41-gsq-iq2xxs-2x", "hy41-maya-s-2x", "dsv41-gsq-iq2xxs-2x"]
    assert recommend.find(with_p2p, "hy41-gsq-iq2xxs-2x-ep")["speed"]["status"] == NOT_MEASURED
    assert not [found for found in without["options"] if found["parallel"] == "tp"]
    assert any("exchange data directly" in note for note in without["warnings"])
    # Hy4.1 falls back to expert parallel, which needs no direct access between the cards.
    ep = recommend.find(without, "hy41-gsq-iq2xxs-2x-ep")
    assert ep["commands"]["serve"].endswith("--ep 2") and ep["speed"]["status"] == NOT_MEASURED and len(ep["gpus"]) == 2
    assert set(offered(with_p2p)) - set(offered(without)) == set(tp)
    hy = recommend.find(with_p2p, "hy41-gsq-iq2xxs-2x")
    assert hy["commands"]["serve"].endswith("--tp 2") and hy["speed"]["status"] == "measured" and hy["gpus"] == [0, 1]
    assert "configs/launch.py 2 " in hy["commands"]["setup"]
    # The layer split of Nano needs no direct access, so it stays.
    assert "nano-mxfp4-2x" in offered(without)
    # A one-card setup goes to the card without the display.
    assert recommend.find(with_p2p, "qwen4-gsq-iq3xxs")["gpus"] == [1]
    assert recommend.find(with_p2p, "qwen4-gsq-iq3xxs")["commands"]["profile_edits"] == {"set": {"gpu": [1]}}


def test_three_cards_use_two_and_say_so():
    result = advice("3x-rtx3090-192gb-nvme")
    # Only the layer split of Flash-Next takes a third card. Tensor and expert parallel use two.
    assert [found["id"] for found in result["options"] if len(found["gpus"]) == 3] == ["flash-gsq-iq3s"]
    assert all(len(found["gpus"]) <= 2 for found in result["options"] if found["parallel"] in ("tp", "ep"))
    assert not [found for found in result["options"] if found["id"].endswith(("-4x", "-4x-tp", "-4x-ep"))]
    assert any("With three cards those setups use two" in note for note in result["warnings"])
    assert offered(result) == offered(advice("2x-rtx3090-p2p-128gb"))


def test_four_cards_get_the_rig_profiles():
    result = advice("4x-rtx3090-512gb-nvme")
    assert offered(result) == [i for i in OPTIONS if not OPTIONS[i][1].get("experimental")]
    assert result["warnings"] == [] and not result["not_offered"]
    nano = recommend.find(result, "nano-mxfp4-4x-tp")
    assert nano["gpus"] == [0, 1, 2, 3] and nano["speed"]["status"] == "measured"
    assert nano["commands"]["profile_edits"] == {"args_set": {"--placement": "tp4"}, "set": {"gpu": [0, 1, 2, 3]}}
    tp = recommend.find(result, "hy41-gsq-iq2xxs-4x-tp")
    assert tp["commands"]["setup"].startswith("python configs/launch.py 4 --weights models/hy41-gsq-rco --model IQ2_XXS")
    assert tp["commands"]["serve"] == "bin/tundra serve --config hy41-4x.json --tp 4" and tp["context"] == 131072
    assert recommend.find(result, "hy41-gsq-iq2xxs-4x-ep")["commands"]["serve"].endswith("--ep 4")
    assert recommend.find(result, "dsv41-gsq-iq2xxs-4x")["commands"]["serve"].endswith("--offload nvme --tp 4")
    # Cards named by the person are the only ones used, and the profile is told which.
    two = recommend.plan(hardware("4x-rtx3090-512gb-nvme"), gpus=[2, 3])
    assert two["cards"] == [2, 3] and max(len(found["gpus"]) for found in two["options"]) == 2
    hy = recommend.find(two, "hy41-gsq-iq2xxs-2x")
    assert hy["gpus"] == [2, 3] and hy["commands"]["setup"].startswith("CUDA_VISIBLE_DEVICES=2,3 python configs/launch.py 2 ")
    assert hy["commands"]["setup_env"] == {"CUDA_VISIBLE_DEVICES": "2,3"}


def test_a100_is_never_called_measured():
    result = advice("a100-80gb-sm80")
    assert result["options"] and all(found["speed"]["status"] == NOT_MEASURED for found in result["options"])
    for found in result["options"]:
        why = " ".join(found["speed"]["why"])
        assert "not on NVIDIA A100-SXM4-80GB" in why or "no published measurement" in why, found["id"]
    assert any("ampere-80" in note for note in result["warnings"])
    assert not [found for found in result["options"] if found["family"] == "nano" and found["source"] == "other"]
    assert "nano-gguf-ud-q4kxl" in offered(result)


def test_low_ram_sata_and_no_card_warn_in_plain_words():
    low = advice("rtx3090-low-ram-16gb")
    assert any("16 GiB of RAM" in note for note in low["warnings"])
    assert {m["family"] for m in low["not_offered"]} == {"hy41", "nano"}
    assert all("RAM" in m["reason"] for m in low["not_offered"])
    # A setup that wants more RAM than there is keeps its warning and loses the "measured" label,
    # so the first offer is one that fits the RAM.
    qwen = recommend.find(low, "qwen4-gsq-iq3xxs")
    assert qwen["ram"]["status"] == "short" and qwen["speed"]["status"] == NOT_MEASURED
    assert "less RAM than the setup wants" in " ".join(qwen["speed"]["why"])
    best = recommend.find(low, low["recommended"])
    assert low["recommended"] == "inkling-iq3xxs" and best["ram"]["status"] == "ok" and best["speed"]["status"] == "measured"
    sata = advice("rtx3090-sata-only")
    assert any("SATA" in note for note in sata["warnings"])
    assert offered(sata) == offered(advice("rtx3090-24gb-64gb-nvme"))
    streamed = [found for found in sata["options"] if OPTIONS[found["id"]][1]["disk"].get("fast") == "nvme"]
    assert [found["id"] for found in streamed] == ["flash-gsq-iq3s", "flash-coder-iq1m", "dsv41-gsq-iq2xxs-1x"]
    assert all(any("SATA SSD" in note for note in found["warnings"]) for found in streamed)
    assert all(found["speed"]["status"] == NOT_MEASURED for found in streamed)
    hdd = hardware("rtx3090-sata-only")
    hdd["disk"]["type"] = "hdd"
    assert all(any("hard disk" in note for note in found["warnings"]) for found in recommend.plan(hdd)["options"])
    nothing = advice("no-nvidia-gpu")
    assert nothing["options"] == [] and nothing["tiers"] == [] and nothing["recommended"] is None
    assert len(nothing["not_offered"]) == 7 and any("No NVIDIA card" in note for note in nothing["warnings"])
    assert "Nothing can be recommended" in "\n".join(recommend.report(nothing, hardware("no-nvidia-gpu")))


def test_cards_that_are_not_ampere_are_left_out():
    hw = hardware_probe.normalize({"gpus": [{"name": "NVIDIA GeForce RTX 4090", "total_mib": 24564},
                                            {"name": "NVIDIA GeForce RTX 3090", "total_mib": 24576}],
                                   "ram": {"total_gib": 64}, "disk": {"type": "nvme", "free_gib": 500}})
    assert any("sm_89" in note and "left out" in note for note in hw["warnings"])
    result = recommend.plan(hw)
    assert result["cards"] == [1] and all(found["gpus"] == [1] for found in result["options"])
    only = hardware_probe.normalize({"gpus": [{"name": "NVIDIA GeForce RTX 4090", "total_mib": 24564}]})
    assert recommend.plan(only)["options"] == []


def test_a_busy_card_and_a_short_disk():
    hw = hardware("rtx3090-24gb-64gb-nvme")
    hw["gpus"][0].update(used_mib=20000, free_mib=4576, desktop_mib=20000)
    best = recommend.find(recommend.plan(hw), "qwen4-gsq-iq3xxs")
    assert any("Close other GPU programs" in note for note in best["warnings"])
    hw = hardware("rtx3090-24gb-64gb-nvme")
    hw["disk"]["free_gib"] = 5
    plans = recommend.plan(hw)["options"]
    assert plans and all(found["disk"]["status"] == "short" for found in plans)
    assert all(any("disk" in note.lower() for note in found["warnings"]) for found in plans)


def test_custom_choices():
    hw = hardware("rtx3090-24gb-64gb-nvme")
    assert offered(recommend.plan(hw, model="Hy4.1-Flash")) == ["hy41-gsq-iq2xxs-12g", "hy41-gsq-iq2xxs-24g", "hy41-maya-s-1x"]
    assert offered(recommend.plan(hw, model="inkling")) == ["inkling-iq3xxs", "inkling-iq2s", "inkling-iq3xxs-12g"]
    one = recommend.plan(hw, option="inkling-iq2s", context=65536, kv="q8")["options"][0]
    assert one["context"] == 65536 and one["kv"] == "q8" and one["speed"]["status"] == NOT_MEASURED
    assert "--kv-type q8" in one["commands"]["serve"] and "--max-context 65536" in one["commands"]["serve"]
    hy = recommend.plan(hw, option="hy41-gsq-iq2xxs-24g", context=32768)["options"][0]
    assert hy["commands"]["serve"] == "bin/tundra serve --config hy41-24g.json --max-context 32768"
    refused = recommend.plan(hw, option="hy41-gsq-iq2xxs-2x")
    assert refused["options"] == [] and "2 cards" in refused["refused"][0]["reason"]
    for wrong in (dict(model="llama"), dict(option="nope")):
        with pytest.raises(ValueError):
            recommend.plan(hw, **wrong)


# ---------------------------------------------------------------- the profiles

MARKERS = b"--kv-type TUNDRA_KV_TYPE Hy4.1 --kv-type\n"
PROGRAMS = ("tundra", "tundra-vision", "tundra-glimmer-sm86", "tundra-glimmer", "tundra-inkling",
            "tundra-nemochonk-sm86", "tundra-nemochonk", "tundra-dsv41")


def fake_release(folder, option):
    """A folder that looks like a release after the option's downloads: empty files with the real names."""
    suffix = ".exe" if os.name == "nt" else ""
    build = folder / "build"
    build.mkdir()
    for name in PROGRAMS:
        (build / (name + suffix)).write_bytes(MARKERS)
        (build / (name + suffix)).chmod(0o755)
    for part, names in zip(option["download"], DOWNLOADS[option["id"]]):
        for name in names:
            path = folder / part["local_dir"] / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
    return build


def write_profile(folder, found, monkeypatch):
    """The profile the option's setup command writes in `folder`, then the wizard's edits."""
    option = OPTIONS[found["id"]][1]
    build = fake_release(folder, option)
    commands = found["commands"]
    words = commands["setup_argv"]
    if commands["setup_tool"] == "prepare":
        assert words[:2] == ["python", "configs/prepare.py"] and len(words) == 3
        monkeypatch.setattr(prepare, "ROOT", folder)
        monkeypatch.setattr(prepare.subprocess, "run", lambda *args, **kwargs: None)
        monkeypatch.setattr(prepare, "_ensure_qwen4_profile", lambda root: str(root / "expert-profile.bin"))
        config = prepare.prepare(words[2], build)
    else:
        assert words[:2] == ["python", "configs/launch.py"] and words[-1] == "--print-config"
        env = {key: value for key, value in os.environ.items()
               if not key.startswith(("TUNDRA", "STRATA", "CUDA_VISIBLE_DEVICES", "EXPERT_GIB", "ENGINE"))}
        env.update(ENGINE=str(build / ("tundra" + (".exe" if os.name == "nt" else ""))), **commands["setup_env"])
        done = subprocess.run([sys.executable, str(ROOT / "configs/launch.py"), *words[2:]], cwd=folder, env=env,
                              capture_output=True, text=True)
        assert done.returncode == 0, done.stderr
        config = json.loads(done.stdout)
    return recommend.apply_profile_edits(config, commands["profile_edits"])


@pytest.mark.parametrize("option_id", list(OPTIONS))
def test_generated_profile_is_one_tundra_starts(option_id, tmp_path, monkeypatch):
    """The real setup tool writes the profile from the files the download brings, and the checks
    `tundra serve` makes on a profile and its flags pass."""
    assert option_id in PLANS, "no hardware file can run " + option_id
    scenario, found = PLANS[option_id]
    family, option = OPTIONS[option_id]
    config = write_profile(tmp_path.resolve(), found, monkeypatch)
    for key in ("exe", "cwd", "tokenizer", "backend", "port", "args"):
        assert key in config, key
    assert config["backend"] == "cuda" and config["port"] == 8080 and Path(config["exe"]).is_file()
    assert modular_env.family_of(config) == family["flags_family"]
    words = [str(word) for word in config["args"]]
    sees = ("vision" in config or any("mmproj" in word for word in words) or "--vision" in words
            or "--vision-shard" in words or "--model-dir" in words or option["setup"]["name"] == "nano")
    assert sees, "the profile does not load the image file"
    if len(found["gpus"]) > 1 and found["commands"]["setup_tool"] == "prepare":
        assert config["gpu"] == found["gpus"]
    if found["commands"]["setup_tool"] == "launch":
        assert config["env"]["CUDA_VISIBLE_DEVICES"] == ",".join(str(i) for i in found["gpus"])
        assert words[words.index("--context") + 1] == str(found["context"])
    for flag, value in (found["commands"]["profile_edits"].get("args_set") or {}).items():
        assert words[words.index(flag) + 1] == value
    environ = {}
    rest = modular_flags.apply(found["commands"]["serve_argv"][1:], environ, check_files=False)
    assert rest[:3] == ["serve", "--config", found["profile"]]
    assert [word for word in rest[3:] if word.startswith("--")] in ([], ["--ubatch"])
    started = modular_env.apply(config, environ)            # raises when the engine cannot take a flag
    assert isinstance(started, dict) and started["args"]
    # A window the person chose reaches the engine through the same flag for every model.
    environ = {}
    modular_flags.apply([*found["commands"]["serve_argv"][1:], "--max-context", "32768"], environ, check_files=False)
    assert "32768" in [str(word) for word in modular_env.apply(config, environ)["args"]], "the window was not handed on"
    # The same for the form with several chats at once, where the model has one.
    slots = family["batching"].get("serve")
    if slots:
        environ = {}
        modular_flags.apply([*found["commands"]["serve_argv"][1:], *slots], environ, check_files=False)
        assert modular_env.apply(config, environ)["args"]


def test_profile_edits():
    config = {"args": ["--model", "m", "--placement", "split", "--ctx", "1"], "port": 8080}
    out = recommend.apply_profile_edits(config, {"args_set": {"--placement": "tp4"}, "set": {"gpu": [0, 1, 2, 3]}})
    assert out["args"] == ["--model", "m", "--placement", "tp4", "--ctx", "1"] and out["gpu"] == [0, 1, 2, 3]
    out = recommend.apply_profile_edits(config, {"args_append": ["--gpus", "2"]})
    assert out["args"][-2:] == ["--gpus", "2"]
    assert recommend.apply_profile_edits(out, {"args_append": ["--gpus", "2"]})["args"] == out["args"]
    assert config == {"args": ["--model", "m", "--placement", "split", "--ctx", "1"], "port": 8080}
    assert recommend.apply_profile_edits(config, {}) == config


# ---------------------------------------------------------------- the wizard

class Screen:
    def __init__(self, answers=()):
        self.lines, self.answers, self.ran, self.questions = [], list(answers), [], []

    def out(self, text=""):
        self.lines.append(str(text))

    def ask(self, question):
        self.questions.append(question)
        if not self.answers:
            raise EOFError
        return self.answers.pop(0)

    def run(self, argv, cwd, env=None, stdout_path=None):
        self.ran.append({"argv": [str(word) for word in argv], "cwd": cwd, "env": env, "stdout": stdout_path})
        if stdout_path:
            Path(stdout_path).write_text(json.dumps({"args": ["--placement", "split"], "port": 8080}), encoding="utf-8")
        return self.codes.pop(0) if getattr(self, "codes", None) else 0

    @property
    def text(self):
        return "\n".join(self.lines)


def go(argv, screen=None, system=None, root=None, tools=("hf",)):
    screen = screen or Screen()
    code = wizard.main(argv, system=system, run=screen.run, ask=screen.ask, out=screen.out, root=root,
                       which=lambda name: "/usr/bin/" + name if name in tools else None)
    return code, screen


def mock(name):
    return ["--mock-hardware", str(HARDWARE / (name + ".json"))]


@pytest.mark.parametrize("name", SCENARIOS)
def test_plan_and_json_for_every_computer(name):
    code, screen = go(["--plan", *mock(name)])
    assert code == 0 and not screen.ran and not screen.questions
    assert "Nothing was downloaded or started." in screen.text
    for bad in ("\u2014", "\u2013", "\u00ab", "\u00bb", "Traceback"):
        assert bad not in screen.text
    code, screen = go(["--json", *mock(name)])
    data = json.loads(screen.text)
    assert code == 0 and data["schema"] == 1 and data["mode"] == "plan" and not screen.ran
    assert data["selected"] == EXPECTED[name].get("best_overall")
    assert data["hardware"] == hardware(name)
    for tier in data["plan"]["tiers"]:
        if tier["pick"]:
            assert tier["pick"]["speed"]["status"] in ("measured", NOT_MEASURED)
            assert tier["pick"]["commands"]["serve"].split()[1:3] == ["serve", "--config"]


def test_plan_names_the_tiers_and_the_label():
    code, screen = go(["--plan", *mock("rtx3060-12gb-32gb")])
    for title in ("Best overall", "Fastest for code", "Biggest model", "Longest context", "Several chats at once",
                  "Fits next to your desktop"):
        assert "== %s ==" % title in screen.text
    assert NOT_MEASURED in screen.text and "Speed    measured" not in screen.text
    for name in ("Qwen4-35B-A3B", "Hy4.1-Flash", "Inkling-2-Mini", "Muse-Glimmer-1.5-30B"):
        assert name in screen.text
    code, screen = go(["--plan", *mock("rtx3090-24gb-64gb-nvme")])
    assert "Speed    measured" in screen.text and "358.8 tok/s for code" in screen.text


def test_yes_on_a_mock_computer_only_prints_the_steps():
    code, screen = go(["--yes", *mock("rtx3090-24gb-64gb-nvme")])
    assert code == 0 and not screen.ran and not screen.questions
    for line in ("hf download alesha-pro/Qwen4-35B-A3B-GSQ-RCO-Uncensored-GGUF", "python configs/prepare.py qwen4",
                 "bin/tundra serve --config qwen4.json", "Dry run: nothing was downloaded or started."):
        assert line in screen.text
    code, screen = go(["--yes", "--dry-run", "--model", "hy41", *mock("4x-rtx3090-512gb-nvme")])
    assert code == 0 and not screen.ran and "configs/launch.py" in screen.text and "--print-config > hy41" in screen.text


def test_yes_refuses_an_experimental_pick_and_an_empty_computer():
    code, screen = go(["--yes", *mock("rtx3070-8gb-32gb")])
    assert code == wizard.NOTHING_FITS and not screen.ran and "--option qwen4-ud-iq2xs-small" in screen.text
    code, screen = go(["--yes", "--option", "qwen4-ud-iq2xs-small", *mock("rtx3070-8gb-32gb")])
    assert code == 0 and "bin/tundra serve --config ud.json --max-context 32768" in screen.text
    code, screen = go(["--yes", *mock("no-nvidia-gpu")])
    assert code == wizard.NOTHING_FITS and "Nothing can be set up" in screen.text and not screen.ran


def test_wrong_words_are_usage_errors(capsys):
    assert go(["--plan", "--model", "llama", *mock("rtx3090-24gb-64gb-nvme")])[0] == wizard.USAGE
    assert "Known models" in capsys.readouterr().err
    assert go(["--plan", "--mock-hardware", "no-such-file.json"])[0] == wizard.USAGE
    for wrong in (["--kv-type", "int3"], ["--context", "many"], ["--context", "12"], ["--gpus", "0,0"], ["--gpus", "x"]):
        with pytest.raises(SystemExit):
            go(["--plan", *wrong, *mock("rtx3090-24gb-64gb-nvme")])
    capsys.readouterr()
    assert wizard.context_size("64k") == 65536 and wizard.context_size("131072") == 131072
    assert wizard.gpu_list("0,2") == [0, 2]


def test_enter_takes_the_recommended_answer():
    code, screen = go(mock("rtx3090-24gb-64gb-nvme"), Screen([""]))
    assert code == 0 and not screen.ran and len(screen.questions) == 1 and "Enter = 1" in screen.questions[0]
    assert "> 1. Qwen4-35B-A3B, GSQ-RCO IQ3_XXS" in screen.text.replace("  >", ">")
    assert "python configs/prepare.py qwen4" in screen.text
    code, screen = go(mock("rtx3090-24gb-64gb-nvme"), Screen(["9", "2"]))
    assert code == 0 and "Type a number from 1 to" in screen.text
    code, screen = go(mock("rtx3090-24gb-64gb-nvme"), Screen(["q"]))
    assert code == 0 and screen.lines[-1] == "Nothing was changed." and "Download the weights" not in screen.text
    code, screen = go(mock("rtx3090-24gb-64gb-nvme"), Screen([]))        # the input was closed
    assert code == 0 and "Stopped." in screen.text


def test_choose_every_setting_myself():
    # c, then Inkling (5th model), IQ2_S (2nd setup), KV q8 (5th row), 65,536 tokens (3rd row), cards 2,3.
    code, screen = go(mock("4x-rtx3090-512gb-nvme"), Screen(["c", "5", "2", "5", "3", "3"]))
    assert code == 0 and not screen.ran
    assert [q.split("?")[0] for q in screen.questions[-1:]] == ["Which cards"]
    assert "bin/tundra serve --config inkling.json --max-context 65536 --kv-type q8" in screen.text
    assert 'set "gpu": [3] in inkling.json' in screen.text
    assert 'hf download alesha-pro/Inkling-2-Mini-GSQ-RCO-Uncensored-GGUF --include "Inkling-2-Mini-GSQ-RCO-IQ2_S.gguf"' in screen.text
    # Cards that cannot hold the choice are said, and the setup stays on the cards the wizard chose.
    code, screen = go(mock("4x-rtx3090-512gb-nvme"), Screen(["c", "4", "5", "1", "1", "0,1"]))
    assert code == 0 and "That choice does not work on these cards" in screen.text
    assert "bin/tundra serve --config hy41-4x.json --tp 4" in screen.text


def one_card_system():
    system = rig()
    system.commands["--query-gpu="] = RIG_GPUS.splitlines()[1] + "\n"
    system.commands["--query-compute-apps="] = ""
    system.free_gib = 400
    return system


def test_a_real_run_goes_through_every_step_in_order(tmp_path):
    (tmp_path / "bin").mkdir()
    name = "tundra.cmd" if os.name == "nt" else "tundra"
    (tmp_path / "bin" / name).write_text("", encoding="utf-8")
    code, screen = go(["--yes", "--model", "qwen4"], system=one_card_system(), root=tmp_path)
    assert code == 0 and not screen.questions
    assert [step["argv"][:3] for step in screen.ran] == [
        ["/usr/bin/hf", "download", "alesha-pro/Qwen4-35B-A3B-GSQ-RCO-Uncensored-GGUF"],
        [sys.executable, "configs/prepare.py", "qwen4"],
        [str(tmp_path / "bin" / name), "serve", "--config"]]
    assert screen.ran[0]["argv"][-2:] == ["--local-dir", "models/qwen4"] and "mmproj-F16.gguf" in screen.ran[0]["argv"]
    assert all(step["cwd"] == str(tmp_path) for step in screen.ran)
    assert screen.ran[2]["argv"][3:] == ["qwen4.json"] and "http://127.0.0.1:8080/" in screen.text
    # An unactivated venv: hf sits next to the Python that runs the wizard.
    assert wizard.downloader(lambda name: None) in (None, str(Path(sys.executable).parent / "hf"),
                                                    str(Path(sys.executable).parent / "hf.exe"))
    # --no-serve stops after the profile.
    code, screen = go(["--yes", "--model", "qwen4", "--no-serve"], system=one_card_system(), root=tmp_path)
    assert code == 0 and len(screen.ran) == 2 and "Ready. Start the server with:" in screen.text
    # A source checkout has no bin/tundra: the same server is started through terminal/strata.py.
    assert wizard.launcher(tmp_path / "elsewhere") == [sys.executable, str(tmp_path / "elsewhere/terminal/strata.py")]


def test_a_real_run_with_launch_writes_and_edits_the_profile(tmp_path):
    system = rig()
    system.commands["--query-compute-apps="] = ""
    code, screen = go(["--yes", "--option", "hy41-gsq-iq2xxs-2x", "--gpus", "1,3", "--no-serve"], system=system, root=tmp_path)
    assert code == 0
    step = screen.ran[1]
    assert step["argv"][1:4] == ["configs/launch.py", "2", "--weights"] and step["argv"][-1] == "--print-config"
    assert step["env"] == {"CUDA_VISIBLE_DEVICES": "1,3"} and step["stdout"] == str(tmp_path / "hy41-2x.json")
    assert json.loads((tmp_path / "hy41-2x.json").read_text(encoding="utf-8"))["port"] == 8080
    assert "bin/tundra serve --config hy41-2x.json --tp 2" in screen.text
    # Nano on four cards: prepare.py writes nano.json, then the wizard sets the placement and the cards.
    (tmp_path / "nano.json").write_text(json.dumps({"args": ["--placement", "split"], "port": 8080}), encoding="utf-8")
    code, screen = go(["--yes", "--option", "nano-mxfp4-4x-tp", "--no-serve"], system=system, root=tmp_path)
    assert code == 0
    edited = json.loads((tmp_path / "nano.json").read_text(encoding="utf-8"))
    assert edited["args"] == ["--placement", "tp4"] and edited["gpu"] == [0, 1, 2, 3]


def test_a_real_run_stops_before_it_can_do_harm(tmp_path, monkeypatch):
    system = one_card_system()
    monkeypatch.setattr(wizard.sys, "executable", str(tmp_path / "python"))
    code, screen = go(["--yes", "--model", "qwen4"], system=system, root=tmp_path, tools=())
    assert code == wizard.MISSING_TOOL and not screen.ran and "pip install huggingface_hub" in screen.text
    system.free_gib = 3
    code, screen = go(["--yes", "--model", "qwen4"], system=system, root=tmp_path)
    assert code == wizard.STEP_FAILED and not screen.ran and "Not enough free disk space" in screen.text
    system.free_gib = 400
    other = tmp_path / "models/qwen4/Qwen4-35B-A3B-GSQ-RCO-IQ2_M-00001-of-00002.gguf"
    other.parent.mkdir(parents=True)
    other.touch()
    code, screen = go(["--yes", "--model", "qwen4"], system=system, root=tmp_path)
    assert code == wizard.STEP_FAILED and not screen.ran and "one quant per folder" in screen.text
    other.unlink()
    failing = Screen()
    failing.codes = [0, 1]
    code, screen = go(["--yes", "--model", "qwen4"], failing, system=system, root=tmp_path)
    assert code == wizard.STEP_FAILED and len(screen.ran) == 2 and "exit code 1" in screen.text
    # With questions: n to the download leaves everything as it was.
    code, screen = go(["--model", "qwen4"], Screen(["", "n"]), system=system, root=tmp_path)
    assert code == 0 and not screen.ran and screen.lines[-1] == "Nothing was changed."
    code, screen = go(["--model", "qwen4"], Screen(["", "", "n"]), system=system, root=tmp_path)
    assert code == 0 and len(screen.ran) == 2 and "Ready. Start the server with:" in screen.text


def test_dry_run_on_the_real_computer_runs_nothing(tmp_path):
    code, screen = go(["--yes", "--dry-run"], system=one_card_system(), root=tmp_path, tools=())
    assert code == 0 and not screen.ran and "Dry run: nothing was downloaded or started." in screen.text
    assert not list(tmp_path.iterdir())


# ---------------------------------------------------------------- how it is started and shipped

def test_command_lines_run_as_documented():
    """python configs/wizard.py and python configs/recommend.py work from any folder, with nothing installed."""
    env = {key: value for key, value in os.environ.items() if key != "PYTHONPATH"}
    file = str(HARDWARE / "rtx3060-12gb-32gb.json")
    for words in (["wizard.py", "--plan"], ["recommend.py"]):
        done = subprocess.run([sys.executable, "-S", str(ROOT / "configs" / words[0]), *words[1:], "--mock-hardware", file],
                              capture_output=True, text=True, env=env, cwd=str(Path(file).parent))
        assert done.returncode == 0, done.stderr
        assert "== Best overall ==" in done.stdout and NOT_MEASURED in done.stdout
    done = subprocess.run([sys.executable, "-S", str(ROOT / "configs/recommend.py"), "--json", "--mock-hardware", file],
                          capture_output=True, text=True, env=env)
    assert json.loads(done.stdout)["plan"]["recommended"] == "qwen4-ud-iq2xs"


def test_only_the_standard_library_is_imported():
    allowed = {"argparse", "fnmatch", "glob", "json", "math", "os", "platform", "re", "shlex", "shutil", "subprocess",
               "sys", "pathlib", "ctypes", "hardware_probe", "recommend"}
    for name in ("hardware_probe.py", "recommend.py", "wizard.py"):
        text = (ROOT / "configs" / name).read_text(encoding="utf-8")
        found = set(re.findall(r"^\s*(?:import|from)\s+([A-Za-z_]\w*)", text, re.MULTILINE))
        assert found <= allowed, (name, found - allowed)
        ast.parse(text, name, feature_version=(3, 10))            # Python 3.10 reads it too


@pytest.mark.skipif(os.name == "nt", reason="start.sh is the Linux starter")
def test_start_sh(tmp_path):
    script = ROOT / "start.sh"
    assert os.access(script, os.X_OK) and script.read_text(encoding="utf-8").startswith("#!/bin/sh\n")
    done = subprocess.run(["sh", str(script), "--plan", "--mock-hardware", str(HARDWARE / "no-nvidia-gpu.json")],
                          capture_output=True, text=True, cwd=tmp_path)
    assert done.returncode == 0, done.stderr
    assert "GPU      none found" in done.stdout and "Nothing was downloaded or started." in done.stdout
    text = (ROOT / "start.ps1").read_text(encoding="utf-8")
    assert 'configs\\wizard.py" @args' in text and "exit $LASTEXITCODE" in text and "$PSScriptRoot" in text


def test_the_package_ships_the_wizard():
    text = (ROOT / "downstream/ci/package.py").read_text(encoding="utf-8")
    for name in ("wizard.py", "hardware_probe.py", "recommend.py", "catalog.json", "start.ps1", "start.sh"):
        assert '"%s"' % name in text, name
    assert "configs/wizard.py" in (ROOT / "downstream/docs/BUILDING.md").read_text(encoding="utf-8")


@pytest.mark.parametrize("windows", [False, True])
def test_the_staged_release_runs_the_wizard(tmp_path, monkeypatch, windows):
    """Stage both layouts without a CUDA toolkit, as test_package_programs.py does, and plan from inside."""
    from types import SimpleNamespace

    import package

    monkeypatch.setattr(package, "WIN", windows)
    monkeypatch.setattr(package, "SUFFIX", ".exe" if windows else "")
    monkeypatch.setattr(package, "PLATFORM", ("windows" if windows else "linux") + "-x86_64")
    monkeypatch.setattr(package, "stage_windows_runtime", lambda folder: None)
    monkeypatch.setattr(package, "subprocess", SimpleNamespace(
        check_output=package.subprocess.check_output, run=lambda *args, **kwargs: None))
    for path in package.programs(tmp_path):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"runner")
        path.chmod(0o755)
    folder = tmp_path / "release"
    manifest = package.stage(tmp_path, folder, package.PRODUCT_VERSION, ["sm_86"])
    listed = {item["path"] for item in manifest["files"]}
    starter = "start.ps1" if windows else "start.sh"
    assert {starter, "configs/wizard.py", "configs/hardware_probe.py", "configs/recommend.py", "configs/catalog.json",
            "configs/prepare.py", "configs/launch.py"} <= listed
    assert ("start.sh" if windows else "start.ps1") not in listed
    assert not [name for name in listed if "test_wizard" in name or name.startswith("downstream/ci")]
    done = subprocess.run([sys.executable, "-S", str(folder / "configs/wizard.py"), "--yes", "--model", "inkling",
                           "--mock-hardware", str(HARDWARE / "rtx3060-12gb-32gb.json")], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    assert "python configs/prepare.py inkling" in done.stdout and "mmproj-Inkling-2-Mini-BF16.gguf" in done.stdout
    if not windows and os.name != "nt":
        assert os.access(folder / "start.sh", os.X_OK)
        # The release's own launcher is what a real run starts.
        assert wizard.launcher(folder) == [str(folder / "bin/tundra")]


def test_the_two_projects_that_shaped_the_wizard_are_credited():
    """ODS and QEngine gave the ideas, and the probe adapts a few routines of QEngine. Each program says
    what it took and names the notice with the project's terms. The two notice files are shared with
    other parts of Tundra and are not added by the wizard."""
    def head(name):
        return " ".join(ast.get_docstring(ast.parse((ROOT / "configs" / name).read_text(encoding="utf-8"))).split())

    for name in ("recommend.py", "wizard.py"):
        for word in ("ODS by Osmantic (Apache-2.0)", "QEngine by Krzysztof Jagus (MIT)", "This file uses no code of either",
                     "notices/ODS-OSMANTIC-APACHE-2.0.txt", "notices/QENGINE-BPX03-MIT.txt"):
            assert word in head(name), (name, word)
    for word in ("Portions adapted from QEngine, tools/setup/hw.py, Copyright (c) 2026 Krzysztof Jagus",
                 "MIT terms in notices/QENGINE-BPX03-MIT.txt", "ODS by Osmantic (Apache-2.0, notices/ODS-OSMANTIC-APACHE-2.0.txt)",
                 "No ODS code is used here"):
        assert word in head("hardware_probe.py"), word
    # Tundra's own files are MIT. The license gate refuses any other tag in a source file.
    for path in (ROOT / "configs/hardware_probe.py", ROOT / "configs/recommend.py", ROOT / "configs/wizard.py",
                 ROOT / "start.sh", ROOT / "start.ps1", Path(__file__)):
        tags = re.findall(r"SPDX-License-" r"Identifier:\s*(\S+)", path.read_text(encoding="utf-8"))
        assert tags == ["MIT"], (path.name, tags)


def test_new_files_name_no_machine_and_keep_plain_punctuation():
    files = [ROOT / "configs" / name for name in ("wizard.py", "hardware_probe.py", "recommend.py", "catalog.json")]
    files += [ROOT / "start.sh", ROOT / "start.ps1", Path(__file__)]
    files += sorted(HARDWARE.glob("*.json")) + [HARDWARE.parent / "downloads.json"]
    for path in files:
        text = path.read_text(encoding="utf-8")
        for bad in ("/mnt/" + "nvme", "/home/" + "alexey", "/Users/" + "superalesha", "192.168." + "1."):
            assert bad not in text, (path.name, bad)
        for mark in (chr(0x2014), chr(0x2013), chr(0xab), chr(0xbb)):
            assert mark not in text, (path.name, hex(ord(mark)))
    assert io.StringIO((ROOT / "configs/catalog.json").read_text(encoding="utf-8")).read().isascii()
