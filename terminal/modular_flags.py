"""The unified modular flags of `serve`, the same for every model family.

    --parallel tp|ep|hybrid          TUNDRA_PARALLEL
    --tp 1|2|4                       TUNDRA_TP            (STRATA_TP)
    --ep 1|2|4                       TUNDRA_EP            (STRATA_EP)
    --offload vram|ram|nvme          TUNDRA_OFFLOAD
    --expert-predictor FILE.gguf     TUNDRA_EXPERT_PREDICTOR
    --cvec FILE.gguf[:SCALE]         TUNDRA_CVEC          (repeatable; ';' between entries)
    --cvec-scale SCALE               the scale of the --cvec before it (any finite number)
    --cvec-layers FIRST:LAST         TUNDRA_CVEC_LAYERS   (the layers of the --cvec before it)
    --lora FILE.gguf[:SCALE]         TUNDRA_LORA          (repeatable; ';' between entries)
    --specdec auto|dflash2|dfly|dspark|mtp|off   TUNDRA_SPECDEC
    --router-plugin NAME[:ARG]       TUNDRA_ROUTER_PLUGIN
    --looped-adapter FILE.gguf       TUNDRA_LOOPED_ADAPTER
    --max-context N                  TUNDRA_MAX_CONTEXT   (--context N is the same; 0 keeps the profile's)
    --kv-type auto|fp16|bf16|fp8|q8|q4   TUNDRA_KV_TYPE   (STRATA_KV_TYPE; --kv FORMAT is the same; auto keeps the profile's)
    --agent-template off|on          TUNDRA_AGENT_TEMPLATE=0|1   (--agent-mode is the same)
    --clock-inject off|on            TUNDRA_CLOCK_INJECT=0|1     (follows --agent-template until it is named)
    --reasoning-effort auto|none|low|medium|high|xhigh|max|chat|brainstorm   TUNDRA_REASONING_EFFORT
    --no-vision --no-prompt-cache --no-tools --no-thinking
                                     TUNDRA_DISABLE=vision,prompt-cache,tools,thinking

The Terminal checks them before anything starts and writes what was settled to the
environment, under both the TUNDRA_ and the STRATA_ name. `serve` reads them back
(terminal/serve/modular_env.py), checks them against the model family of the profile
and puts them into the arguments of the engine it starts. A flag the family's engine
cannot take stops the start with exit code 2: nothing is dropped in silence
(FAMILY_SUPPORT below). The engine's own parser reads the same grammar
(engine/include/tundra/core/cli_parser.hpp), so a flag means the same in `serve`
and in a direct run of an engine program. A flag wins over TUNDRA_<NAME>, which
wins over STRATA_<NAME>.

`--kv-type` is the one setting a run config can also name: its "kv_type" key. One source
decides, the first of these that names a format: the flag, the key, TUNDRA_KV_TYPE,
STRATA_KV_TYPE, the same two variables in the run config's "env" block, then auto, the
default, which changes nothing. An empty variable is not set. Only the source that
decides is checked: a wrong word there stops the start with exit code 2, and a wrong
word below it is not read. Every --kv-type and --kv on one command line is checked, and
the last one decides. `launch` takes the same two flags (strata_cli/launch/settings.py).

The agent flags (serve/agent_template.py) are for the server alone: no engine gets them,
and every family takes them.

`--parallel N` with a number keeps its meaning: the requests served at once.
Vision, Prompt Cache, Tools and Thinking stay on for every model that supports them
until a --no-... flag switches one off.

Standard library only: `--help`, `status` and the other light commands import this.
"""
from __future__ import annotations

import argparse
import math
import os
import re
import struct
from dataclasses import dataclass, field
from pathlib import Path

FAMILIES = ("hy41", "qwen4", "glimmer", "nano", "inkling", "dsv41")
PARALLEL_MODES = ("tp", "ep", "hybrid")
DEGREES = (1, 2, 4)
OFFLOAD_TIERS = ("vram", "ram", "nvme")
SPECDEC_KINDS = ("auto", "dflash2", "dfly", "dspark", "mtp", "off")
#: --kv-type: how the KV cache is stored, in the order a refusal lists the words. auto keeps the
#: profile's own arguments and the engine's rule.
KV_TYPES = ("auto", "fp16", "bf16", "fp8", "q8", "q4")
#: Other spellings of the same formats. Any case is read.
KV_ALIASES = {"f16": "fp16", "fp8_e4m3": "fp8", "e4m3": "fp8", "int8": "q8", "q8_0": "q8", "i8": "q8",
              "int4": "q4", "q4_0": "q4", "q4_1": "q4", "i4": "q4"}
#: Bits one stored value takes. auto has no entry: the engine decides.
KV_BITS = {"fp16": 16, "bf16": 16, "fp8": 8, "q8": 8, "q4": 4}
# A 768-byte header per 16,384 values adds 0.375 bits per value.
KVARN_BITS = {f"kvarn{bits}": bits + 0.375 for bits in range(2, 9)}
KV_TYPES += tuple(KVARN_BITS)
KV_BITS.update(KVARN_BITS)
#: The run config keys that name the format.
KV_KEY = "kv_type"
K_KEY = "k_type"
V_KEY = "v_type"
#: --reasoning-effort: auto keeps the profile's level. chat and brainstorm are modes of --agent-template.
EFFORTS = ("auto", "none", "low", "medium", "high", "xhigh", "max", "chat", "brainstorm")
SWITCH_WORDS = {"on": True, "1": True, "true": True, "yes": True, "off": False, "0": False, "false": False, "no": False}
CAPABILITIES = ("vision", "prompt_cache", "tools", "thinking")

ENV_PREFIX = "TUNDRA_"
LEGACY_ENV_PREFIX = "STRATA_"
#: The commands that take the flags. Everything else is left to its own parser.
COMMANDS = ("serve",)
#: The variables this module owns, without their prefix.
ENV_NAMES = ("PARALLEL", "TP", "EP", "OFFLOAD", "EXPERT_PREDICTOR", "CVEC", "CVEC_SCALE_FLAG", "CVEC_LAYERS",
             "CVEC_START", "CVEC_GATE", "CVEC_DEADLINE", "LORA", "LORA_SCALE_FLAG", "SPECDEC",
             "ROUTER_PLUGIN", "LOOPED_ADAPTER", "MAX_CONTEXT", "DISABLE",
             "KV_TYPE", "KV_TYPE_FLAG", "K_TYPE", "K_TYPE_FLAG", "V_TYPE", "V_TYPE_FLAG",
             "KV_TAIL", "KV_TAIL_FLAG", "AGENT_TEMPLATE", "CLOCK_INJECT", "REASONING_EFFORT")

_NUMBER = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")
_PLUGIN = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]*(?::.+)?", re.DOTALL)
_FLOAT32_MAX = 3.4028234663852886e38
_INTEGER = re.compile(r"[+-]?[0-9]+")
_VALUE_FLAGS = ("--tp", "--ep", "--offload", "--expert-predictor", "--cvec", "--cvec-scale", "--cvec-layers",
                "--cvec-start", "--cvec-gate", "--cvec-deadline", "--lora",
                "--specdec", "--router-plugin", "--looped-adapter", "--max-context", "--context",
                "--kv-type", "--kv", "--k-type", "--k", "--v-type", "--v", "--kv-tail",
                "--agent-template", "--agent-mode", "--clock-inject", "--reasoning-effort")
#: Two spellings of one flag: the value is kept under the first.
_ALIASES = {"--context": "--max-context", "--kv": "--kv-type", "--k": "--k-type", "--v": "--v-type", "--agent-mode": "--agent-template"}
#: The largest context the engine's parser reads (a C int).
_INT_MAX = 2**31 - 1
#: Flags that change the --cvec written before them.
_CVEC_FOLLOWERS = ("--cvec-scale", "--cvec-layers", "--cvec-start", "--cvec-gate", "--cvec-deadline")
CVEC_GATES = ("think", "always")
_SWITCHES = {"--no-vision": "vision", "--no-prompt-cache": "prompt_cache", "--no-tools": "tools",
             "--no-thinking": "thinking"}

HELP = """\
modular engine options (every model family):
  --parallel tp|ep|hybrid      how several GPUs share the model (TUNDRA_PARALLEL);
                               by default it follows --tp and --ep. A number keeps
                               its meaning: the requests served at once
  --tp 1|2|4                   tensor parallel degree (TUNDRA_TP, default 1)
  --ep 1|2|4                   expert parallel degree (TUNDRA_EP, default 1)
  --offload vram|ram|nvme      where experts live beyond VRAM (TUNDRA_OFFLOAD, default vram)
  --expert-predictor FILE.gguf a trained predictor that prefetches experts (TUNDRA_EXPERT_PREDICTOR)
  --cvec FILE.gguf[:SCALE]     or FILE.ncb for Nano SM86, repeatable (TUNDRA_CVEC, ';' between entries);
                               a negative scale steers away from the direction
  --cvec-scale SCALE           the scale of the --cvec before it
  --cvec-layers FIRST:LAST     the layers of the --cvec before it (TUNDRA_CVEC_LAYERS)
  --cvec-start N               reasoning token index to activate additive --cvec (TUNDRA_CVEC_START, default 1024)
  --cvec-gate think|always     conditional reasoning gate for additive --cvec (TUNDRA_CVEC_GATE, default think)
  --cvec-deadline N            optional hardened reasoning deadline exit window (TUNDRA_CVEC_DEADLINE, default 0)
  --lora FILE.gguf[:SCALE]     a runtime GGUF LoRA adapter, repeatable (TUNDRA_LORA, ';' between entries;
                               default scale 1.0, 0 is a no-op)
  --specdec auto|dflash2|dfly|dspark|mtp|off
                               speculative decoding (TUNDRA_SPECDEC, default auto)
  --router-plugin NAME[:ARG]   a custom expert router hook (TUNDRA_ROUTER_PLUGIN)
  --looped-adapter FILE.gguf   or FILE.safetensors for recurrent depth (TUNDRA_LOOPED_ADAPTER)
  --max-context N              the context in tokens (TUNDRA_MAX_CONTEXT); --context N is
                               the same. 0 or not given: the context the profile sets
  --kv-type auto|fp16|bf16|fp8|q8|q4
                               how the KV cache is stored (TUNDRA_KV_TYPE); --kv FORMAT is
                               the same. auto, the default, keeps the profile's arguments
                               and the engine's rule. The flag wins over the profile's
                               "kv_type", which wins over TUNDRA_KV_TYPE, which wins
                               over STRATA_KV_TYPE
                               KVarN: kvarn2..kvarn8 (sets both K and V)
  --k-type FORMAT, --k FORMAT  key KV cache format for asymmetric pairs (TUNDRA_K_TYPE)
  --v-type FORMAT, --v FORMAT  value KV cache format for asymmetric pairs (TUNDRA_V_TYPE)
  --kv-tail N                  exact KV tokens (default 0, TUNDRA_KV_TAIL or STRATA_KV_TAIL)
  --agent-template off|on      working rules for agents in the system message: which tools
                               there are, effort modes, honest reports (TUNDRA_AGENT_TEMPLATE=0|1,
                               default off); --agent-mode is the same
  --clock-inject off|on        the UTC time and the step number at the start of each reply's
                               thinking, so the prompt cache stays valid (TUNDRA_CLOCK_INJECT=0|1);
                               on with --agent-template on, else off
  --reasoning-effort auto|none|low|medium|high|xhigh|max|chat|brainstorm
                               the thinking level of requests that name none
                               (TUNDRA_REASONING_EFFORT, default auto: the profile's). minimal
                               is low. chat and brainstorm need --agent-template on
  --no-vision --no-prompt-cache --no-tools --no-thinking
                               switch off what is on by default when the model supports it
                               (TUNDRA_DISABLE=vision,prompt-cache,tools,thinking)

A flag the model family of the profile cannot take stops the start with exit code 2.
"""


class ModularFlagError(ValueError):
    """One or more flags or variables are wrong. `errors` holds a line for each."""

    exit_code = 2

    def __init__(self, errors):
        self.errors = list(errors)
        super().__init__("; ".join(self.errors))


@dataclass
class ControlVec:
    path: str
    scale: float = 1.0
    layer_begin: int = 0                # the first layer it steers
    layer_end: int = -1                 # the last one; -1 is the model's last layer
    start: int | None = None            # reasoning token threshold (t_think >= start); None = GGUF/engine default
    gate: str | None = None             # "think" | "always"; None = GGUF/engine default
    deadline: int | None = None         # optional hardened deadline exit remaining tokens; None = 0/off
    scale_explicit: bool = field(default=True, compare=False)

    def spec(self) -> str:
        return f"{self.path}:{self.scale!r}"

    def ranged(self) -> bool:
        return self.layer_begin != 0 or self.layer_end != -1

    def layers(self) -> str:
        """`FIRST:LAST`, or nothing when it steers every layer."""
        return f"{self.layer_begin}:{self.layer_end}" if self.ranged() else ""


@dataclass
class LoraAdapter:
    path: str
    scale: float = 1.0
    scale_explicit: bool = field(default=True, compare=False)

    def spec(self) -> str:
        return f"{self.path}:{self.scale!r}"


@dataclass
class ModularConfig:
    """What the flags and the environment ask for. The defaults are the engine's."""

    parallel: str = "single"            # single, tp, ep or hybrid
    parallel_explicit: bool = False     # --parallel or TUNDRA_PARALLEL named the mode
    tp: int = 1
    ep: int = 1
    tp_named: bool = False              # --tp or TUNDRA_TP was given: `--tp 1` then replaces a profile's own degree
    ep_named: bool = False
    offload: str = "vram"
    expert_predictor: str = ""
    cvec: list = field(default_factory=list)
    lora: list = field(default_factory=list)
    specdec: str = "auto"
    router_plugin: str = ""
    looped_adapter: str = ""
    max_context: int = 0                # tokens of context; 0 keeps what the profile sets
    kv_tail: int = 0
    kv_tail_flag: bool = False
    kv_tail_origin: str = ""
    k_type: str = ""
    k_type_flag: bool = False
    k_type_origin: str = ""
    v_type: str = ""
    v_type_flag: bool = False
    v_type_origin: str = ""
    kv_type: str = "auto"               # a word of KV_TYPES; auto keeps what the profile sets
    kv_type_flag: bool = False          # --kv-type was typed: it then wins over the run config's "kv_type"
    kv_type_origin: str = ""            # the variable the format came from (TUNDRA_KV_TYPE or STRATA_KV_TYPE), when one did
    kv_type_wrong: str = ""             # a variable's word that is no format: refused only when nothing above the variable decides
    vision: bool = True
    prompt_cache: bool = True
    tools: bool = True
    thinking: bool = True
    agent_template: bool = False        # the working rules for agents (serve/agent_template.py)
    clock_inject: bool | None = None    # None follows agent_template
    reasoning_effort: str = "auto"      # a word of EFFORTS; auto keeps what the profile sets

    def agent(self) -> dict:
        """What serve/agent_template.py is told, or nothing when all three settings are at their defaults."""
        given = {"template": self.agent_template, "clock": self.clock_inject,
                 "effort": None if self.reasoning_effort == "auto" else self.reasoning_effort}
        return given if any(value not in (None, False) for value in given.values()) else {}

    def _agent_argv(self) -> list:
        argv = ["--agent-template", "on"] if self.agent_template else []
        if self.clock_inject is not None:
            argv += ["--clock-inject", "on" if self.clock_inject else "off"]
        return argv + (["--reasoning-effort", self.reasoning_effort] if self.reasoning_effort != "auto" else [])

    def split_named(self) -> bool:
        """Did the command line or the environment say how the cards share the model? Then a profile's own split gives way."""
        return self.parallel_explicit or self.tp_named or self.ep_named

    def ranks(self) -> int:
        """How many GPUs the degrees ask for. One rank is one GPU, whatever --parallel says."""
        return max(self.tp, self.ep) if self.parallel != "hybrid" else self.tp * self.ep

    def disabled(self) -> list:
        """The capabilities switched off, in the order of CAPABILITIES."""
        return [name for name in CAPABILITIES if not getattr(self, name)]

    def engine_settings(self) -> list:
        """The flags that reach the engine (everything but the agent flags and the four --no-... switches), as typed."""
        argv, agent = self.to_argv(), self._agent_argv()
        return [word for word in argv[:len(argv) - len(agent)] if word not in _SWITCHES]

    def to_env(self, legacy: bool = True) -> dict:
        """The settings that differ from the defaults, as TUNDRA_ variables (and their
        STRATA_ twins with `legacy`): what the engine's own parser reads back."""
        values = {}
        if self.parallel_explicit:
            values["PARALLEL"] = self.parallel
        if self.tp != 1 or self.tp_named:
            values["TP"] = str(self.tp)
        if self.ep != 1 or self.ep_named:
            values["EP"] = str(self.ep)
        if self.offload != "vram":
            values["OFFLOAD"] = self.offload
        if self.expert_predictor:
            values["EXPERT_PREDICTOR"] = self.expert_predictor
        if self.cvec:
            values["CVEC"] = ";".join(vec.spec() for vec in self.cvec)
            if any(vec.scale_explicit and vec.scale == 1.0 for vec in self.cvec):
                values["CVEC_SCALE_FLAG"] = ";".join("1" if vec.scale_explicit else "0" for vec in self.cvec)
            if any(vec.ranged() for vec in self.cvec):      # one entry for each vector, in the same order
                values["CVEC_LAYERS"] = ";".join(vec.layers() for vec in self.cvec)
            if any(vec.start is not None for vec in self.cvec):
                values["CVEC_START"] = ";".join("" if vec.start is None else str(vec.start) for vec in self.cvec)
            if any(vec.gate is not None for vec in self.cvec):
                values["CVEC_GATE"] = ";".join("" if vec.gate is None else vec.gate for vec in self.cvec)
            if any(vec.deadline is not None for vec in self.cvec):
                values["CVEC_DEADLINE"] = ";".join("" if vec.deadline is None else str(vec.deadline) for vec in self.cvec)
        if self.lora:
            values["LORA"] = ";".join(item.spec() for item in self.lora)
            if any(item.scale_explicit and item.scale == 1.0 for item in self.lora):
                values["LORA_SCALE_FLAG"] = ";".join("1" if item.scale_explicit else "0" for item in self.lora)
        if self.specdec != "auto":
            values["SPECDEC"] = self.specdec
        if self.router_plugin:
            values["ROUTER_PLUGIN"] = self.router_plugin
        if self.looped_adapter:
            values["LOOPED_ADAPTER"] = self.looped_adapter
        if self.max_context:
            values["MAX_CONTEXT"] = str(self.max_context)
        # A word a source named, auto too: auto in TUNDRA_KV_TYPE decides as auto in the flag does, over what is below it.
        named = self.kv_type_wrong or (self.kv_type if self.kv_type != "auto" or self.kv_type_flag or self.kv_type_origin else "")
        if named and (self.kv_type_flag or not self.kv_type_origin):
            values["KV_TYPE"] = named
        if self.kv_tail_flag or (self.kv_tail and not self.kv_tail_origin):
            values["KV_TAIL"] = str(self.kv_tail)
        if self.kv_tail_flag:
            values["KV_TAIL_FLAG"] = "1"
        if self.k_type and (self.k_type_flag or not self.k_type_origin):
            values["K_TYPE"] = self.k_type
        if self.k_type_flag:
            values["K_TYPE_FLAG"] = "1"
        if self.v_type and (self.v_type_flag or not self.v_type_origin):
            values["V_TYPE"] = self.v_type
        if self.v_type_flag:
            values["V_TYPE_FLAG"] = "1"
        if self.kv_type_flag:                               # `--kv-type auto` too: it replaces the run config's key
            values["KV_TYPE_FLAG"] = "1"
        if self.agent_template:
            values["AGENT_TEMPLATE"] = "1"
        if self.clock_inject is not None:
            values["CLOCK_INJECT"] = "1" if self.clock_inject else "0"
        if self.reasoning_effort != "auto":
            values["REASONING_EFFORT"] = self.reasoning_effort
        disabled = [name.replace("_", "-") for name in CAPABILITIES if not getattr(self, name)]
        if disabled:
            values["DISABLE"] = ",".join(disabled)
        out = {ENV_PREFIX + key: value for key, value in values.items()}
        if legacy:
            out.update({LEGACY_ENV_PREFIX + key: value for key, value in values.items()})
        if self.kv_tail_origin:
            out[self.kv_tail_origin] = str(self.kv_tail)
        if self.k_type and self.k_type_origin and "K_TYPE" not in values:
            out[self.k_type_origin] = self.k_type
        if self.v_type and self.v_type_origin and "V_TYPE" not in values:
            out[self.v_type_origin] = self.v_type
        if named and "KV_TYPE" not in values:               # a variable's own word stays under its own name: the start names it
            out[self.kv_type_origin] = named
        return out

    def to_argv(self) -> list:
        """The same settings as flags, for a direct run of an engine program."""
        argv = []
        if self.parallel_explicit:
            argv += ["--parallel", self.parallel]
        if self.tp != 1 or self.tp_named:
            argv += ["--tp", str(self.tp)]
        if self.ep != 1 or self.ep_named:
            argv += ["--ep", str(self.ep)]
        if self.offload != "vram":
            argv += ["--offload", self.offload]
        if self.expert_predictor:
            argv += ["--expert-predictor", self.expert_predictor]
        for vec in self.cvec:
            argv += ["--cvec", vec.spec() if (vec.scale_explicit or vec.scale != 1.0) else vec.path]
            if vec.ranged():
                argv += ["--cvec-layers", vec.layers()]
            if vec.start is not None:
                argv += ["--cvec-start", str(vec.start)]
            if vec.gate is not None:
                argv += ["--cvec-gate", vec.gate]
            if vec.deadline is not None:
                argv += ["--cvec-deadline", str(vec.deadline)]
        for item in self.lora:
            argv += ["--lora", item.spec() if (item.scale_explicit or item.scale != 1.0) else item.path]
        if self.specdec != "auto":
            argv += ["--specdec", self.specdec]
        if self.router_plugin:
            argv += ["--router-plugin", self.router_plugin]
        if self.looped_adapter:
            argv += ["--looped-adapter", self.looped_adapter]
        if self.max_context:
            argv += ["--max-context", str(self.max_context)]
        if self.kv_type != "auto" or self.kv_type_flag:
            argv += ["--kv-type", self.kv_type]
        if self.k_type:
            argv += ["--k-type", self.k_type]
        if self.v_type:
            argv += ["--v-type", self.v_type]
        if self.kv_tail or self.kv_tail_flag:
            argv += ["--kv-tail", str(self.kv_tail)]
        argv += [flag for flag, name in _SWITCHES.items() if not getattr(self, name)]
        return argv + self._agent_argv()


@dataclass(frozen=True)
class FamilySupport:
    """What the packaged engine of one model family takes from `serve`. Everything else is refused."""

    label: str                          # the family as the documentation names it
    tp: tuple = (1,)                    # --tp degrees
    ep: tuple = (1,)                    # --ep degrees
    offload: tuple = ("vram",)          # --offload tiers
    specdec: tuple = ("auto", "off")    # --specdec kinds
    cvec: int = 0                       # control vectors at once: 0, 1 or MANY
    cvec_scale: bool = True             # a --cvec scale other than 1
    cvec_layers: bool = True            # --cvec-layers
    cvec_shared_layers: bool = False    # every vector has to name the same layers
    lora: int = 0                       # runtime GGUF LoRA adapters at once: 0, 1 or MANY
    expert_predictor: bool = False
    router_plugin: bool = False
    looped_adapter: bool = False
    extended_kv: bool = False
    prompt_cache_switch: bool = True    # --no-prompt-cache
    context: tuple = ("--max-context",)  # --max-context: the engine's own flag, then other spellings a profile may use
    multi_gpu: str = ""                 # how this family uses several cards when it is not --tp / --ep
    notes: dict = field(default_factory=dict, hash=False, compare=False)


MANY = 64
#: The families' engines as packaged. `serve` checks a start against this table, and the README table is written
#: from it: a new engine ability is one more word here and one more branch in serve/modular_env.py.
FAMILY_SUPPORT = {
    "hy41": FamilySupport(
        "Hy4.1", tp=(1, 2, 4), ep=(1, 2, 4), offload=OFFLOAD_TIERS, specdec=("auto", "dfly", "mtp", "off"), cvec=MANY,
        lora=MANY, context=("--context", "--max-context"),
        notes={"offload": "ram and nvme place the Engram table (--engram-mode)",
               "hybrid": "it shares the model by tensor parallel or by expert parallel, not both: "
                         "use --tp 2|4 or --ep 2|4"}),
    "qwen4": FamilySupport(
        "Qwen4", extended_kv=True, offload=OFFLOAD_TIERS, specdec=("auto", "dflash2", "mtp", "off"), cvec=MANY,
        cvec_shared_layers=True, lora=MANY, looped_adapter=True, context=("--max-context", "--max-ctx"),
        multi_gpu='it serves on one GPU; more cards are a layer split set in the profile ("gpu": [0, 1])'),
    "glimmer": FamilySupport(
        "Glimmer", extended_kv=True, cvec=1, lora=MANY, specdec=("auto", "dflash2", "off"),
        context=("--max-context", "--ctx", "--capacity", "--max-ctx"),
        multi_gpu="it is a dense model; two cards are a layer split set in the profile (--gpus 2)",
        notes={"offload": "a dense model has no experts to move"}),
    "nano": FamilySupport(
        "Nano", extended_kv=True, cvec=1, offload=("vram", "ram"), specdec=("auto", "mtp", "off"), context=("--ctx",),
        multi_gpu="it serves on one or two cards set in the profile (--gpus 2)",
        notes={"offload": "the experts the card cannot hold stay in RAM; there is no NVMe tier"}),
    "inkling": FamilySupport(
        "Inkling", offload=OFFLOAD_TIERS, specdec=("auto", "dspark", "off"), cvec=1, context=("--max-context", "--ctx"),
        multi_gpu='more cards are a layer split set in the profile ("gpu": [0, 1])'),
    "dsv41": FamilySupport(
        "DeepSeek V4.1", tp=(1, 2, 4), offload=OFFLOAD_TIERS, specdec=("auto", "dspark", "dfly", "off"),
        notes={"ep": "it shares the model by tensor parallel: use --tp 2 or --tp 4"}),
    # Engines of the Terminal that are not one of the six modular families: the four --no-... switches and
    # --max-context reach them.
    "hy4": FamilySupport("Hy4-Flash (.strata)", specdec=("auto", "dfly", "off"), context=("--max-context", "--context")),
    "ling32": FamilySupport("Ling-3.2-Air", prompt_cache_switch=False, context=("--ctx",)),
}


def family_errors(family: str, config: "ModularConfig") -> list:
    """Every setting of `config` the engine of `family` cannot take, one line each. An empty list starts."""
    rules = FAMILY_SUPPORT[family]
    name = rules.label
    errors = []

    def refuse(flag: str, why: str) -> None:
        errors.append(f"{flag}: {name} does not take it: {why}")

    if not rules.extended_kv:
        if config.kv_type in KVARN_BITS or config.k_type in KVARN_BITS or config.v_type in KVARN_BITS:
            refuse(f"--kv-type {config.kv_type}", "KVarN is unsupported")
        if config.k_type or config.v_type:
            refuse("--k-type/--v-type", "asymmetric KV is unsupported")
        if config.kv_tail or config.kv_tail_flag:
            refuse("--kv-tail", "Precision Tail is unsupported")
    if config.k_type and config.v_type and config.k_type != config.v_type:
        if (config.k_type, config.v_type) == ("q8", "q4") and family != "qwen4":
            refuse("--k-type q8 --v-type q4", "hybrid k8v4 is only supported on Qwen4")
    if config.kv_tail and config.kv_type in ("fp16", "bf16") and not (config.k_type or config.v_type):
        refuse("--kv-tail", "requires a compressed KV format")
    if config.parallel == "hybrid":
        refuse("--parallel hybrid", rules.notes.get("hybrid") or rules.notes.get("ep") or rules.multi_gpu
               or "no engine serves a hybrid split yet")
    else:
        if config.tp not in rules.tp:
            refuse(f"--tp {config.tp}", rules.multi_gpu or "it serves on one GPU")
        if config.ep not in rules.ep:
            refuse(f"--ep {config.ep}", rules.notes.get("ep") or rules.multi_gpu or "it serves on one GPU")
    if config.offload not in rules.offload:
        refuse(f"--offload {config.offload}", rules.notes.get("offload") or "its experts stay in VRAM")
    if config.specdec not in rules.specdec:
        refuse(f"--specdec {config.specdec}", "its drafters are " + ", ".join(rules.specdec[1:-1]) +
               " (auto picks the model's own, off drafts nothing)")
    if config.expert_predictor and not rules.expert_predictor:
        refuse("--expert-predictor", "its serve engine has no predictor hook")
    if config.router_plugin and not rules.router_plugin:
        refuse("--router-plugin", "its serve engine has no router hook")
    if config.looped_adapter and not rules.looped_adapter:
        refuse("--looped-adapter", "its serve engine loads no looped adapter")
    if config.cvec:
        if not rules.cvec:
            refuse("--cvec", "its serve engine loads no control vector")
        else:
            if len(config.cvec) > rules.cvec:
                refuse("--cvec", f"it loads one control vector, {len(config.cvec)} were given")
            if not rules.cvec_scale and any(vec.scale != 1.0 for vec in config.cvec):
                refuse("--cvec", "it applies the vector as the file has it: leave the scale out (1.0)")
            if not rules.cvec_layers and any(vec.ranged() for vec in config.cvec):
                refuse("--cvec-layers", "it applies the vector to the layers the file names")
            elif rules.cvec_shared_layers and len({vec.layers() for vec in config.cvec}) > 1:
                refuse("--cvec-layers", "every control vector of one start has to name the same layers")
            if rules.cvec > 1 and any("," in vec.path for vec in config.cvec):
                refuse("--cvec", "a control vector path cannot contain ','")
    if config.lora:
        if not rules.lora:
            refuse("--lora", "its serve engine loads no GGUF LoRA adapter yet")
        elif len(config.lora) > rules.lora:
            refuse("--lora", f"it loads at most {rules.lora} LoRA adapter(s), {len(config.lora)} were given")
        elif family == "hy41" and (config.tp > 1 or config.ep > 1) and any(item.scale != 0.0 for item in config.lora):
            refuse("--lora", "multi-GPU TP/EP with active --lora is not supported yet (use --tp 1)")
    if not config.prompt_cache and not rules.prompt_cache_switch:
        refuse("--no-prompt-cache", "its engine keeps the start of a conversation by itself and has no switch for it")
    return errors


def kv_tail(text):
    """All extended KV engines limit the tail to INT32_MAX tokens."""
    digits = str(text)
    if not re.fullmatch("[0-9]+", digits) or int(digits) > _INT_MAX:
        raise ValueError("expected a non-negative integer below 2^31")
    return int(digits)


def kv_type(text):
    """The canonical word of a KV format, whatever the case and the spelling; None when it is not one."""
    low = str(text).strip().lower() if isinstance(text, str) else ""
    return low if low in KV_TYPES else KV_ALIASES.get(low)


def kv_expected() -> str:
    """The words a refusal lists: auto, fp16, bf16, fp8, q8, q4, kvarn2..kvarn8."""
    return ", ".join(word for word in KV_TYPES if word not in KVARN_BITS) + ", kvarn2..kvarn8"


def kv_pair_label(k_word: str, v_word: str) -> str:
    return k_word if k_word == v_word else f"{k_word}/{v_word}"


def kv_pair_bits(k_word: str, v_word: str):
    kb, vb = KV_BITS.get(k_word), KV_BITS.get(v_word)
    return (kb + vb) / 2.0 if kb is not None and vb is not None else None


def resolve_kv_pair(kv_word: str, k_word: str = "", v_word: str = ""):
    """Resolve (kv_type, k_type, v_type) into (k_word, v_word) or raise ValueError."""
    if not k_word and not v_word:
        return kv_word, kv_word
    ks = k_word or (kv_word if kv_word and kv_word != "auto" else "")
    vs = v_word or (kv_word if kv_word and kv_word != "auto" else "")
    if not ks or not vs:
        raise ValueError("specify both --k-type and --v-type, or set --kv-type alongside one side")
    if ks == "auto" or vs == "auto":
        raise ValueError("--k-type and --v-type cannot be 'auto'")
    kk, vk = ks in KVARN_BITS, vs in KVARN_BITS
    if kk or vk:
        if not (kk and vk):
            raise ValueError(f"cannot mix KVarN and non-KVarN sides ({ks}, {vs})")
        return ks, vs
    if ks == vs or (ks, vs) == ("q8", "q4"):
        return ks, vs
    raise ValueError(f"unsupported asymmetric KV pair ({ks}, {vs})")


def kv_variable(environ):
    """(name, text) of the variable that names the KV format in `environ`: TUNDRA_KV_TYPE, else STRATA_KV_TYPE.
    None when neither has a word: an empty one is not set."""
    return _env(environ, "KV_TYPE")


def derive_parallel(tp: int, ep: int) -> str:
    """The mode two degrees imply: tp when only --tp is above 1, ep when only --ep is,
    hybrid when both are, one GPU when neither is."""
    if tp > 1 and ep > 1:
        return "hybrid"
    if tp > 1:
        return "tp"
    if ep > 1:
        return "ep"
    return "single"


def parse_cvec(text: str) -> ControlVec:
    """`FILE` or `FILE:SCALE`. The scale is any finite number: a negative one steers away
    from the direction. A Windows drive letter (C:\\vec.gguf) is part of the path.
    ValueError says what is wrong."""
    text = text.strip()
    if not text:
        raise ValueError("a file is expected")
    if ";" in text:
        raise ValueError("a control vector path cannot contain ';'")
    head, colon, tail = text.rpartition(":")
    if not colon or "/" in tail or "\\" in tail:
        return ControlVec(text, scale_explicit=False)
    if not _NUMBER.fullmatch(tail):
        if len(head) == 1 and head.isascii() and head.isalpha():
            return ControlVec(text, scale_explicit=False)     # C:steer.gguf
        raise ValueError(f"the scale after ':' must be a number, got '{tail}'")
    scale = float(tail)
    if not math.isfinite(scale) or abs(scale) > _FLOAT32_MAX:
        raise ValueError(f"the scale must be a finite number, got '{tail}'")
    if not head:
        raise ValueError("a file is expected before ':'")
    return ControlVec(head, scale + 0.0, scale_explicit=True)


def parse_lora(text: str) -> LoraAdapter:
    """`FILE` or `FILE:SCALE`. A Windows drive letter (C:\\adapter.lora.gguf) is part of
    the path. ValueError says what is wrong."""
    text = text.strip()
    if not text:
        raise ValueError("a file is expected")
    if ";" in text:
        raise ValueError("a LoRA adapter path cannot contain ';'")
    head, colon, tail = text.rpartition(":")
    if not colon or "/" in tail or "\\" in tail:
        return LoraAdapter(text, scale_explicit=False)
    if not tail.isascii() or not _NUMBER.fullmatch(tail):
        if len(head) == 1 and head.isascii() and head.isalpha():
            return LoraAdapter(text, scale_explicit=False)   # C:adapter.lora.gguf
        raise ValueError(f"the scale after ':' must be a number, got '{tail}'")
    significand = tail.split("e", 1)[0].split("E", 1)[0]
    has_nonzero_significand = any("1" <= ch <= "9" for ch in significand)
    scale = float(tail)
    if not math.isfinite(scale) or abs(scale) > _FLOAT32_MAX:
        raise ValueError(f"the scale must be a finite number, got '{tail}'")
    scale_f32 = struct.unpack("<f", struct.pack("<f", scale))[0]
    if has_nonzero_significand and scale_f32 == 0.0:
        raise ValueError(f"non-zero LoRA scale underflows 32-bit float to zero, got '{tail}'")
    if not head:
        raise ValueError("a file is expected before ':'")
    return LoraAdapter(head, 0.0 if not has_nonzero_significand else (scale + 0.0), scale_explicit=True)


def parse_nonneg_int(text: str) -> int:
    text = text.strip()
    if not _INTEGER.fullmatch(text):
        raise ValueError(f"a non-negative integer is expected, got '{text}'")
    value = int(text)
    if value < 0 or value > _INT_MAX:
        raise ValueError(f"a non-negative integer is expected, got '{text}'")
    return value


def parse_cvec_gate(text: str) -> str:
    word = text.strip().lower()
    if word in ("think", "to=self", "self", "thought", "reasoning",
                "content_thinking", "<|content_thinking|>", "<think>", "[think]"):
        return "think"
    if word == "always":
        return "always"
    raise ValueError(f"one of think or always is expected, got '{text.strip()}'")


def parse_scale(text: str) -> float:
    """The value of --cvec-scale: any finite number that fits a 32-bit float."""
    text = text.strip()
    if not _NUMBER.fullmatch(text):
        raise ValueError(f"a finite number is expected, got '{text}'")
    scale = float(text)
    if not math.isfinite(scale) or abs(scale) > _FLOAT32_MAX:
        raise ValueError(f"a finite number is expected, got '{text}'")
    return scale + 0.0


def parse_layers(text: str):
    """`FIRST:LAST` -> (first, last). LAST -1 is the model's last layer."""
    first, colon, last = text.strip().partition(":")
    first, last = first.strip(), last.strip()
    if not colon or not _INTEGER.fullmatch(first) or not _INTEGER.fullmatch(last):
        raise ValueError(f"FIRST:LAST with 0 <= FIRST <= LAST is expected, got '{text.strip()}'")
    begin, end = int(first), int(last)
    if begin < 0 or end < -1 or (end != -1 and end < begin):
        raise ValueError(f"FIRST:LAST with 0 <= FIRST <= LAST is expected, got '{text.strip()}'")
    return begin, end


def _env(environ, suffix: str):
    """(name, value) of TUNDRA_<suffix>, else STRATA_<suffix>; an empty value is not set."""
    for prefix in (ENV_PREFIX, LEGACY_ENV_PREFIX):
        value = str(environ.get(prefix + suffix) or "").strip()
        if value:
            return prefix + suffix, value
    return None


def _marked(environ, suffix: str) -> bool:
    """Is the mark TUNDRA_<suffix> (STRATA_<suffix>) set? 0, false, no and off are not, as an empty value."""
    found = _env(environ, suffix)
    return found is not None and found[1].lower() not in ("0", "false", "no", "off")


class _Reader:
    """Collects every problem instead of stopping at the first."""

    def __init__(self, cwd):
        self.cwd = Path(cwd) if cwd is not None else None
        self.errors = []

    def fail(self, origin: str, message: str) -> None:
        self.errors.append(f"{origin}: {message}")

    def path(self, text: str) -> str:
        """An absolute path: the engine runs in its own folder, not in the caller's."""
        path = Path(text).expanduser()
        if not path.is_absolute():
            path = (self.cwd or Path.cwd()) / path
        return str(path)

    def degree(self, origin: str, text: str):
        if not re.fullmatch(r"\+?\d+", text.strip()) or int(text) not in DEGREES:
            self.fail(origin, f"1, 2 or 4 is expected, got '{text}'")
            return None
        return int(text)

    def choice(self, origin: str, text: str, choices, words: str):
        low = text.strip().lower()
        if low not in choices:
            self.fail(origin, f"{words} is expected, got '{text}'")
            return None
        return low

    def artifact(self, origin: str, text: str, check_files: bool, *, loop=False):
        if not text.lower().endswith((".gguf", ".safetensors") if loop else ".gguf"):
            kind = ".gguf or .safetensors" if loop else ".gguf"
            self.fail(origin, f"a {kind} file is expected, got '{text}'")
            return None
        full = self.path(text)
        if check_files and not Path(full).is_file():
            self.fail(origin, f"file not found: {full}")
            return None
        return full

    def cvec(self, origin: str, text: str, check_files: bool):
        try:
            vec = parse_cvec(text)
        except ValueError as exc:
            self.fail(origin, str(exc))
            return None
        vec.path = self.path(vec.path)
        if ";" in vec.path:
            self.fail(origin, "a control vector path cannot contain ';'")
            return None
        if check_files and not Path(vec.path).is_file():
            self.fail(origin, f"file not found: {vec.path}")
            return None
        return vec

    def lora(self, origin: str, text: str, check_files: bool):
        try:
            item = parse_lora(text)
        except ValueError as exc:
            self.fail(origin, str(exc))
            return None
        if not item.path.lower().endswith(".gguf"):
            self.fail(origin, f"a .gguf file is expected, got '{item.path}'")
            return None
        item.path = self.path(item.path)
        if ";" in item.path:
            self.fail(origin, "a LoRA adapter path cannot contain ';'")
            return None
        if check_files and not Path(item.path).is_file():
            self.fail(origin, f"file not found: {item.path}")
            return None
        return item

    def tokens(self, origin: str, text: str):
        """A context in tokens: a whole number, 0 or more. 0 keeps what the profile sets."""
        if not re.fullmatch(r"\+?\d+", text.strip()) or int(text) > _INT_MAX:
            self.fail(origin, f"a number of tokens, 0 or more, is expected, got '{text}'")
            return None
        return int(text)

    def plugin(self, origin: str, text: str):
        if not _PLUGIN.fullmatch(text):
            self.fail(origin, f"name or name:arg is expected, got '{text}'")
            return None
        return text


def parse(argv, environ=None, *, check_files: bool = True, cwd=None):
    """Splits the unified flags from `argv` (the words after the command).

    Returns (ModularConfig, the words that are left, in order). The environment fills
    what the command line does not name. ModularFlagError lists every problem.
    """
    environ = os.environ if environ is None else environ
    read = _Reader(cwd)
    config = ModularConfig()
    given = {}                          # flag -> its last value
    typed = {}                          # flag -> the spelling that was typed (--context for --max-context)
    formats = []                        # every --kv-type and --kv, in order: (the spelling, its value)
    k_formats = []
    v_formats = []
    vectors = None                      # --cvec, in order: [text, scale or None, (first, last) or None]
    loras = None                        # --lora, in order: [text, ...]
    switches = set()
    rest = []
    words = list(argv)
    i = 0
    while i < len(words):
        word = words[i]
        i += 1
        if word == "--":
            rest += [word, *words[i:]]
            break
        flag, eq, inline = word.partition("=") if word.startswith("--") else (word, "", "")
        if word in _SWITCHES:
            switches.add(_SWITCHES[word])
            continue
        # Only zero is portable. Positive counts remain native Qwen options.
        if flag == "--prompt-cache" and (inline if eq else (words[i] if i < len(words) else None)) == "0":
            switches.add("prompt_cache")
            if not eq:
                i += 1
            continue
        if flag != "--parallel" and flag not in _VALUE_FLAGS:
            rest.append(word)
            continue
        following = words[i] if i < len(words) else None
        if eq:
            value = inline
        elif following is not None and not following.startswith("--"):
            value = following
        else:
            value = None
        if flag == "--parallel" and value is not None and re.fullmatch(r"[+-]?\d+", value.strip()):
            rest.append(word)           # the requests served at once: not ours
            if not eq:
                rest.append(following)
                i += 1
            continue
        if not eq and value is not None:
            i += 1
        if value is None or not value.strip():
            read.fail(flag, "a value is expected")
            if flag == "--cvec" and vectors is None:
                vectors = []            # the command line still replaces TUNDRA_CVEC
            if flag == "--lora" and loras is None:
                loras = []              # the command line still replaces TUNDRA_LORA
            continue
        value = value.strip()
        if flag == "--cvec":
            vectors = (vectors or []) + [[value, None, None, None, None, None]]
        elif flag == "--lora":
            loras = (loras or []) + [value]
        elif flag in _CVEC_FOLLOWERS:
            if flag == "--cvec-layers" and not eq and ":" not in value and i < len(words) \
                    and _INTEGER.fullmatch(value) and _INTEGER.fullmatch(words[i].strip()):
                value = f"{value}:{words[i].strip()}"       # the two-word form: --cvec-layers FIRST LAST
                i += 1
            if not vectors:
                read.fail(flag, "it follows the --cvec it belongs to")
                continue
            try:
                if flag == "--cvec-scale":
                    vectors[-1][1] = parse_scale(value)
                elif flag == "--cvec-layers":
                    vectors[-1][2] = parse_layers(value)
                elif flag == "--cvec-start":
                    vectors[-1][3] = parse_nonneg_int(value)
                elif flag == "--cvec-gate":
                    vectors[-1][4] = parse_cvec_gate(value)
                elif flag == "--cvec-deadline":
                    vectors[-1][5] = parse_nonneg_int(value)
            except ValueError as exc:
                read.fail(flag, str(exc))
        else:
            given[_ALIASES.get(flag, flag)] = value
            typed[_ALIASES.get(flag, flag)] = flag
            if _ALIASES.get(flag, flag) == "--kv-type":
                formats.append((flag, value))
            elif _ALIASES.get(flag, flag) == "--k-type":
                k_formats.append((flag, value))
            elif _ALIASES.get(flag, flag) == "--v-type":
                v_formats.append((flag, value))
            elif _ALIASES.get(flag, flag) == "--kv-tail":
                try:
                    config.kv_tail = kv_tail(value)
                    config.kv_tail_flag = True
                except ValueError as exc:
                    read.fail(flag, str(exc))

    def setting(flag: str, suffix: str):
        """(origin, text) from the command line, else from the environment."""
        if flag in given:
            return typed[flag], given[flag]
        found = _env(environ, suffix)
        return found if found else (None, None)

    origin, text = setting("--parallel", "PARALLEL")
    if text is not None:
        mode = read.choice(origin, text, PARALLEL_MODES, "tp, ep or hybrid")
        if mode:
            config.parallel, config.parallel_explicit = mode, True
    for flag, suffix, name in (("--tp", "TP", "tp"), ("--ep", "EP", "ep")):
        origin, text = setting(flag, suffix)
        if text is not None:
            degree = read.degree(origin, text)
            if degree:
                setattr(config, name, degree)
                setattr(config, name + "_named", True)
    origin, text = setting("--offload", "OFFLOAD")
    if text is not None:
        config.offload = read.choice(origin, text, OFFLOAD_TIERS, "vram, ram or nvme") or config.offload
    origin, text = setting("--specdec", "SPECDEC")
    if text is not None:
        config.specdec = read.choice(origin, text, SPECDEC_KINDS,
                                     "auto, dflash2, dfly, dspark, mtp or off") or config.specdec
    origin, text = setting("--expert-predictor", "EXPERT_PREDICTOR")
    if text is not None:
        config.expert_predictor = read.artifact(origin, text, check_files) or ""
    origin, text = setting("--looped-adapter", "LOOPED_ADAPTER")
    if text is not None:
        config.looped_adapter = read.artifact(origin, text, check_files, loop=True) or ""
    origin, text = setting("--router-plugin", "ROUTER_PLUGIN")
    if text is not None:
        config.router_plugin = read.plugin(origin, text) or ""
    origin, text = setting("--max-context", "MAX_CONTEXT")
    if text is not None:
        config.max_context = read.tokens(origin, text) or 0
    if "--kv-tail" not in given:
        found = _env(environ, "KV_TAIL")
        if found:
            try:
                config.kv_tail = kv_tail(found[1])
                config.kv_tail_flag = _marked(environ, "KV_TAIL_FLAG")
                config.kv_tail_origin = "" if config.kv_tail_flag else found[0]
            except ValueError as exc:
                read.fail(found[0], str(exc))
    if "--kv-type" in given or "--kv-type" in typed or formats:
        for origin, text in formats:    # every one is checked; the last decides
            word = kv_type(text)
            if word is None:
                read.fail(origin, f"one of {kv_expected()} is expected, got '{text}'")
            else:
                config.kv_type, config.kv_type_flag = word, True
    else:
        found = _env(environ, "KV_TYPE")
        # The Terminal writes a flag to the environment for the server: the mark says it was a flag.
        flagged = _marked(environ, "KV_TYPE_FLAG")
        word = kv_type(found[1]) if found else None
        if found and word is None and flagged:
            read.fail(found[0], f"one of {kv_expected()} is expected, got '{found[1]}'")
        elif found and word is None:    # the run config's "kv_type" may still decide: the start checks the one that does
            config.kv_type_origin, config.kv_type_wrong = found
        elif found:
            config.kv_type, config.kv_type_flag = word, flagged
            config.kv_type_origin = "" if flagged else found[0]
    for side_flag, side_formats, suffix, attr in (
        ("--k-type", k_formats, "K_TYPE", "k_type"),
        ("--v-type", v_formats, "V_TYPE", "v_type"),
    ):
        if side_formats:
            for origin, text in side_formats:
                word = kv_type(text)
                if word is None or word == "auto":
                    read.fail(origin, f"one of {kv_expected()} (excluding auto) is expected, got '{text}'")
                else:
                    setattr(config, attr, word)
                    setattr(config, attr + "_flag", True)
        else:
            found = _env(environ, suffix)
            if found:
                word = kv_type(found[1])
                if word is None or word == "auto":
                    read.fail(found[0], f"one of {kv_expected()} (excluding auto) is expected, got '{found[1]}'")
                else:
                    flagged = _marked(environ, suffix + "_FLAG")
                    setattr(config, attr, word)
                    setattr(config, attr + "_flag", flagged)
                    setattr(config, attr + "_origin", "" if flagged else found[0])
    if (config.k_type or config.v_type) and not read.errors:
        try:
            resolve_kv_pair(config.kv_type, config.k_type, config.v_type)
        except ValueError as exc:
            read.fail("--k-type/--v-type", str(exc))
    if vectors is not None:             # the command line replaces TUNDRA_CVEC and TUNDRA_CVEC_*
        for text, scale, layers, start, gate, deadline in vectors:
            vec = read.cvec("--cvec", text, check_files)
            if vec:
                if scale is not None:
                    vec.scale = scale
                    vec.scale_explicit = True
                if layers is not None:
                    vec.layer_begin, vec.layer_end = layers
                if start is not None:
                    vec.start = start
                if gate is not None:
                    vec.gate = gate
                if deadline is not None:
                    vec.deadline = deadline
                config.cvec.append(vec)
    else:
        found = _env(environ, "CVEC")
        scale_flags = _env(environ, "CVEC_SCALE_FLAG")
        ranges = _env(environ, "CVEC_LAYERS")
        starts = _env(environ, "CVEC_START")
        gates = _env(environ, "CVEC_GATE")
        deadlines = _env(environ, "CVEC_DEADLINE")
        entries = [item.strip() for item in found[1].split(";") if item.strip()] if found else []
        read_all = True
        for item in entries:
            vec = read.cvec(found[0], item, check_files)
            if vec:
                if scale_flags is None and vec.scale == 1.0:
                    vec.scale_explicit = False
                config.cvec.append(vec)
            else:
                read_all = False
        if scale_flags and read_all:
            parts = [p.strip() for p in scale_flags[1].split(";")]
            for at, item in enumerate(parts):
                if at < len(config.cvec):
                    if item == "1":
                        config.cvec[at].scale_explicit = True
                    elif item == "0" and config.cvec[at].scale == 1.0:
                        config.cvec[at].scale_explicit = False
        if ranges and not found:
            read.fail(ranges[0], f"it names layers of {ENV_PREFIX}CVEC, which is not set")
        elif ranges and read_all:       # one FIRST:LAST for each vector, in order; an empty entry is every layer
            for at, item in enumerate(ranges[1].split(";")):
                item = item.strip()
                if not item:
                    continue
                if at >= len(config.cvec):
                    read.fail(ranges[0], "more layer ranges than control vectors")
                    break
                try:
                    config.cvec[at].layer_begin, config.cvec[at].layer_end = parse_layers(item)
                except ValueError as exc:
                    read.fail(ranges[0], str(exc))
        for env_pair, attr, parser in ((starts, "start", parse_nonneg_int),
                                       (gates, "gate", parse_cvec_gate),
                                       (deadlines, "deadline", parse_nonneg_int)):
            if env_pair and not found:
                read.fail(env_pair[0], f"it configures {ENV_PREFIX}CVEC, which is not set")
            elif env_pair and read_all:
                parts = [p.strip() for p in env_pair[1].split(";")]
                if len(parts) == 1 and parts[0]:
                    try:
                        val = parser(parts[0])
                    except ValueError as exc:
                        read.fail(env_pair[0], str(exc))
                    else:
                        for vec in config.cvec:
                            setattr(vec, attr, val)
                else:
                    for at, item in enumerate(parts):
                        if not item:
                            continue
                        if at >= len(config.cvec):
                            read.fail(env_pair[0], "more entries than control vectors")
                            break
                        try:
                            setattr(config.cvec[at], attr, parser(item))
                        except ValueError as exc:
                            read.fail(env_pair[0], str(exc))
    if loras is not None:               # the command line replaces TUNDRA_LORA and TUNDRA_LORA_SCALE_FLAG
        for text in loras:
            item = read.lora("--lora", text, check_files)
            if item:
                config.lora.append(item)
    else:
        found = _env(environ, "LORA")
        scale_flags = _env(environ, "LORA_SCALE_FLAG")
        entries = [entry.strip() for entry in found[1].split(";") if entry.strip()] if found else []
        read_all = True
        for entry in entries:
            item = read.lora(found[0], entry, check_files)
            if item:
                if scale_flags is None and item.scale == 1.0:
                    item.scale_explicit = False
                config.lora.append(item)
            else:
                read_all = False
        if scale_flags and read_all:
            parts = [p.strip() for p in scale_flags[1].split(";")]
            for at, part in enumerate(parts):
                if at < len(config.lora):
                    if part == "1":
                        config.lora[at].scale_explicit = True
                    elif part == "0" and config.lora[at].scale == 1.0:
                        config.lora[at].scale_explicit = False
    for flag, suffix, name in (("--agent-template", "AGENT_TEMPLATE", "agent_template"),
                               ("--clock-inject", "CLOCK_INJECT", "clock_inject")):
        origin, text = setting(flag, suffix)
        if text is not None:
            word = read.choice(origin, text, SWITCH_WORDS, "off or on")
            if word:
                setattr(config, name, SWITCH_WORDS[word])
    if config.clock_inject is False and not config.agent_template:
        config.clock_inject = None      # it is off already
    origin, text = setting("--reasoning-effort", "REASONING_EFFORT")
    if text is not None:
        word = "low" if text.strip().lower() == "minimal" else text
        config.reasoning_effort = read.choice(origin, word, EFFORTS, "auto, none, low, medium, high, xhigh, max, "
                                              "chat or brainstorm") or config.reasoning_effort
        if config.reasoning_effort in ("chat", "brainstorm") and not config.agent_template:
            read.fail(origin, f"{config.reasoning_effort} is a mode of --agent-template on")
    found = _env(environ, "DISABLE")
    for item in (found[1].split(",") if found else []):
        name = item.strip().lower().replace("-", "_")
        if name in CAPABILITIES:
            switches.add(name)
        elif name:
            read.fail(found[0], f"vision, prompt-cache, tools or thinking is expected, got '{item.strip()}'")
    for name in switches:
        setattr(config, name, False)
    if not config.thinking and config.reasoning_effort not in ("auto", "none"):
        read.errors.append(f"--no-thinking cannot be combined with --reasoning-effort {config.reasoning_effort}")

    if config.kv_type_flag and config.kv_tail_flag and config.kv_tail and config.kv_type in ("fp16", "bf16"):
        read.fail("--kv-tail", "requires a compressed KV format")
    if not read.errors:
        tp, ep = config.tp, config.ep
        if not config.parallel_explicit:
            config.parallel = derive_parallel(tp, ep)
        # One rank is one GPU: `--parallel tp --tp 1` and `--parallel ep --ep 1` are valid.
        elif config.parallel == "tp" and ep > 1:
            read.errors.append(f"--parallel tp cannot be combined with --ep {ep}: use --parallel hybrid")
        elif config.parallel == "ep" and tp > 1:
            read.errors.append(f"--parallel ep cannot be combined with --tp {tp}: use --parallel hybrid")
        elif config.parallel == "hybrid" and (tp < 2 or ep < 2):
            read.errors.append("--parallel hybrid needs both --tp and --ep at 2 or 4")
    if read.errors:
        raise ModularFlagError(read.errors)
    return config, rest


def command_index(argv):
    """Where the command word is: the first word that is not an option."""
    for at, word in enumerate(argv):
        if not word.startswith("-"):
            return at
    return None


def apply(argv, environ=None, *, check_files: bool = True, cwd=None) -> list:
    """The command line hook. For `serve`, the unified flags are taken out of `argv`,
    checked together with the environment, and written back to the environment for
    the engine. Other commands pass through untouched. Returns the words that are left."""
    environ = os.environ if environ is None else environ
    words = list(argv)
    at = command_index(words)
    if at is None or words[at] not in COMMANDS:
        return words
    config, rest = parse(words[at + 1:], environ, check_files=check_files, cwd=cwd)
    # The environment becomes exactly what was settled: a flag at its default must
    # also beat a variable that says otherwise.
    for name in ENV_NAMES:
        for prefix in (ENV_PREFIX, LEGACY_ENV_PREFIX):
            environ.pop(prefix + name, None)
    environ.update(config.to_env(legacy=True))
    return [*words[:at + 1], *rest]


def parser_options() -> dict:
    """What the `serve` parser needs to show the flags in its --help."""
    return {"epilog": HELP, "formatter_class": argparse.RawDescriptionHelpFormatter}
