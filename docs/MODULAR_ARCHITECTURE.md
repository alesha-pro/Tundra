# The modular engine (Tundra v2)

Before v2 every model family had its own runner. Each runner carried its own
multi-GPU code, its own expert cache, its own drafter loop and its own flags.
A new model meant cloning one of them.

v2 keeps one copy of each shared part. A model family is now a thin adapter
on top of three subsystems:

| Subsystem | Namespace | Flags it owns | Code |
| --- | --- | --- | --- |
| `ParallelismEngine` | `tundra::parallel` | `--parallel tp\|ep\|hybrid`, `--tp`, `--ep` | `engine/src/modular/parallel` |
| `TieredExpertStore` | `tundra::experts` | `--offload vram\|ram\|nvme` | `engine/src/modular/experts` |
| Plugin & Hook API | `tundra::plugins` | `--expert-predictor`, `--cvec`, `--specdec`, `--router-plugin`, `--looped-adapter` | `engine/src/modular/plugins` |

The flags mean the same for every model. The public headers are in
`engine/include/tundra/<subsystem>/`.

## How a request reaches a model

```
command line, TUNDRA_* environment
        |
        v
core::ExecutionConfig            one struct for every family
        |
        v
core::AdapterRegistry            picks the adapter whose probe_gguf() accepts the file
        |
        v
core::IModelAdapter::create_session(RuntimeContext)
        |
        +-- ctx.parallel       ParallelismEngine     several cards, one model
        +-- ctx.expert_store   TieredExpertStore     experts in VRAM, RAM or on NVMe
        +-- ctx.hooks          plugins::HookChain    optional modules in the layer loop
        v
core::IModelSession              prefill(), decode_step(), reset_kv()
```

`RuntimeContext` is four pointers. An adapter uses the ones its model needs
and checks each one before use: a dense model has no use for `expert_store`,
and with no optional module on the command line `hooks` is null or empty.

Vision, Prompt Cache, Tools and Thinking are on by default for every model
that supports them. `ModelCapabilities` says what a family supports, and
`--no-vision`, `--no-prompt-cache`, `--no-tools` and `--no-thinking` switch one off.

`--max-context N` asks for a context of N tokens. `--context N` and
`TUNDRA_MAX_CONTEXT` mean the same. The parser stores the number in
`ExecutionConfig::max_context`, where 0 is the model's own default, and
`serve` writes it into the engine's arguments under the flag that engine reads.

### Agent mode

Three more flags are for the API server alone. They are off by default, and no
engine gets them. The code is `terminal/serve/agent_template.py`.

- `--agent-template on` adds short working rules to the system message. They
  name the tools that are there, and forbid made-up output of the ones that
  are not.
- `--clock-inject on` gives the model the UTC time and the step number of an
  agent loop. It comes on with `--agent-template`; `--clock-inject off` keeps
  it out.
- `--reasoning-effort LEVEL` sets the thinking level of requests that name
  none. `chat` and `brainstorm` are modes of `--agent-template`.

A request can set `agent_template`, `clock_inject` and `reasoning_effort` too.

The clock is never in the system message. With thinking on, it is the start of
the reasoning, and the client gets it in `reasoning_content`, together with
the first token. Send that field back and the next prompt starts with the same
bytes, so the prompt cache still matches. Without thinking, the clock ends the last user or tool message, and
only that message is read again.

## Native weights and adapters

A read-only Qwen4 probe validates the FROST profile and stores the codebooks with the GGUF file. The active model binds its tables before execution. Capability checks can therefore run without a CUDA device. A Hy4.1 direct launch bypasses Qwen4 split discovery. The [format guide](FROST.md) lists the block layouts.

The native layer binds GGUF LoRA adapters to compatible dense and expert tensors. The HTTP layer resolves each requested scale against the loaded adapter order and defaults. It checks the worker signature again when routing to a replica. See [serving options](SERVING.md).

Independent Linux processes respect the current CPU affinity mask. Automatic placement separates service threads when the allowed CPUs span the host. This is independent of how a runner divides attention, experts or whole layers across devices.

## ParallelismEngine

One object runs a model on one, two or four cards.

- `--tp N` splits every layer across N cards (tensor parallel).
- `--ep N` gives each of N cards its own share of the experts (expert parallel).
- `--parallel hybrid` with both degrees above 1 uses a grid of expert groups
  and tensor groups.

Without `--parallel` the mode follows the degrees: `--tp 2` alone is tensor
parallel, `--ep 2` alone is expert parallel, both above 1 is hybrid.

An adapter does not talk to the cards directly. It asks the engine for its
`Topology`, takes one stream per rank, and calls `all_reduce`, `all_gather`
and `relay_prefill` on rank groups. `prepare_head` builds a vocabulary head
that is split across the group, and `prepare_experts` builds the expert
dispatcher for expert parallel runs. The header is
`engine/include/tundra/parallel/parallel_engine.hpp`.

## TieredExpertStore

One object owns the expert weights of a MoE model and decides where each
expert lives.

| `--offload` | Where experts live |
| --- | --- |
| `vram` (default) | All in VRAM. |
| `ram` | The hot experts in VRAM, the rest in system RAM. A cold expert is either swapped into a VRAM slot or computed on the CPU. |
| `nvme` | As `ram`, and what does not fit in RAM is read from the model file on NVMe. |

The adapter hands the store one source per expert and then asks for results:
`project` and `swiglu` compute the routed experts wherever they are, and
`prefetch_async` moves named experts toward VRAM ahead of use. An expert
profile given with `--expert-profile` is opened read-only and never written
back. The header is `engine/include/tundra/experts/tiered_expert_store.hpp`.

## Plugin & Hook API

An optional module is a GGUF file or a named plugin that changes one step of
the forward pass. There are five kinds:

| Flag | Interface | What it does | Hook |
| --- | --- | --- | --- |
| `--expert-predictor file.gguf` | `IExpertPredictorPlugin` | Predicts the experts a later layer will pick so that they are in VRAM in time. | `on_layer_lookahead` |
| `--cvec file.gguf[:scale]` | `IControlVectorPlugin` | Steers the residual stream. Repeat the flag for several vectors. | `on_layer_residual` |
| `--specdec auto\|dflash2\|dfly\|dspark\|mtp\|off` | `ISpecDrafterPlugin` | Proposes a tree of draft tokens that the model verifies in one pass. | `propose_tree`, `build_ancestry_mask`, `commit_accepted` |
| `--router-plugin name[:arg]` | `IRouterPlugin` | Edits the router scores of a MoE layer, or picks the experts itself. | `on_router_scores` |
| `--looped-adapter file.gguf` | `ILoopedAdapterPlugin` | Runs a block range more than once with a trained residual step. | `plan_loop`, `on_block_residual` |

The library is host C++20 with no CUDA in it. A hook passes device pointers
and the stream as `void*`, so the same interface serves any backend. The
CUDA implementations are in `engine/src/modular/gpu_plugins`.

### HookChain

`HookChain` is the one object a runner calls from its layer loop. It keeps a
32-bit mask, `active_hooks_mask()`, with one bit per attached plugin kind.
Every hot hook is an inline test of that mask:

```cpp
if (hooks && hooks->has_predictor())
    hooks->layer_lookahead(layer, hidden, tokens, stream);
```

When no module is attached the mask is 0. Each hook site is then one
predicted branch: no virtual call and no allocation. A runner can also load
the mask once per step with `HookChain::mask_of(hooks)`, which is 0 for a
null chain, and test bits of the local copy.

`plugin_registry_test` measures this on every run. It times a layer loop with
four hook sites against the same loop with no hooks. On an AMD EPYC 7642
(Release build, GCC 11, GCC 12 and Clang 19) an empty hook site cost between
0.15 and 0.3 ns, which is about one CPU cycle. The test also checks that an
empty chain reaches no plugin and that dispatch through a full chain does
not allocate.

A plugin that acts on some layers only publishes a `LayerSet`. The chain
then skips the virtual call for every other layer.

Attach, detach and clear are cold-path calls made while no forward pass
runs. Dispatch only reads the chain, so several rank threads may dispatch at
once. A plugin that is called from more than one thread guards its own state.

### Several control vectors

`ControlBank` holds every `--cvec` file with its scale and layer range.
Additive vectors are folded into one row per layer, `sum(scale_i * v_i)`,
so a backend applies one add per layer however many files were given.
Ablation vectors (`tundra.cvec.mode = ablate`) are kept as a list of
directions per layer. `set_scale` changes one vector's strength at run time,
and `epoch()` tells a backend when to upload the result again.

### Draft trees

A drafter writes its proposal into caller-owned `DraftNode` storage, parents
first, so a round allocates nothing. `build_ancestry_mask` turns the parent
links into the attention mask of the verification pass: node `i` may attend
to itself and its ancestors. `select_accepted_path` walks the tree against
the tokens the model chose, and `commit_accepted` lets the drafter drop the
rejected branches. The same three calls serve DFlash-2, DFly 2.1, DSpark
and MTP. With `--specdec auto` a model runs its own native drafter.

### Module files are checked before any GPU memory is taken

`inspect_gguf_file` reads the header of a module: magic, version, metadata
and the tensor table. Every length and offset is checked against the bytes
that are left in the file, and nothing is allocated from an unchecked count.
A truncated or malformed file gives an error that names the field and the
byte offset.

`check_module_compatibility` then compares the module with the base model.
A predictor trained for 64 experts does not attach to a model with 128, and
the message says so in one sentence. Both steps run on the host before the
plugin exists.

A module states what it is and what it expects with these keys:

| Key | Type | Meaning |
| --- | --- | --- |
| `general.architecture` | string | Architecture of the module's own network. |
| `tundra.module_kind` | string | `expert_predictor`, `control_vector`, `looped_adapter`, `spec_drafter` or `router`. |
| `tundra.module_impl` | string | The backend that runs it. Defaults: `expertnet`, `controlbank`, the drafter kind, `looped`. |
| `tundra.module_version` | integer | Format version of the module. |
| `tundra.base.architecture` | string | `general.architecture` of the base model. |
| `tundra.base.layer_count` | integer | Layers of the base model. |
| `tundra.base.hidden_dim` | integer | Width of the residual stream. |
| `tundra.base.expert_count` | integer | Experts per MoE layer. |
| `tundra.base.expert_used_count` | integer | Experts routed per token. |
| `tundra.base.vocab_size` | integer | Vocabulary size, for drafters. |
| `tundra.predictor.lookahead`, `tundra.predictor.top_k` | integer | How far ahead a predictor looks and how many experts it names. |
| `tundra.cvec.mode` | string | `add` (default) or `ablate`. |
| `tundra.loop.core_begin`, `tundra.loop.core_end`, `tundra.loop.max_passes` | integer | The block range a looped adapter repeats and its trained pass limit. |
| `tundra.drafter.kind`, `tundra.drafter.max_nodes`, `tundra.drafter.max_depth` | string, integer | Drafter family and the size of one draft round. |

Two kinds of file need no tags. A control vector with
`general.architecture = controlvector` and `direction.<layer>` F32 tensors is
accepted as it is. An ordinary model GGUF is accepted as an external drafter
when its vocabulary matches the base model.

### From flags to an attached chain

```cpp
#include "tundra/plugins/core_bridge.hpp"
#include "tundra/plugins/hook_chain.hpp"

namespace sp = tundra::plugins;

sp::PluginHost host;                       // uses PluginRegistry::global()
sp::ModuleRequests requests = sp::requests_from(config, capabilities.native_specdec);
sp::ModelGeometry model{"mymodel", 40, 2048, 256, 8, 151936};

std::string error;
if (!host.plan(requests, model, &error))   // headers only, no GPU
    return fail(error);
// ... load the base model ...
if (!host.instantiate(device_ids, device_count, backend_context, &error))
    return fail(error);
ctx.hooks = &host.hooks();
```

`plan` reads every header, checks every module against the model and
resolves the factory that will build it. `instantiate` builds the plugins
and attaches them. A wrong file therefore stops the run before a card is
touched.

A backend makes itself available by registering a factory per kind and
implementation name before the first model loads:

```cpp
sp::PluginRegistry::global().add(sp::PluginKind::ExpertPredictor, "expertnet",
    [](const sp::PluginCreateInfo& info, std::string& error) -> std::unique_ptr<sp::IPlugin> {
        return make_expertnet(info, error);    // null with a reason on failure
    });
```

## Adding a model family in about 500 lines

An adapter is the code in `engine/src/modular/adapters/<family>/`. About 500
lines is the target for one family, not a hard limit. `hy41/` is well under
it and `qwen4/` is a little over. `glimmer_nano/` and `inkling_dsv41/` are
larger because each holds two families, and the second also holds the Looped
plugin. An adapter stays this small because the parts that used to fill a
runner are no longer its job:

| A cloned runner used to carry | Now comes from |
| --- | --- |
| Flag and environment parsing | `core::ExecutionConfig` |
| Multi-GPU streams, reductions, split head | `ParallelismEngine` |
| Expert cache, RAM and NVMe tiers, prefetch | `TieredExpertStore` |
| Control vectors, predictors, drafter loop, router hooks | `HookChain` and the plugins |
| Module file validation | `PluginHost::plan` |

What is left is the model itself.

1. **Describe the family.** Implement `core::IModelAdapter`. `capabilities()`
   returns the family id and what the model supports. `probe_gguf()` says
   whether a file belongs to the family. About 40 lines.
2. **Open a session.** `create_session()` reads the model's shape, hands the
   expert sources to `ctx.expert_store` and keeps `ctx.parallel` and
   `ctx.hooks`. About 100 lines.
3. **Write the layer loop.** Call the model's own attention and FFN kernels,
   and put the hook sites where the table below says. About 200 lines.
4. **Register.** One line at file scope:
   `TUNDRA_REGISTER_ADAPTER(MyAdapter)` from `tundra/core/adapter_registry.hpp`.
5. **Test.** Add `engine/tests/modular/adapter_<family>_test.cpp`. The build
   picks it up by name.

```cpp
class MyAdapter final : public core::IModelAdapter {
public:
    core::ModelCapabilities capabilities() const noexcept override {
        core::ModelCapabilities caps;
        caps.family_id = "mymodel";
        caps.supports_vision = true;
        caps.native_specdec = core::SpecDecKind::DFlash2;
        return caps;
    }
    bool probe_gguf(std::string_view arch, std::string_view) const override {
        return arch == "mymodel";
    }
    std::unique_ptr<core::IModelSession> create_session(const core::RuntimeContext& ctx) override {
        return std::make_unique<MySession>(ctx);
    }
};
TUNDRA_REGISTER_ADAPTER(MyAdapter)
```

### Where the hook sites go

```cpp
void MySession::forward(void* hidden, int tokens, cudaStream_t stream) {
    plugins::HookChain* hooks = ctx_.hooks;
    const std::uint32_t mask = plugins::HookChain::mask_of(hooks);   // 0 without modules
    const plugins::LoopPlan loop = hooks ? hooks->plan_loop(0) : plugins::LoopPlan{};

    int pass = 0;
    for (int layer = 0; layer < kLayers; ++layer) {
        if (loop.visits(layer) > 1)                          // on entry, before the block runs
            hooks->block_residual(loop_step(layer, pass, loop.passes));
        if (mask & plugins::kHookPredictor)
            hooks->layer_lookahead(layer, hidden, tokens, stream);

        attention(layer, hidden, tokens, stream);
        route(layer, hidden, tokens, stream);                // fills scores
        if (mask & plugins::kHookRouter)
            hooks->router_scores(router_request(layer), router_selection(layer));
        experts(layer, hidden, tokens, stream);              // TieredExpertStore

        if (mask & plugins::kHookControlVector)
            hooks->layer_residual(layer, hidden, tokens, kHidden, plugins::kHiddenF32, stream);
        if (loop.loops() && layer + 1 == loop.core_end && ++pass < loop.passes)
            layer = loop.core_begin - 1;                     // run the core blocks again
    }
}
```

| Hook | Call it | With |
| --- | --- | --- |
| `layer_lookahead` | Before a layer's router runs. | The normalized hidden state that feeds the router. |
| `router_scores` | After the router scores, before top-k. | The score rows, editable in place. |
| `layer_residual` | After the layer wrote its residual stream. | The residual rows, their width and element type. |
| `plan_loop` | Once per prefill chunk or decode step. | The per-request pass count, or 0 for the adapter's default. |
| `block_residual` | Before each core block, on every pass. | The block, the pass index and the hidden state on entry. After the first pass that is the previous pass's exit. |
| `drafter()` | In the decode step, when `has_drafter()`. | `propose_tree`, verify, `select_accepted_path`, `commit_accepted`. |

Call `host.reset(keep_prefix)` when a request starts or the KV cache is
rewound, so plugins drop their per-sequence state.

## Build and test

Inside the engine tree `engine/cmake/ModularTundra.cmake` adds every
subsystem that is present. The plugin library also builds on its own, with
no GPU toolkit:

```sh
cmake -S engine/src/modular/plugins -B build/plugins -DCMAKE_BUILD_TYPE=Release
cmake --build build/plugins
ctest --test-dir build/plugins --output-on-failure
```

This builds `tundra_plugins` and `plugin_registry_test` with warnings as
errors. The test covers valid, truncated and malformed module files, the
compatibility rules, several control vectors at once, the registry, the
empty and the full hook chain, and draft trees.

## Rules for new code

- MIT only. Run `python3 downstream/gate/check_licenses.py`.
- A new or changed CUDA kernel for `sm_86` builds with no stack frame and no
  register spills. Run the `SpillGate` target.
- A capability a model supports stays on by default.
- A hook site in a layer loop does not allocate, block or synchronise a stream.
