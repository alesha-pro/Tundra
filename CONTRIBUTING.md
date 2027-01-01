# Contributing to Tundra

Tundra targets Linux and Windows x86_64 on NVIDIA Ampere (`sm_86` and `sm_80`).
Start with the [overview](README.md) and [build guide](downstream/docs/BUILDING.md).
A reviewer should be able to reproduce the problem, verify the fix and
understand what changes for existing users.

## 1. One pull request, one change

Search open and closed [issues](https://github.com/alesha-pro/Tundra/issues)
and [pull requests](https://github.com/alesha-pro/Tundra/pulls) first.
Join an existing discussion if it covers the same problem.

Start each issue or PR title with `[Engine]`, `[GUI]`, `[TUI]`, `[Benchmark]`,
`[Docs]` or `[Other]`. Use `[TUI]` for `bin/tundra serve`.

Keep each PR focused on one component or model adapter. Describe the problem
and the expected result. Leave unrelated refactors and formatting for another PR.

Discuss the scope in an issue before starting a large feature, a new backend,
a new model family, a refactor or a change to a default. Link the agreed
scope in the PR. This also applies above 15 files or 600 changed lines.
Focused bug fixes, packaging fixes, documentation changes and hardware
or benchmark reports can go straight to a PR within those limits.

Split large subsystems into pieces that can be reviewed, tested and merged
independently. For example, a new weight format might start with a standalone
reader and test vectors, followed by kernels and then an opt-in provider.
Each step must leave the tree usable.

Submit independent optimizations separately so reviewers can measure each
one and revert a regression without losing unrelated improvements.

## 2. Keep modules easy to maintain

Use the interfaces in `engine/include/tundra/`. Keep model-specific behavior
in its family under `engine/src/`. Give each new feature a clear owner and
keep experimental behavior behind an explicit opt-in flag.

Keep experimental formats and hardware workarounds out of shared hot paths.
This includes GGUF loading, prefix and KV caches, the expert cache and the
server request loop. A new format must leave existing packs and cache policies
alone. Keep the defaults of other model families unchanged.

Respect explicit user settings. Test that a profile or hardware heuristic
cannot silently override a user flag. Preserve CLI options, server request
and response fields, streaming events and usage accounting. Discuss any
incompatible change and agree on a migration plan before removing a field.

## 3. Target Ampere first

Our primary target is NVIDIA Ampere `sm_86`, including the RTX 3090, 3080
and 3060. Keep a separate build directory for each architecture and geometry.

We welcome Ada `sm_89`, HIP, SYCL and Metal contributions when they are
isolated, tested on the target hardware and leave `sm_86` behavior and
shared defaults unchanged. Show how you verified that isolation.
Build every affected backend and distinguish compilation from hardware tests.

## 4. Test and verify the change

Include tests for every behavior change. Cover the normal case and relevant
errors, such as malformed input or a failed read. For a bug fix, show that
the regression test fails on the baseline and passes with the fix.
Check commands and links for documentation changes.

Run CPU tests with ASan and UBSan where applicable. For kernel changes,
run GPU parity tests on the affected models and formats. For numerics or
quantization changes, include full Golden-36 KLD and top-1 results and
verify lossless greedy and speculative token parity.

### Required checks

Run these from the repository root before marking a PR ready for review.

```sh
python3 tools/check_no_ggml.py --sources
python3 downstream/gate/check_licenses.py
python3 downstream/sync/modular_check.py
python3 downstream/ci/validate.py
python3 -m pytest tools/ampere_gate downstream
```

Run the affected CLI and server tests from the repository root.
```sh
python3 -m pytest terminal/tests/terminal
python3 -m pytest terminal/serve/
```

For CUDA changes, build the affected targets as described in the build guide.
Require zero new register spills. Run the applicable gates in each build
directory, including `ModularSpillGate` for modular builds.

```sh
cmake --build engine/build/ampere-first --target SpillGate
cmake --build engine/build/ampere-first --target ModularSpillGate
```

Check each affected binary or library with
`python3 tools/check_no_mmq.py <binary>`. Report any inspection that did
not run. Run the full `python3 tools/check` before merge.

### Performance evidence

Use the exact current `main` SHA as A and the candidate built on that SHA
as B. Record both SHAs. Run repeated A-B-B-A sequences on the same day
under identical conditions. Refresh stale measurements when the baseline moves.

- Give the GPU model, count and power limit, CPU, RAM, OS, driver, CUDA
  version and build preset. Include the exact `bin/tundra` command or
  benchmark invocation, flags and environment overrides.
- Identify the model, quantization, prompt, context length, output length,
  seed and sampling settings. Separate warm and cold cache runs.
- Report VRAM use, prefill and decode for each run, variation and regressions.
  A single run or peak throughput alone is insufficient.
- Compare output tokens and logits with A. Give the comparison method,
  tolerances and any mismatches. Explain changes in output length or quality.

Keep proposed defaults opt-in until the evidence supports a separate
decision to change them.

## 5. Respect licensing and cleanroom boundaries

Tundra uses the [MIT License](LICENSE). Preserve [NOTICE](NOTICE) and
[third-party licenses](THIRD_PARTY_LICENSES.md). Do not import GPL or
non-commercial `MITNC-1.0` code. Do not copy code or codebooks from
`ggml`, `llama.cpp` or MMQ implementations.

For an MIT-licensed port, identify the source repository, revision, files,
authors and modifications. Include the required license text and notices.
Explain which parts you implemented independently.

## 6. Make the review reproducible

Review every changed line and run the checks yourself.
Use the [PR template](.github/pull_request_template.md). Keep the PR in
Draft until the applicable checks pass and the change is ready for review.
Attach commands and results tied to the tested commits. State what you
tested and what remains untested, including Windows/MSVC, other GPUs or
long context where relevant. Explain why any check does not apply.
