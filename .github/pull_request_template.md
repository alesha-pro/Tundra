**Start the PR title with its area: `[Engine]`, `[GUI]`, `[TUI]`, `[Benchmark]`, `[Docs]`, or `[Other]`.**

<!--
Read https://github.com/alesha-pro/Tundra/blob/main/CONTRIBUTING.md first.
Replace placeholders with real observations.
-->

## Problem and result
<!-- What triggered this change, and how it behaves before and after. For perf PRs, summarize same-day A/B decode + prefill results. -->

## Related issue
<!-- Link the issue URL or #number, or explain why none is needed. -->

## Scope and cleanroom
<!-- State which component/model adapter is touched, confirm MIT-only cleanroom (zero ggml/llama.cpp/MMQ/MITNC-1.0), and note any AI assistance (confirming you read every line and ran the checks yourself). -->

## Validation
<!-- Exact commands, commit SHA, GPU/VRAM/OS, and observed results/logs. Keep Passed, Failed, and Not run separate. -->

**Passed:**
<!-- exact command, GPU/VRAM/OS, observed result -->

**Failed:**
<!-- exact command and failure, or "none observed" -->

**Not run:**
<!-- check, why, and what stays unverified -->

## Quality and parity
<!-- Parity / KL / SpillGate results for kernel or numerics changes, or "n/a - <reason>" if no model math/kernels changed. -->
