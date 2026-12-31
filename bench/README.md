# Tundra benchmark harness

One script that measures a running server the way an app uses it: over HTTP. It tells you how fast
the model writes, how fast it reads a long prompt, how much the prefix cache saves, and how many
chats it can serve at once. It works with Tundra and with any other server that speaks the OpenAI
chat API or the Anthropic messages API, so you can compare engines on the same card with the same
prompts.

It needs Python 3.9 or newer and nothing else.

## Quick start

Start your server, then run this from the checkout:

    python3 bench/tundra_bench.py --target tundra=http://127.0.0.1:8080 --suite all

The report lands in `bench/results/<time>/` as `report.md` (tables to read) and `report.json`
(every single request, for scripts). The exit code is 0 for a clean run, 1 when the report has
warnings, 2 when the run could not start or stopped early. A run that stops early still writes
what it measured, with the reason at the top of the warnings.

## What it measures

`--suite speed` (the default) runs one chat at a time:

- **Writing speed** for three tasks: an 800-word essay about transformer attention (`prose`), a
  commented quicksort in Python (`code`) and a small commented C++ class (`cpp`). Each task runs
  twice over: greedy (temperature 0) and with real sampling (temperature 0.7, top_p 0.95, top_k 20
  and a fixed seed by default). Set `--temperature`, `--top-p` and `--top-k` to the values your
  model recommends.
- **Reading speed** for fresh prompts of about 2,000, 10,000, 32,000 and 90,000 tokens. Every
  prompt is new to the server, so no cache can help. The report shows the exact prompt size the
  server counted, the time to the first token, and prompt tokens per second.
- **Prefix cache**: the very same prompt is sent a second time. The report shows the time to the
  first token again and how many tokens the server says it reused. `--cache-pause 60` waits a
  minute first, to check that the cache survives a pause.

`--suite concurrency` sends 1, 4, 8, 16 and 32 different chats at the same moment, each with a
prompt of about 256 tokens and an answer of up to 256 tokens, three rounds per step. It reports
the tokens all chats write together per second, the speed of one chat, the median and the 95th
percentile of the time to the first token, and the number of errors. Start the server with room
for as many chats as you test.

`--suite all` runs both.

## Rules the harness enforces

- **Both greedy and sampled.** Greedy is a baseline for checking that two builds give the same
  answer. Real chats are sampled. A run with only one of them is marked incomplete.
- **No speed from a looped answer.** Every answer is checked for repetition: a phrase or a line
  that repeats over and over, or a tail made of very few different words. Such an answer is
  counted and shown, and it is left out of every speed. If no clean answer is left, the speed is
  withheld.
- **Errors and empty answers are shown, not hidden.** They never count as zero tokens in a mean.
- **Token counts come from the server.** If a server sends no usage numbers, the report says that
  its counts are estimates.

## Comparing engines

Give two or more targets. The first one is the baseline:

    python3 bench/tundra_bench.py \
        --target tundra=http://127.0.0.1:8080,version=0.3.0 \
        --target other=http://127.0.0.1:8081,api=anthropic \
        --cycles 3

The targets are measured in mirrored order: A B B A, three times by default. A card that warms
up gets slower during a run. The mirrored order gives both targets the same share of the early
and the late blocks, so that drift does not look like a difference. The report compares the
targets inside each cycle and says whether every cycle agrees. Treat a difference as real only
when at least two cycles agree and the difference is larger than the spread of the runs.

Two engines rarely fit on one card together. A targets file can tell the harness how to start
each one. The harness then starts a server, warms it up, measures a block, stops it and starts
the next one:

    {"targets": [
      {"name": "tundra", "url": "http://127.0.0.1:8080", "version": "0.3.0",
       "weights": "the exact weight files", "flags": "the settings that matter",
       "config_file": "qwen4.json",
       "start": "bin/tundra serve --config qwen4.json"},
      {"name": "other", "url": "http://127.0.0.1:8081", "api": "anthropic",
       "start": "./start-other.sh", "stop": "./stop-other.sh"}
    ]}

    python3 bench/tundra_bench.py --targets-file targets.json --suite all

`start` may be the server itself (the harness ends it) or a command that returns after it has
launched the server (then give `stop` too). `key_env` names an environment variable that holds
the API key. The key itself is never written to the report. The start and stop commands are
written to it, so keep secrets out of them. Text given as `version`, `sha`, `weights` and `flags`
is copied into the report, and a readable `config_file` is embedded in `report.json`.

## What the report records

The cards, the driver, the CUDA version of the driver and of the toolkit, CPU, RAM, the system,
the commit of this checkout, each target with its model, context size, version, weights and
flags, the order of the blocks, the warm-ups, the sampling settings and seeds, and for every
speed the median, the mean, the spread and the number of clean runs.

Run the harness on the machine that holds the cards. From another machine the hardware fields
stay empty and the report says so.

## How the numbers are defined

| Number | Definition |
|---|---|
| Writing tok/s | answer tokens / (total time - time to the first token) |
| With reading tok/s | answer tokens / total time |
| Reading tok/s | prompt tokens that were not served from a cache / time to the first token |
| Together tok/s | all tokens of all answers / time from the first request to the last word |
| First token p95 | nearest-rank 95th percentile over the chats of the round |

The time to the first token starts when the request is sent and stops at the first piece of
text, thinking included. Thinking is switched off by default (`--thinking on` or `default`
changes that). With one target the harness takes 3 warm-up answers and 5 measured answers per
task (`--warmups`, `--runs`). With several targets each one gets 3 warm-ups after every start
and `2 x cycles x block-runs` measured answers per task.

The `prose` and `code` prompts, the warm-up and run counts and these definitions follow the
public bench scripts of the [club-3090](https://github.com/noonghunna/club-3090) project
(Apache-2.0), which several engines use for their published numbers. The harness is written from
scratch and shares only the two prompt sentences with them. Three things differ on purpose:
club-3090 samples at temperature 0.6 with top_p 0.95 and top_k 20 (pass `--temperature 0.6` to
match), it reads 10,000 and 90,000 tokens only, and its concurrency probe is greedy only.
Compare a number with a published one only when the settings match.

## Quality of a quantized or changed build

Speed does not say whether a smaller or faster build still gives the same answers.
`bench/quality_metrics.py` checks that from logits. It needs no server and no card. Two builds
read the same tokens, each one writes the logits of every position, and the script compares the
two files position by position:

    python3 bench/quality_metrics.py --ref ref.bin --cand cand.bin --markdown \
        --max-cvar1 0.05 --max-confident-flips 0

    python3 bench/tundra_bench.py quality --ref ref.bin --cand cand.bin    # the same tool

The exit code is 0 when every limit holds or none was given, 1 when a limit is broken or a row
holds a NaN, 2 when the input could not be used. `--json OUT.JSON` writes every number.

| Number | Definition | What it shows |
|---|---|---|
| TV | 0.5 x the sum over all tokens of abs(p_ref - p_cand) at one position, from 0 to 1 | The largest change in the probability of any set of tokens |
| CVaR 10%, CVaR 1% | The mean TV of the worst 10% and the worst 1% of the positions: the worst ceil(share x N) of N | Damage that sits in a few positions |
| Top-1 flips | Positions where the most likely token changed | How often greedy decoding would take another token |
| Confident flips, 1 nat | Flips where the top logit of the reference led the second one by at least 1 nat | Real mistakes, without the harmless near ties |
| Confident flips, 0.90 | Flips where the reference gave its top token at least 0.90 | The same, by probability |
| LDD | How far the final hidden state moved, divided by its distance to the nearest decision boundary | Below 1 the top token cannot change |
| KLD, dNLL | KL(p_ref, p_cand), and the change of the negative log-likelihood of the real next token | The usual numbers, kept for comparison |

TV is reported as mean, p50, p95, p99 and max, KLD as mean, p99 and max, LDD as mean, p95, p99,
max and the shares below 1 and at or above 1. The largest logit difference and the cosine
similarity of the logit rows are reported too. A percentile is the nearest rank: the
ceil(q x N)-th smallest value. The softmax and every sum are computed in float64.

### Why the mean KLD and the PPL are not enough

A mean hides a tail. One of the tests builds this case: 1,000 positions, and at 10 of them the
candidate swaps the top two tokens, where the reference gave 0.6 and 0.2. The mean KLD is
0.0044, its p99 is below 0.0001, the PPL moves by 1.1% and 99% of the top tokens agree.
That passes a usual gate. CVaR 1% is 0.40 and all 10 flips are confident ones. In greedy decoding one flipped token
changes the rest of the answer.

A kernel bug often looks like this: wrong only at the edge of a tile, after a cache wraps, or
in one row that overflows. A too coarse quantization of a few weights does the same.

- KLD has no upper limit and no unit. TV runs from 0 to 1 and reads as a probability.
- CVaR 1% tells whether there are broken positions. CVaR 10% tells whether the damage is local
  or spread out.
- A flip between two near-equal tokens is harmless. A flip where the reference led by 1 nat is not.
- LDD tells how much room was left at the positions that did not flip.

With fewer than 100 positions, CVaR 1% is just the worst position, and the report says so.

### LDD

LDD needs three more files: the hidden states after the final norm of both builds (`--h-ref`,
`--h-cand`, each [T, D]) and the output embedding matrix of the reference (`--unembed`, [V, D]),
as `.npy` or as raw float32 with `--hidden-dim D`. For every position it takes the top token `a`
of the reference logits `U h_ref` and

    rho = the smallest (z[a] - z[j]) / norm(u[a] - u[j]) over every other token j
    LDD = norm(h_cand - h_ref) / rho

`rho` is the distance from `h_ref` to the nearest point where another token ties the top one.
So LDD below 1 proves that `U h_cand` has the same top token. This holds for the reference
matrix `U` and a head without a bias. If the candidate also changes the output matrix, compare
the logits as well. `--ldd-top-k K` looks only at the K rivals with the highest logits. That
can only make `rho` larger, so the result is a lower bound of LDD and proves nothing. The
report marks it. `--max-ldd X` fails the run when the largest LDD is above X. The engines have
no option yet that writes these three files, so LDD has been run on made-up data only.

### Files it reads

| Format | Written by | Notes |
|---|---|---|
| `dump-ref` | `--dump-ref OUT.bin` of the `inkling2` engine, with `--prompt-ids` | Carries the tokens, so dNLL works. Also the row-selected form of `INK_KLD_TAIL` and `INK_KLD_STRIDE` |
| `tf` | `--jobs JOBS.jsonl --out DIR` of the `q4lite` engine (`DIR/<id>.tf.bin`) | Whole rows only when the run had `--top` at least the vocabulary size. A top-K file is refused |
| `raw` | `--dump-logits` of the `dsv41` and `hy4flash_gguf` engines, `--kld-eval N --dump-taps DIR` of the `nemochonk` engine (`kld_logits.bin`) | float32 rows with no header. Give `--vocab V` |
| `npy` | numpy | A [T, V] array of float16, float32 or float64 |
| `jsonl` | anything | One position per line: a list of logits, or `{"logits": [...], "target": id}` |

The format is detected per file. `--targets FILE` gives the real next token of every row to
dumps that carry none. A `dump-ref` file holds one more row than it has next tokens. The
script scores that last row too; `--targets-only` leaves it out, as `--kld-eval` of the engine
does. Both files must come from the same tokens, and the script refuses two `dump-ref` files
that do not.

The script uses numpy when it is installed and plain Python when it is not. Both give the same
numbers: on 32 positions of 200,058 logits the largest difference was 4 parts in 10^13.
On an Apple M5 Pro that run took 0.15 s with numpy 2.6 on Python 3.13 and 4.3 s with plain
Python 3.9.
The reader was checked against the layout in the engine source and against files written by the
tests. It has not yet been run on a dump from a real model.

The choice of TV, CVaR, LDD and confident flips follows the quality report that the
[optiq](https://github.com/srose69/optiq) project describes in public. The script is written
from the formulas above and shares no code with it.

## Honest use

- A report describes one machine, one model, one set of weights and settings. Say which.
- Do not quote a number from a run that printed warnings without quoting the warning.
- Write "not measured" for what you did not run.

## Tests

    python3 -m unittest discover -s bench

The tests start small local servers that imitate both APIs. They need no GPU and no network.
The quality tests use hand-made logits and run their numpy half only when numpy is installed.
