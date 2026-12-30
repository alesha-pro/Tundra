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
        --target tundra=http://127.0.0.1:8080,version=0.2.2 \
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
      {"name": "tundra", "url": "http://127.0.0.1:8080", "version": "0.2.2",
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

## Honest use

- A report describes one machine, one model, one set of weights and settings. Say which.
- Do not quote a number from a run that printed warnings without quoting the warning.
- Write "not measured" for what you did not run.

## Tests

    python3 -m unittest discover -s bench

The tests start small local servers that imitate both APIs. They need no GPU and no network.
