# A/B runs of SGLang commits (reference)

The scripts and configuration files that measured the served latency tables of
[sgl-project/sglang#53919](https://github.com/sgl-project/sglang/pull/53919),
with the benchmark in this directory's parent at this commit. They are kept as
the record of how those numbers were made, and are not maintained.

For new measurements use the benchmark's experiment files
([#4](https://github.com/lauthu/recsys-examples/pull/4)): there one file names
the arms and their images, and the runner alternates the arms itself.

## What a run does

- **Arm:** one solution file (`configs/solutions/`) served from one SGLang
  checkout. The image holds only SGLang's dependencies; the benchmark mounts the
  checkout and checks that it is clean and at the recorded commit.
- **Rounds:** every round measures each arm once, on a new server. Odd rounds
  run the arms as listed, even rounds in reverse.
- **Reference:** the first arm. Changes are paired by round and request, with a
  95% bootstrap interval (`compare_arms.py`).
- **One invocation:** `run_arms.py` writes one solution file per arm and round
  and passes them all to a single `run_benchmark.py` call.

## Files

| File | What it does |
| --- | --- |
| `runs.sh` | The published runs by kind: scenario, arms, rounds |
| `run_ab.sh` | One run: writes the arms file, runs it, keeps the server logs |
| `make_arms.py` | Arms file from a scenario and `ARM[=SOLUTION]@SOURCE` |
| `run_arms.py` | Runs an arms file in alternating order |
| `keep_server_logs.py` | Copies each server's log before the benchmark deletes it |
| `tables.sh` | A finished run's tables, from the three scripts below |
| `compare_arms.py` | Mean latency per arm and paired change against a reference |
| `compare_outputs.py` | Returned beams against a reference arm |
| `decode_batches.py` | How many decode batches replayed which graph |
| `round_agreement.py` | One arm's beams between its own rounds |
| `latency_by_width.py` | Mean latency by the request's beam width |
| `latency_summary.py` | Mean, p50, p95 and throughput per arm, as JSON |
| `report_table.py` | One table of means and paired changes |
| `configs/scenarios/` | Workloads: `ab_*` are the published ones, `smoke_*` short checks |
| `configs/solutions/` | Arms; the commit is filled in from the checkout |
| `image/` | The image's Dockerfile and requirements |

## Run it

```bash
cd examples/sid_gr_inference_benchmark
docker build --target runtime -t sglang-main:runtime-cu131-a92f5a1ed2 ab/image
python3 tools/make_catalog.py --items 1000000 --codebook-size 256 --output catalog-1m-c256.jsonl

export SOURCES="main=/path/to/sglang-main pr=/path/to/sglang-pr"   # detached checkouts
export MODELS_DIR=/path/to/models CATALOG=$PWD/catalog-1m-c256.jsonl GPU=0
ab/runs.sh OUTPUT mixed
ab/tables.sh OUTPUT/mixed-01 eager fixed fixed variable variable_stream_k
```

A run writes, under `OUTPUT`:

- `NAME/<engine>__abc-r<round>-<arm>/`: the benchmark's report and
  `results.json.gz` of one arm in one round;
- `NAME-arms.json`: each arm's solution, checkout, image and commit;
- `NAME.invocation.json`: the command, the order of the arms, the CPUs and GPU;
- `NAME.server-logs/` and `NAME.log`.

## The published runs

Every run: closed loop, 300 requests per concurrency and round after 10
warm-ups, the server on three cores and their siblings, the client on one.

| Kind (`runs.sh`) | Rounds | H100 | RTX PRO 6000 Blackwell | In the PR description |
| --- | ---: | --- | --- | --- |
| `mixed` | 5 | yes | yes | summary tables |
| `fixed` | 5 | yes | yes | one beam width |
| `native` | 3 | | yes | without a trie |
| `1p7b` | 5 | yes | | Qwen3-1.7B line |
| `ordinary` | 2, then 3 | yes | | regular requests in the batch |
| `30b` | 5 | yes | | no |
| `wide`, `off` | 1 | | yes | no |

- **H100:** `main` at `3810e97555`; the PR at `63a0e8b75a` for `fixed` and
  `ordinary`, at `52396ef27f` for the others.
- **RTX PRO 6000 Blackwell:** `main` at `a92f5a1ed2`, the PR at `32e38c2bdf`.
- The two machines differ in GPU and CPU: compare rows within a table.

## What these numbers do not guarantee

- **The image is recorded, not checked.** A run names the image; nothing
  verifies it is the build an earlier run used. `image/requirements.txt` leaves
  most versions open, so a rebuild can differ.
- **Two switches in a solution's `env` are the benchmark's, not SGLang's:**
  - `BENCH_SLOT_HEADROOM: '2'` doubles the server's request slots. The saved
    results list `max_running_requests` before that factor.
  - `BENCH_DECODE_GRAPH_SIZES: padded` gives an eager arm the decode graph sizes
    of the variable-width arms (`eager_padded.yaml`).
- **The engine is named `vedantjh2-sglang`** although the arms serve upstream
  SGLang: the adapter was written for that fork's trie head and has followed
  upstream's setting names since.
- **Noise is not measured.** The intervals cover the rounds of one run; no arm
  is measured twice.
- **Nothing checks the machine.** Work on other cores, or a GPU below its
  clocks, changes the latency and leaves no trace in the results.
