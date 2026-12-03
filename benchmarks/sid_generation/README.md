# SID generation benchmark

Measures the beam-search latency and throughput of HTTP inference servers and
shows where each engine's time goes. Every engine gets the same seeded
requests, the same checks and the same report.

For the SID-GR engine's own quick starts, offline checks and comparison
scripts, see [the SID-GR example](../../examples/sid-gr-inference/README.md).
Use this suite for comparisons that need a common HTTP workload, pinned
engine images and per-round reports.

| `engine` | Server | Beam-search API |
| --- | --- | --- |
| `sid-gr` | [SID-GR](../../examples/sid-gr-inference) | `n` beams |
| `sglang` | [SGLang](https://github.com/sgl-project/sglang): `main`, a pull request's branch or a fork | `beam_width`; with a catalog, the trie output head, at a commit that has it |
| `vllm-gr` | [vLLM-GR](https://github.com/vllm-project/vllm-gr) | native `/v1/completions`, full-vocabulary Beam search |

## Quick start

Requirements: Linux, Python 3.10+ with PyYAML and Jinja2, Docker with the NVIDIA
runtime, the checkpoint the scenario pins, and the image of each solution
([images/](images/README.md)).

```bash
cd benchmarks/sid_generation
# Build from a local clone containing the pinned commit.
images/build.sh configs/images/sglang_main_a92f5a1.yaml /path/to/sglang

python3 run_benchmark.py --scenario configs/scenarios/qwen3_0_6b.yaml \
  --solution configs/solutions/sglang.yaml \
  --model /path/to/Qwen3-0.6B --output logs/sglang --allow-dirty \
  --server-cpus 0-9 --client-cpus 10 --gpu 0
```

- The example permits a local rebuild with `--allow-dirty`. For an exact
  reproduction, load the pinned image and omit that flag. The report records
  the actual image ID and whether the pin matched.
- `--cache-dir DIR` sets the parent directory for per-image JIT caches.
  A dry run previews the pinned IDs. A live run using a local rebuild uses
  that build's actual ID.
- Repeat `--solution` to compare solutions. They run one after another, and
  `--baseline NAME` picks the one the others are compared with (default:
  `sglang`, else the first).
- `--experiment FILE` runs one comparison from one file; its solutions take
  turns (see [Experiment](#experiment)).
- `--dry-run` checks the inputs and prints what the benchmark adds to each
  solution and the `docker run` commands.
- `python3 tools/render_reports.py OUTPUT` renders the reports again from the
  saved results, without Docker or a GPU.

## Offline whole-batch benchmarking

The [OneRec scenario](configs/scenarios/onerec_1_7b_offline.yaml) uses one
synchronous native call with B prompts per sample. The [RTX experiment](configs/experiments/onerec_1_7b_offline_rtx.yaml)
pairs the two solutions over 66 distinct shapes. To check a single shape:

```bash
python3 run_offline_benchmark.py --experiment configs/experiments/onerec_1_7b_offline_rtx.yaml \
  --model /path/to/OneRec-1.7B --gpu 0 --cpus 0-7 --cache-dir /tmp/gr-cache \
  --output results/rtx --cell 4 128 1024
```

Omit `--cell` for the grid. To benchmark an individual solution, pass
`--scenario` and `--solution` in place of `--experiment`. Each cell starts a
fresh engine. The scenario sets the effective input length including the
optional boundary, the batch size, search width and generated tokens. This
preset left-pads text with newline IDs and uses identical rows. Seeded token
IDs and distinct rows are also supported. The OneRec three-token limit is a
preset option. HTTP workloads retain their seeded stream and use
`workload.concurrency` for independent in-flight requests. Both modes use
`runs.warmups` and `runs.samples`. Existing HTTP YAMLs and saved reports
with `runs.requests` remain readable.

Both native drivers disable prefix caching, use the scenario dtype, freeze
worker and caller GC after warmup, and time each blocking native API call
through host return. Input construction, beam materialization for validation,
hashing and snapshots run outside that interval. A CPU container using the
baseline image materializes the effective token IDs once and both arms read
the same saved input file. vLLM-GR returns lazy full
sequences. The saved candidates use generated token IDs and cumulative log
probabilities. Each row must have W distinct sequences with finite descending
scores. Native candidate pools are W in vLLM-GR and 2W in SGLang. Paired
results report top-1 equality, set and rank overlap and the largest score
difference for matching token sequences.

Each cell saves its effective prompts, checked beams, sample-to-beam hashes,
all batch times, worker attention implementations and measured graph counts.
P99 uses linear interpolation across 48 samples. The host records checkpoint
and image pins, source hashes, the Docker command, CPU activity and GPU slowdown.
Matching output directories resume verified cells. The RTX solution selects FA4 prefill.
Select `onerec_1_7b_offline_h20_a100.yaml` for the same 66 shapes on H20 or
A100, or `onerec_1_7b_offline_l20.yaml` for the L20 comparison's 62 shapes.
These two presets request FlashInfer for prefill and decode. The runner
checks the loaded worker backend on the target GPU. Each preset uses the
same 3 warmups and 48 samples for both engines, including L20 where the
published sample counts vary by configuration.

## Outputs

```text
OUTPUT/summary.md, load.svg, lengths.svg                several solutions, side by side
OUTPUT/<name>/report.md, results.json.gz                one solution or arm
OUTPUT/<name>/load.svg, breakdown.svg, sunburst.svg
OUTPUT/<name>/profile.nsys-rep, load_profile.nsys-rep
```

With one solution, its files are in `OUTPUT`.

- `report.md`: throughput and latency at each concurrency, where a request's
  time goes, the engine's steps, the GPU profiles, the setup and how to
  reproduce it.
- `summary.md`: the change in mean latency against the baseline, latency by
  prompt length, kernel time per request, output agreement, versions and the
  packages whose versions differ between the solutions.
- `results.json.gz`: everything measured and observed; the reports are rendered
  from it alone. Text values of settings whose name ends in TOKEN, SECRET,
  PASSWORD or KEY are saved as `redacted`.
- Charts: `load.svg` (throughput and latency against concurrency),
  `lengths.svg` (latency against prompt length), `breakdown.svg` (where a
  request's time goes) and `sunburst.svg` (GPU time per request by phase,
  section and kernel family).
- `load.svg` and `load_profile.nsys-rep` need several concurrency values,
  `lengths.svg` prompts of several lengths.

## How it measures

1. **Rounds.** Each of `runs.rounds` rounds starts a new container and server
   and measures every concurrency, starting at a different one each round. The
   results pool all rounds.
2. **Load.** A closed loop: at concurrency *k*, *k* clients each send their
   next request as soon as the reply arrives. Each client first sends
   `runs.warmups` unmeasured requests, then the clients send `runs.samples`
   measured ones. No request is sent twice.
3. **Latency and throughput.** Latency is the client's time from sending a
   request to parsing its reply, over a new loopback HTTP connection.
   Throughput is measured requests per second, from the first send to the last
   reply of a round.
4. **Statistics.** Mean, p50, p95 and p99, with 95% confidence intervals from a
   bootstrap over the rounds, then the requests. The change against the
   baseline is paired request by request. The intervals cover one invocation
   only; `refresh_baseline` measures the noise beyond them.
5. **Where the time goes.** Hooks time the request handler and every engine
   step. Each latency splits into queue, prefill, decode, and HTTP and
   response; the steps give batch sizes and the share of time the engine was
   busy.
6. **GPU profiles.** Separate servers run under Nsight Systems; no latency
   comes from them.
   - One request at a time (`runs.profile_requests`): GPU time by phase and
     section.
   - Under load, with several concurrency values (`runs.profile_concurrency`,
     default the largest): GPU time per engine step and per request. Not with
     overlapping schedulers (SGLang with overlap enabled and vLLM-GR).
7. **Checks.** Any failure fails the run.
   - Replies: the requested number of distinct beams of `output_tokens` valid
     tokens, scores finite and descending; with a catalog, every beam is a
     catalog item.
   - Server: weights in the scenario's dtype; with a catalog, SGLang's trie
     output head in every batch of beam requests.
   - CUDA graph replays and differing package versions are reported, not
     checked.
8. **The machine.** The runner refuses to start while other processes use the
   GPU or other work takes more than two CPU cores. It stops when the GPU ran
   below its clocks for more than a second while a server ran, as an
   overheating GPU does. `--allow-busy` overrides both; the reports name every
   server that ran next to such work or on a slowed GPU.
9. **Output agreement** (`summary.md`): each solution's first-round beams
   against the baseline's, request by request. It shows consistency, not
   correctness: reduced precision can flip near-tied beams.

## What the benchmark patches

The benchmark runs each engine's own HTTP server from its image, with only the
hooks its launcher lists in `patches()` ([sglang.py](bench/engines/sglang.py),
[sid_gr_server.py](bench/engines/sid_gr_server.py),
[vllm_gr_server.py](bench/engines/vllm_gr_server.py)).

- A hook calls the original with the same arguments and returns its result. It
  only counts calls, notes times or pushes NVTX ranges, and never synchronizes
  the GPU.
- A missing target stops the server, except the NVTX section of code that only
  some commits have. `server.log` lists every patch applied or skipped.

| What | For | SGLang | SID-GR |
| --- | --- | --- | --- |
| Routes | readiness, runtime facts, configuration, profiler | adds `/pilot/ready`, `/pilot/runtime`, `/pilot/config` | adds `/pilot/runtime`, `/pilot/config`, `/pilot/profile/start` and `stop` |
| Runtime facts | packages, attention backends, weights' dtype, overlap scheduler | `Scheduler.get_internal_state` | read in `/pilot/runtime` |
| Request times | queue, prefill, decode, response | `/generate` | `_handle_sglang_generate` |
| Step times | batch sizes, engine busy | `get_next_batch_to_run`, `run_batch`, `process_batch_result`, `ScheduleBatch.copy` | `_run_prefill`, `_run_decode_batch` |
| Counters | CUDA graph use, code paths taken | `ModelRunner.forward`, `BeamGroup.finalize` | read from the engine's own status |
| NVTX ranges, GPU profiles only | phases, sections, steps | input preparation, forward, beam selection, beam KV, results | prefill, decode steps, SID-GR's profile sections |

vLLM-GR serves the pilot routes alongside its native completions router. Its
HTTP handler records request times. The output processor copies each beam's
cumulative log probability into the next runtime snapshot, keyed by request ID.
The client joins these scores with the native response's `choices[].token_ids`
in choice order. This preserves the server's scoring and HTTP serialization.

The single-GPU executor hosts the worker and scheduler in one process. The
worker installs hooks on `schedule` and `update_from_output` to time each
dispatch, counts decode graph replays, and marks the CUDA stage runner's
`execute` and `sample` during profiling. The profiler controls run in that
worker. Async scheduling can have two outstanding stages, so the benchmark
skips the under-load trace and still measures latency at every concurrency.

## Configuration

| Input | Says | Where |
| --- | --- | --- |
| Scenario | what is measured: model, workload, rounds, optional catalog | `configs/scenarios/*.yaml` |
| Image | one engine at one commit, as a Docker image | `configs/images/*.yaml` |
| Solution | one configuration to measure: the image, environment, server settings | `configs/solutions/*.yaml` |
| Experiment | one comparison: a scenario and the solutions to compare, each as an arm | `configs/experiments/*.yaml` |
| Command line | where it runs: checkpoint, catalog file, CPUs, GPU | `run_benchmark.py` options |

- A path in these files is relative to `configs/`.
- The engine's adapter derives the rest, such as CUDA graph sizes, request
  slots, ports and paths. A solution must not set them, so any solution runs
  with any scenario on any machine. Nothing comes from the runner's
  environment.
- The files load into typed classes ([bench/config.py](bench/config.py)):
  unknown keys, wrong types and out-of-range values fail before any container
  starts.

### Scenario

```yaml
model:                        # Hub id, revision and file SHA-256s; dtype while serving
workload:
  context_length: 2048        # prompt tokens; the longest with min_context_length
  min_context_length: 256     # optional: lengths drawn uniformly up to context_length
  beam_width: 256
  beam_widths: [16, 64, 256]  # optional: requests cycle through these; `sglang` only
  output_tokens: 3            # one from prefill, the rest from decode steps
  concurrency: [1, 2, 4, 8]   # requests in flight: one value, or several in turn
  seed: 42                    # seeds the token IDs and lengths
runs:
  rounds: 5                   # each starts a new server and measures every concurrency
  samples: 500                # measured requests per concurrency in each round
  warmups: 10                 # unmeasured requests per client before them
  profile_requests: 3         # requests each GPU profile captures
  profile_concurrency: 4      # optional: the concurrency profiled under load; default the largest
catalog:                      # optional: see Catalog filtering
  sha256: <SHA-256 of the catalog JSONL>
  sid_codebooks:              # where its semantic-ID tokens sit in the vocabulary
    token_start: 1000
    codebook_size: 256
```

- One deployment per engine serves every concurrency, sized for the largest.
- Every SGLang solution gets the same decode CUDA graph sizes: each multiple of
  `beam_width` up to the largest batch, plus a dense list of sizes below it,
  so a batch of other widths pads little.
- With `min_context_length`, SGLang captures prefill graphs in 1.5× steps,
  since it replays a graph only below 2× padding. SID-GR captures graphs only
  for `context_length`, so other lengths run without them.

### Solution

```yaml
engine: sglang                           # sid-gr, sglang or vllm-gr
image: images/sglang_main_a92f5a1.yaml   # the image that holds the engine
env:                                     # the server's environment, as strings
server_settings:                         # engine-specific
```

- `env`: `OMP_NUM_THREADS` and `MKL_NUM_THREADS` default to the number of
  server CPUs.
- `server_settings` of SGLang: `ServerArgs`, passed verbatim; what is not
  listed keeps SGLang's default. The runner sets the model path, host, port,
  dtype, seed, CUDA graph sizes, an admin key (SGLang requires one for its
  profiling controls) and the request slots: twice the exact fit, since
  SGLang's prefill admission holds a batch to about half of an exact-fit pool.
- `vllm_gr.yaml` sets the native GR decode and prefill graph switches.
  The adapter sends a flat token-ID prompt with `use_beam_search`,
  `return_token_ids`, fixed `n` (1–1024) and no boundary tokens. FP16 and BF16
  are supported. Each POST is one logical Beam batch of size one. Concurrent
  requests queue independently. Startup sizes the context, candidate width and
  generation budget from the workload, and disables prefix caching and chunked
  prefill. Per-request `beam_widths` cannot share this fixed physical width.
- A value a run depends on, such as `page_size: 1`, stays in the solution with
  a comment saying why.
- To compare variants of a setting, copy the file and list the copies as the
  arms of an experiment. For another commit, add its image file and a solution
  that names it.

### Image

An image file names one engine at one commit: `engine`, `source` (URL, branch,
commit), `name` and `id`. [images/](images/README.md) has the format, the
recipes and how an SGLang image is built on another one (`base`).

- The image holds the engine. The benchmark mounts only its own code and the
  checkpoint.
- `id` is the build that runs. An image keeps its ID through a push and a pull,
  so a registry can keep the build under `name`. A rebuild gets a new ID and
  runs only with `--allow-dirty`, which the report states.

### Experiment

```yaml
scenario: scenarios/qwen3_0_6b_catalog_mixed_widths.yaml   # paths from configs/
baseline: eager                   # the arm the others are compared with
refresh_baseline: true            # measure it a second time in every round
arms:                             # each arm is one solution
  - name: eager
    solution: solutions/sglang.yaml
  - name: variable_width
    solution: solutions/sglang_53919_decode_graphs_variable_width.yaml
```

- One file is one comparison: what a table in a pull request reports. The
  command line says only where it runs; each file starts with its command.
- The shipped experiments preserve the inputs for the SGLang #53919 and GR
  paged-attention comparisons. For a SID-GR versus SGLang run, use the same
  scenario with `--solution configs/solutions/sid_gr.yaml` and
  `--solution configs/solutions/sglang.yaml`.
- Each arm is one solution, under the name its output directory and its row in
  `summary.md` get. Two arms cannot run the same solution.
- The arms take turns. Every round measures each arm once on a new server: odd
  rounds in the listed order, even rounds in reverse, so drift favors no arm.
- `refresh_baseline: true` measures the baseline a second time in every round,
  as the arm `<baseline>-refresh`. The difference between the two is the noise
  of the run, and `summary.md` says which changes are beyond it.
- Each arm's `report.md` states what ran, read from the server: CUDA graph
  replays, attention backends, package versions and settings.

## Catalog filtering

A scenario with `catalog.sha256` constrains every beam to a catalog item. Pass
the file with `--catalog items.jsonl`:

```jsonl
{"item_id": "item-a", "token_ids": [1000, 2000, 3000]}
{"item_id": "item-b", "token_ids": [1001, 2000, 3001], "metadata": {"genre": "drama"}}
```

- Token IDs are model token IDs. Item IDs and paths are unique, every path has
  `output_tokens` tokens, and at least `beam_width` first tokens are distinct,
  so every beam survives each step.
- SID-GR reads the JSONL. SGLang gets a trie output head file; the head takes
  exactly three codebooks (`catalog.sid_codebooks`), so `output_tokens` must
  be 3.
- vLLM-GR's table compiler binds a three-level SID catalog to the model's
  tokenizer and SID markers. The adapter rejects catalog scenarios during
  validation.
- Scores differ even when the beams match: SID-GR normalizes over the allowed
  tokens, SGLang over the vocabulary.
- [tools/make_catalog.py](tools/make_catalog.py) writes a seeded synthetic
  catalog and prints the scenario keys for it:

```bash
python3 tools/make_catalog.py --items 1000000 --codebook-size 1024 --output catalog-1m.jsonl
```

## Reproducibility

The runner refuses to start when a pin does not hold:

| Pin | Where | Checked |
| --- | --- | --- |
| Image | `id` in the solution's image file | the local image has that ID and is labeled with the commit the file names |
| Checkpoint | `model` in the scenario | SHA-256 of `config.json` and every weight and index file |
| Catalog | `catalog.sha256` in the scenario | SHA-256 of the `--catalog` file |
| Experiment | the file itself | its SHA-256 and the order of every round are saved with the results |

- It also refuses to start while another benchmark container runs, and fails
  if the benchmark code or the model files change during the runs.
- Each report ends with what reproduces it: the image and the commit it holds,
  file hashes, the Nsight Systems version and the command.

## Layout

```text
run_benchmark.py   the CLI: checks the inputs, runs the rounds and profiles, writes the outputs
configs/           scenarios/, images/, solutions/, experiments/
images/            image recipes and build.sh
bench/             configuration classes, pin and machine checks, the client, the catalog
bench/engines/     per engine family an adapter and a launcher; how patches are applied
bench/outputs/     saved results, trace summaries, reports, charts, templates
tools/             make_catalog.py, render_reports.py
tests/             CPU-only tests
```

## Adding an engine

1. **An adapter:** a subclass of `Adapter` (bench/engines/adapter.py), listed
   in `ENGINES` in bench/engines/\_\_init\_\_.py. It holds no settings: it
   says how to check a solution, start and call the server, read beams and
   scores, and which runtime facts to check.
2. **A launcher** that runs the engine's own HTTP server with patches for
   request and step times, the `/pilot/*` routes and the NVTX ranges of the GPU
   profiles:
   - `bench/request:<rid>`, `bench/phase:<rid>:<phase>` and
     `bench/section:<rid>:<name>`; without phases and sections, kernel time is
     reported as `unknown`;
   - under load: `bench/step:<n>` and `bench/inflight:<rid>`.
3. **An image recipe** in images/ with its case in `build.sh`, an image file
   and a solution that names it.

Engines without an HTTP server, such as TensorRT-LLM and FlashRec,
first need a thin server around their beam-search API.

## Tests

```bash
python3 -m pytest tests
```

The tests need no GPU, Docker or model.

The vLLM-GR solution accepts the native boolean settings `beam_graph_enabled`
and `prefill_graph_enabled`. The adapter derives beam shapes, candidate width,
decode steps and prefill buckets from the fixed-length HTTP workload. The
single-GPU worker shares its process with the scheduler. The runner freezes
GC there and in the HTTP process before sending workload requests.
