# Benchmark images

An image holds one engine at one commit, with its dependencies and Nsight
Systems. The benchmark starts the server the image holds; it mounts only its own
code and the checkpoint. Each image has a file in `configs/images/`, which a
solution names:

```yaml
engine: sglang                # which engine it holds; decides the recipe below
source:                       # the commit it holds
  url: https://github.com/sgl-project/sglang
  branch: main
  commit: <commit>
base: images/<other>.yaml     # optional, SGLang only: see "On a base image"
name: sgl-project-sglang:main-a92f5a1ed203   # its Docker name
id: "sha256:<image ID>"       # the build the benchmark runs
```

- **Build:** `build.sh IMAGE CHECKOUT` builds the image from a clone that has
  the commit, whatever the clone's work tree holds, names it `name` and labels
  it with the source URL, commit and branch. It prints the image's ID, which
  goes into the file as `id`.
- **Keep:** push the build to a registry under `name` and pull it where it is
  needed. An image keeps its ID through a push and a pull, and the benchmark
  finds the local image by that ID, whatever it is called locally.
- **Names** follow `<owner>-<repo>:<branch>-<commit>`.
- **A rebuild** gets a new ID, since the recipes leave versions open. It runs
  only with `--allow-dirty`, and its report says the pin was not enforced.

| Image file | Engine and source | Recipe |
| --- | --- | --- |
| `sglang_main_a92f5a1.yaml`, `sglang_main_3810e97.yaml` | `sglang`: [sgl-project/sglang](https://github.com/sgl-project/sglang) `main` at a92f5a1 and at 3810e97 | the source's `docker/Dockerfile`, target `framework_final`, with the source from the build context (`BRANCH_TYPE=local`) and without the optional `sgl-nvidia-mega` source |
| `sglang_53919_32e38c2.yaml` | `sglang`: sgl-project/sglang#53919 at 32e38c2 | on the base image `sglang_main_a92f5a1.yaml` |
| `sglang_gr_paged_attention_5693cb3.yaml` | `sglang`: the fork [Clebrate/sglang](https://github.com/Clebrate/sglang/tree/lyl/gr-paged-attention), branch `lyl/gr-paged-attention` at 5693cb3, on `main` of 2026-11-10 | the fork's `docker/Dockerfile`, as for `main` |
| `sid_gr_main_4474c04.yaml` | `sid-gr`: [NVIDIA/recsys-examples@4474c04](https://github.com/NVIDIA/recsys-examples/tree/4474c04a906ad974412f2b54c306db5e31e1593a), `main` | [Dockerfile.sid-gr](Dockerfile.sid-gr): an SGLang release, the dependencies the commit declares, and the engine's two directories at `/source` |
| `vllm_gr_main_af5e913.yaml` | `vllm-gr` at [af5e913](https://github.com/vllm-project/vllm-gr/tree/af5e913dee82d0d624d7826f2c298d68a6f6f0e1) | [Dockerfile.vllm-gr](Dockerfile.vllm-gr) |

```bash
images/build.sh configs/images/vllm_gr_main_af5e913.yaml /path/to/vllm-gr
images/build.sh configs/images/sglang_main_a92f5a1.yaml /path/to/sglang     # any clone with the commit
images/build.sh configs/images/sglang_53919_32e38c2.yaml /path/to/sglang    # seconds: on the base image
images/build.sh configs/images/sid_gr_main_4474c04.yaml ../..
```

## On a base image

An SGLang image file with `base` is built on the image that file names: the
base image with `python/sglang`, SGLang's Python package, replaced by this
commit's. If you rebuild the base locally, set `id` in your local copy of its
image YAML to the ID printed by the build before building the child.
The builder keeps a local `sid-gr-bench-base:<full image ID without sha256:>`
tag for each base it uses, so layered builds can reference the exact image.
SGLang's Dockerfile installs the package in place
(`/sgl-workspace/sglang`), so the server runs the replaced code.

- It builds in seconds; a build by SGLang's Dockerfile takes about half an hour.
- The two images share every dependency, so a latency difference between a
  pull request and the `main` commit it branches from is the code's.
- `build.sh` refuses it when the two commits differ outside `python/sglang`,
  the docs and the tests, for example in `python/pyproject.toml`, the
  Dockerfile or compiled code: such a commit needs a build of its own.

Images built apart can hold different package versions, and a fork pins its
own. `summary.md` lists the packages whose versions differ between the
solutions it compares.

## vLLM-GR

The recipe uses the digest of `vllm/vllm-openai:v0.30.0`, installs the
pinned checkout with its CUDA requirements and applies its v0.30.0 CLI
dispatch patch to the installed vLLM package. This enables `vllm serve
/model --gr`. The CUDA repository supplies Nsight Systems.

## SID-GR

SID-GR's quickstart (`scripts/run_container.sh`, then
`scripts/bootstrap_container_env.sh --project-kernels`) installs
`sid-gr-inference[kernels]` into the moving `lmsysorg/sglang:dev-cu13` image.
Dockerfile.sid-gr pins that setup to the SGLang release whose kernel stack those
pins match, v0.5.12.post1, current when SID-GR set them: FlashInfer 0.6.11.post1,
CUTLASS DSL 4.5.1 and Quack 0.4.1. On it the pins change only `packaging` (26.2
to 25.0). Later releases ship CUTLASS DSL 4.5.2 or newer (and, from v0.5.16,
Quack 0.6), which the pins would downgrade under SGLang's own pins. `build.sh`
reads `pyproject.toml` from the pinned commit, not from the work tree.

In this image SID-GR selects no SGLang kernel (`tools/check_kernel_backends.py`):
FlashInfer for the norms, RoPE and top-k, its own JIT kernels for the MLP, and
`corelib/gr_decode_atten` for decode attention. Prefill attention uses torch
SDPA, as before: the image's `flash_attn` is FA4's namespace package, which has
no `flash_attn_func`, so `auto` falls back.

`examples/sid-gr-inference/Dockerfile` is not used. It copies a `third_party/`
submodule that exists only in SID-GR's standalone repository, so it does not build
here. Its default base, PyTorch 2.6.0 with CUDA 12.4, has no sm_120 kernels, no
nvcc for SID-GR's JIT kernels and no Nsight Systems.

## Versions

Read from the servers that ran in the images built on 2026-11-30 and, for the
fork, on 2026-12-01 (the three images of `main` and #53919 report the same):

| Image | torch | FlashInfer | CUTLASS DSL | Quack | sglang-kernel | Nsight Systems |
| --- | --- | --- | --- | --- | --- | --- |
| `sglang`: `main`, #53919 | 2.14.1+cu130 | 0.7.4 | 4.8.0 | 0.6.5 | 0.4.11 | 2026.4.1 |
| `sglang`: the GR paged attention fork | 2.14.1+cu130 | 0.7.3 | 4.8.0 | 0.6.5 | 0.4.10 | 2026.4.1 |
| `sid-gr` | 2.11.0+cu130 | 0.6.11.post1 | 4.5.1 | 0.4.1 | 0.4.2.post2 | 2026.2.1 |

Measurements before 2026-10-21 ran SID-GR in an image layered on an SGLang
nightly (`lmsysorg/sglang@sha256:b5c48869…`, dev build `e6072935` of 2026-10-12),
with torch 2.9.1, FlashInfer 0.6.8.post1, CUTLASS DSL 4.5.1 and Quack 0.4.1.

The runner never pulls or builds images. It records each image's name, ID,
local tags, repository digests and labels in the report, with the package
versions it reads from the running server.

An image YAML may record a pushed manifest in `registry_ref`. For private mirrors,
set `BENCH_REGISTRY` to the registry host and namespace and substitute that prefix
in the reference. Pull the resulting reference, then use `docker tag` to give it
the YAML's local `name`. The runner verifies the local image configuration digest
(`id`) and source labels. The registry manifest has its own digest.
