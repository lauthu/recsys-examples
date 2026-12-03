#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Build the image an image file describes: images/build.sh IMAGE CHECKOUT
#   IMAGE     a file in configs/images/: the engine, its commit, the image's name
#   CHECKOUT  a clone of the engine's repository that has the commit
# The image holds the engine at that commit, whatever the clone's work tree
# holds, gets the name the file gives and is labeled with the source URL, commit
# and branch. The last line printed is its ID, the file's `id`.
# How it is built depends on the engine:
#   sglang                  the source's own docker/Dockerfile, target
#                             framework_final. With `base` in the image file:
#                             the base image with SGLang's Python package
#                             replaced by this commit's
#   vllm-gr                 Dockerfile.vllm-gr: vLLM 0.30.0, the pinned GR
#                             package, its CLI dispatch patch and Nsight Systems
#   sid-gr                  Dockerfile.sid-gr: an SGLang release, the
#                             dependencies the commit declares, and the source
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
usage="usage: build.sh IMAGE CHECKOUT"
image_file="${1:?$usage}"
checkout="${2:?$usage}"

# field FILE KEY[.KEY]: a value of a YAML file; empty if it has none.
field() {
  python3 -c 'import sys, yaml
value = yaml.safe_load(open(sys.argv[1]))
for key in sys.argv[2].split("."):
    value = (value or {}).get(key)
print("" if value is None else value)' "$1" "$2"
}
fail() { echo "build.sh: $*" >&2; exit 1; }

engine="$(field "$image_file" engine)"
url="$(field "$image_file" source.url)"
commit="$(field "$image_file" source.commit)"
branch="$(field "$image_file" source.branch)"
name="$(field "$image_file" name)"
base="$(field "$image_file" base)"
git -C "$checkout" cat-file -e "$commit^{commit}" 2>/dev/null ||
  fail "$checkout does not have commit $commit; fetch $url"
labels=(--label "org.opencontainers.image.source=$url"
  --label "org.opencontainers.image.revision=$commit"
  --label "org.opencontainers.image.ref.name=$branch")
context="$(mktemp -d)"
trap 'rm -rf "$context"' EXIT
build() { DOCKER_BUILDKIT=1 docker build "${labels[@]}" -t "$name" "$@" "$context"; }
[[ -z "$base" || "$engine" == sglang ]] || fail "only sglang images take a base"

case "$engine" in
  sglang)
    if [[ -n "$base" ]]; then
      # The base image with SGLang's Python package replaced by this commit's.
      # The two commits may differ only in that package, the docs and the tests:
      # then the base image's dependencies are this commit's too.
      package=python/sglang
      base_file="$(dirname "$image_file")/../$base"   # `base` is relative to configs/
      base_commit="$(field "$base_file" source.commit)"
      base_id="$(field "$base_file" id)"
      git -C "$checkout" cat-file -e "$base_commit^{commit}" 2>/dev/null ||
        fail "$checkout does not have base commit $base_commit; fetch $(field "$base_file" source.url)"
      other="$(git -C "$checkout" diff --name-only "$base_commit" "$commit" -- . \
        ":(exclude)$package" ':(exclude)docs' ':(exclude)test')"
      [[ -z "$other" ]] || fail "$commit differs from the base's $base_commit" \
        "outside $package, docs and test, so it needs a build of its own" \
        "(no base): $other"
      git -C "$checkout" archive "$commit" "$package" | tar -x -C "$context"
      # FROM needs a tag. Reuse an alias for this exact base ID across builds.
      base_tag="sid-gr-bench-base:${base_id#sha256:}"
      tagged_id="$(docker image inspect --format '{{.Id}}' "$base_tag" 2>/dev/null || true)"
      [[ -z "$tagged_id" || "$tagged_id" == "$base_id" ]] ||
        fail "$base_tag already points to $tagged_id (expected $base_id)"
      docker tag "$base_id" "$base_tag" ||
        fail "the base image $base_id ($base) is not local: pull it or pin a local build"
      installed=/sgl-workspace/sglang/$package   # where SGLang's Dockerfile puts it
      printf 'FROM %s\nRUN rm -rf %s\nCOPY %s %s\n' \
        "$base_tag" "$installed" "$package" "$installed" >"$context/Dockerfile"
      echo "building SGLang at $url@$commit ($branch) on the image of $base"
      build
    else
      # SGLang's own recipe, with the source taken from the build context
      # (BRANCH_TYPE=local) and without the optional sgl-nvidia-mega source.
      git -C "$checkout" archive "$commit" | tar -x -C "$context"
      echo "building SGLang at $url@$commit ($branch) from its docker/Dockerfile"
      build -f "$context/docker/Dockerfile" --target framework_final \
        --build-arg BRANCH_TYPE=local --build-arg ENABLE_SGL_NVIDIA_MEGA=0
    fi
    ;;
  vllm-gr)
    git -C "$checkout" archive "$commit" | tar -x -C "$context"
    build -f "$here/Dockerfile.vllm-gr"
    ;;
  sid-gr)
    # The dependencies the commit declares, then the engine's two directories.
    git -C "$checkout" archive "$commit" examples/sid-gr-inference \
      corelib/gr_decode_atten | tar -x -C "$context"
    echo "building SID-GR at $url@$commit ($branch)"
    build -f "$here/Dockerfile.sid-gr"
    ;;
  *)
    fail "unknown engine $engine in $image_file"
    ;;
esac
docker image inspect --format '{{.Id}}' "$name"
