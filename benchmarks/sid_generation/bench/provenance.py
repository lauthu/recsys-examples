# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pins and identities on the host: model files and Docker images.

Pins live in the configuration (bench.config.Model and Image). A run refuses to
start unless the checkpoint and the image of every solution match them
(`--allow-dirty` runs another build of an image and the report says so). The
result is a manifest that the report prints.
"""

import dataclasses
import hashlib
import json
import subprocess

from bench.common import fail

# Files that define a checkpoint's numerics; tokenizer files are not read.
MODEL_SUFFIXES = (".safetensors", ".safetensors.index.json")
REVISION_LABEL = "org.opencontainers.image.revision"  # the source commit
IMAGE_LABELS = (
    "org.opencontainers.image.source",
    REVISION_LABEL,
    "org.opencontainers.image.ref.name",
)


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 24), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_model(directory, pin):
    """Hash the checkpoint files and compare them with the pin."""
    found = {
        p.name: sha256_file(p)
        for p in sorted(directory.iterdir())
        if p.name == "config.json" or p.name.endswith(MODEL_SUFFIXES)
    }
    if set(found) != set(pin.sha256):
        extra, missing = set(found) - set(pin.sha256), set(pin.sha256) - set(found)
        fail(
            f"{directory} files differ from the pin: extra {sorted(extra)}, missing {sorted(missing)}"
        )
    wrong = sorted(name for name in found if found[name] != pin.sha256[name])
    if wrong:
        fail(f"{directory}: SHA-256 differs from model.sha256 for {wrong}")
    return {"id": pin.id, "revision": pin.revision, "sha256": found}


def image_info(image):
    """Identity of a local image, given by name or ID: ID, tags, repository
    digests and build labels; None if there is no such local image."""
    done = subprocess.run(
        ["docker", "image", "inspect", image], capture_output=True, text=True
    )
    if done.returncode:
        return None
    info = json.loads(done.stdout)[0]
    labels = info.get("Config", {}).get("Labels") or {}
    return {
        "id": info["Id"],
        "tags": info.get("RepoTags") or [],
        "repo_digests": info.get("RepoDigests") or [],
        "labels": {key: labels[key] for key in IMAGE_LABELS if key in labels},
    }


def verify_image(pin, allow_other=False):
    """Find the local image a solution runs in and check it against its image
    file (bench.config.Image); return its manifest entry.

    - The local image with the pinned ID runs, whatever it is named locally.
    - Without one, the local image named `pin.name` is another build, such as a
      rebuild from the same source. It runs only with allow_other, and the
      entry then says the pin was not enforced.
    - Either must be labeled as built from the commit the image file names;
      images/build.sh sets that label.
    The runner never pulls or builds an image.
    """
    info = image_info(pin.id)
    if info is None and allow_other:
        info = image_info(pin.name)
    if info is None:
        fail(
            f"no local Docker image with the pinned ID {pin.id}: pull {pin.name} "
            "from the registry that keeps it, or build it (images/build.sh) and "
            "run that build with --allow-dirty"
        )
    built_from = info["labels"].get(REVISION_LABEL)
    if built_from != pin.source.commit:
        fail(
            f"image {pin.name} is labeled as built from commit {built_from}; its "
            f"image file names {pin.source.commit}"
        )
    return {
        **info,
        "name": pin.name,
        "pin": pin.id,
        "source": dataclasses.asdict(pin.source),
        "base": pin.base,
        "enforced": info["id"] == pin.id,
    }
