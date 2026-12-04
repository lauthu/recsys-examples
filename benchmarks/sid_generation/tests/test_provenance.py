# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import dataclasses
import hashlib

import pytest
from bench import provenance
from bench.config import Image, Model, Source

COMMIT = "a" * 40
PIN = Source(url="https://github.com/example/engine", commit=COMMIT, branch="main")
IMAGE = Image(
    engine="sglang",
    source=PIN,
    name="example-engine:main-aaaaaaaaaaaa",
    id="sha256:" + "1" * 64,
)
REBUILT = "sha256:" + "2" * 64  # another build of IMAGE


@pytest.mark.parametrize(
    "url, commit, branch",
    [
        (PIN.url, "df191d6", "main"),  # abbreviated
        (PIN.url, "A" * 40, "main"),
        ("git@github.com:x/y.git", COMMIT, "main"),
        (PIN.url, COMMIT, ""),
    ],
)
def test_pin_shapes(url, commit, branch):
    with pytest.raises(ValueError):
        Source(url=url, commit=commit, branch=branch)


def local_images(monkeypatch, images):
    """The local Docker images: {name or ID: (ID, the commit its label names)}."""

    def image_info(reference):
        if reference not in images:
            return None
        image_id, commit = images[reference]
        labels = {provenance.REVISION_LABEL: commit}
        return {"id": image_id, "tags": [], "repo_digests": [], "labels": labels}

    monkeypatch.setattr(provenance, "image_info", image_info)


def test_the_image_with_the_pinned_id_runs(monkeypatch):
    local_images(monkeypatch, {IMAGE.id: (IMAGE.id, COMMIT)})
    entry = provenance.verify_image(IMAGE)
    assert entry["enforced"] and entry["id"] == IMAGE.id
    assert entry["source"]["commit"] == COMMIT and entry["name"] == IMAGE.name


def test_without_the_pinned_image_the_run_says_what_to_pull(monkeypatch):
    local_images(monkeypatch, {})
    with pytest.raises(ValueError, match=f"pull {IMAGE.name}"):
        provenance.verify_image(IMAGE)


def test_another_build_of_the_image_runs_only_when_allowed(monkeypatch):
    local_images(monkeypatch, {IMAGE.name: (REBUILT, COMMIT)})
    with pytest.raises(ValueError, match="no local Docker image with the pinned ID"):
        provenance.verify_image(IMAGE)
    entry = provenance.verify_image(IMAGE, allow_other=True)
    assert not entry["enforced"]
    assert entry["id"] == REBUILT and entry["pin"] == IMAGE.id


def test_an_image_labeled_with_another_commit_is_refused(monkeypatch):
    local_images(monkeypatch, {IMAGE.id: (IMAGE.id, "b" * 40)})
    with pytest.raises(ValueError, match="labeled as built from commit bbbb"):
        provenance.verify_image(IMAGE)


def checkpoint(tmp_path):
    model = tmp_path / "model"
    model.mkdir()
    files = {"config.json": b"{}", "model.safetensors": b"weights"}
    for name, data in files.items():
        (model / name).write_bytes(data)
    for other in ("tokenizer.json", "generation_config.json", "tokenizer_config.json"):
        (model / other).write_text("not part of the pin")
    pin = Model(
        id="Org/Model",
        revision=COMMIT,
        sha256={k: hashlib.sha256(v).hexdigest() for k, v in files.items()},
        dtype="bfloat16",
    )
    return model, pin


def test_checkpoint_matching_its_pin_is_accepted(tmp_path):
    model, pin = checkpoint(tmp_path)
    assert provenance.verify_model(model, pin)["sha256"] == pin.sha256


def test_changed_weights_are_refused(tmp_path):
    model, pin = checkpoint(tmp_path)
    (model / "model.safetensors").write_bytes(b"other")
    with pytest.raises(
        ValueError, match=r"differs from model.sha256 for \['model.safetensors'\]"
    ):
        provenance.verify_model(model, pin)


def test_extra_or_missing_weight_files_are_refused(tmp_path):
    model, pin = checkpoint(tmp_path)
    (model / "model-2.safetensors").write_bytes(b"x")
    with pytest.raises(ValueError, match="extra"):
        provenance.verify_model(model, pin)
    (model / "model-2.safetensors").unlink()
    (model / "model.safetensors").unlink()
    with pytest.raises(ValueError, match="missing"):
        provenance.verify_model(model, pin)


@pytest.mark.parametrize(
    "change",
    [
        {"revision": "main"},
        {"sha256": {"model.safetensors": "0" * 64}},
        {"sha256": {"config.json": "abc"}},
    ],
)
def test_model_pins_must_be_complete(tmp_path, change):
    _, pin = checkpoint(tmp_path)
    with pytest.raises(ValueError):
        dataclasses.replace(pin, **change)
