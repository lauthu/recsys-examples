# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Declared patches: how the launchers (sglang.py, sid_gr_server.py) change an
engine's server.

Each launcher lists every method it patches in patches(), so the full
difference from the engine's native server is in one place. Every hook follows
the same rules:

- it calls the original with the same arguments and returns its result unchanged;
- it only counts calls, reads state, or pushes NVTX ranges;
- it never synchronizes the GPU.

apply() installs the entries for this run kind. A missing target stops the
server, so a new engine revision cannot silently skip a patch. The exception
is a patch marked `optional`: it marks code that only some commits of the
engine have, and is skipped where the target's module does not exist. Each
applied and each skipped patch is printed to the server log.

configuration() builds the GET /pilot/config snapshot that both launchers serve:
the server's own settings and its environment, made JSON-safe, with the text
values of secret-looking names redacted. The saved results apply the same
rule to the solution's settings (bench/outputs/results.py).
"""

import functools
import importlib
import importlib.util
import sys
import types
from typing import Callable, NamedTuple

# A name is secret if its last word (split at "_", "-" and ".") is one of these:
# HF_TOKEN and admin_api_key name a secret, NEW_TOKEN_CAPACITY names a capacity.
SECRET_WORDS = frozenset({"TOKEN", "SECRET", "PASSWORD", "KEY"})
REDACTED = "redacted"  # what replaces the text value of a secret name


class Patch(NamedTuple):
    target: str  # "package.module:Owner.method" or "package.module:function"
    hook: Callable  # hook(original) -> replacement
    adds: str  # what the patch adds, for readers and the server log
    profile_only: bool = False  # only in the profiled process (BENCH_PROFILE=1)
    # The target's module exists only at some commits of the engine: skip the
    # patch where it does not. A module that exists without the target still
    # stops the server.
    optional: bool = False


def wrap(owner, name, hook, target):
    original = getattr(owner, name, None)
    if not callable(original):
        raise RuntimeError(f"unsupported engine revision: {target} is missing")
    setattr(owner, name, functools.wraps(original)(hook(original)))


def resolve(target):
    """("package.module:Owner.method") -> (Owner, "method")."""
    module, _, attribute = target.partition(":")
    owner = importlib.import_module(module)
    *parents, name = attribute.split(".")
    for parent in parents:
        owner = getattr(owner, parent)
    return owner, name


def selected(patches, profile):
    """The patches of a run: all of them when profiling, else the always-on ones."""
    return [patch for patch in patches if profile or not patch.profile_only]


def has_module(target):
    """Whether the module of a patch target exists in this engine."""
    module = target.partition(":")[0]
    if module in sys.modules:
        return True
    try:
        return importlib.util.find_spec(module) is not None
    except ModuleNotFoundError:  # a parent is missing or is not a package
        return False


def apply(patches, profile):
    """Install the selected patches and return the installed ones."""
    installed = []
    for patch in selected(patches, profile):
        kind = "profile" if patch.profile_only else "always"
        if patch.optional and not has_module(patch.target):
            print(
                f"[bench] skipped {patch.target} ({kind}): this engine has no "
                "such module",
                flush=True,
            )
            continue
        wrap(*resolve(patch.target), patch.hook, patch.target)
        print(f"[bench] patched {patch.target} ({kind}): {patch.adds}", flush=True)
        installed.append(patch)
    return installed


def plain(value, depth=0):
    """JSON-safe copy of a configuration value: scalars, lists, mappings and the
    public attributes of objects; anything else, or anything nested deeper, as text."""
    if getattr(type(value), "_member_map_", None) is not None:  # an Enum member
        return plain(value.value, depth)
    if value is None or isinstance(value, bool):
        return value
    for kind in (int, str):  # exact types, not subclasses
        if isinstance(value, kind):
            return kind(value)
    if isinstance(value, float):
        return value if abs(value) < float("inf") else str(value)  # NaN, inf: text
    nested = depth < 4 and not isinstance(value, (type, types.ModuleType))
    if nested and callable(getattr(value, "items", None)):
        return {str(k): plain(v, depth + 1) for k, v in value.items()}
    if nested and isinstance(value, (list, tuple, set, frozenset)):
        items = sorted(value, key=str) if isinstance(value, (set, frozenset)) else value
        return [plain(item, depth + 1) for item in items]
    if nested and hasattr(value, "__dict__") and not callable(value):
        return {
            k: plain(v, depth + 1)
            for k, v in vars(value).items()
            if not k.startswith("_")
        }
    return str(value)


def secret(name):
    words = str(name).upper().replace("-", "_").replace(".", "_").split("_")
    return words[-1] in SECRET_WORDS


def redacted(value):
    """The value, with the text values of secret names replaced at any depth of
    its mappings and lists. Only text can be a secret: numbers such as
    bos_token_id or num_key_value_heads stay."""
    if isinstance(value, dict):
        return {
            key: (
                REDACTED
                if secret(key) and isinstance(item, str) and item
                else redacted(item)
            )
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [redacted(item) for item in value]
    return value


def configuration(settings, source, environment):
    """GET /pilot/config: the server's settings, named by where they come from, and
    its environment."""
    return {
        "source": source,
        "settings": redacted(plain(settings)),
        "environment": redacted(dict(sorted(environment.items()))),
    }
