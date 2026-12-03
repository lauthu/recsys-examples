# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Experiment files: solutions measured in turns, each as an arm, each in the
image its solution names."""

import copy
import dataclasses
from types import SimpleNamespace

import pytest
import run_benchmark as runner
import yaml
from bench import config as configs
from bench import engines
from bench.engines.patching import redacted
from bench.outputs import summary
from tests.test_run_benchmark import arguments, path, shipped

CONFIGS = runner.ROOT / "configs"
EXPERIMENTS = sorted((CONFIGS / "experiments").glob("*.yaml"))
MAIN_ID, PULL_ID = "sha256:" + "a" * 64, "sha256:" + "b" * 64
SHARED = {"SGLANG_ENABLE_BEAM_SHARED_CONTEXT_ATTENTION": "true"}
GRAPHS = {"SGLANG_ENABLE_BEAM_DECODE_GRAPH": "true"}


def image(branch, commit, image_id, **more):
    """An image file's content: SGLang at a commit of a branch."""
    source = {"url": "https://github.com/example/sglang", "branch": branch}
    name = f"example-sglang:{branch}-{commit[:12]}"
    source["commit"] = commit
    return {"engine": "sglang", "source": source, "name": name, "id": image_id, **more}


@pytest.fixture
def files(tmp_path):
    """configs/ with one experiment, its scenario and two solutions, each in its
    image: main's and a pull request's."""
    settings = {"page_size": 1, "disable_overlap_schedule": True}
    eager = {
        "engine": "sglang",
        "image": "images/main.yaml",
        "env": SHARED,
        "server_settings": settings,
    }
    graphs = {
        "engine": "sglang",
        "image": "images/pull.yaml",
        "env": {**SHARED, **GRAPHS},
        "server_settings": settings,
    }
    experiment = {
        "scenario": "scenarios/scenario.yaml",
        "baseline": "eager",
        "refresh_baseline": True,
        "arms": [
            {"name": "eager", "solution": "solutions/sglang.yaml"},
            {"name": "graphs", "solution": "solutions/graphs.yaml"},
        ],
    }
    root = tmp_path / "configs"
    for kind in ("experiments", "scenarios", "solutions", "images"):
        (root / kind).mkdir(parents=True)
    (root / "scenarios/scenario.yaml").write_text(path("qwen3_0_6b").read_text())
    (root / "solutions/sglang.yaml").write_text(yaml.safe_dump(eager))
    (root / "solutions/graphs.yaml").write_text(yaml.safe_dump(graphs))
    main = image("main", "c" * 40, MAIN_ID)
    pull = image("feature", "d" * 40, PULL_ID, base="images/main.yaml")
    (root / "images/main.yaml").write_text(yaml.safe_dump(main))
    (root / "images/pull.yaml").write_text(yaml.safe_dump(pull))
    return SimpleNamespace(tmp=tmp_path, root=root, experiment=experiment)


def write_experiment(files, **changes):
    value = copy.deepcopy(files.experiment)
    value.update(changes)
    file = files.root / "experiments/experiment.yaml"
    file.write_text(yaml.safe_dump(value))
    return file


def command(files, *extra):
    argv = ["--experiment", str(write_experiment(files)), "--dry-run"]
    argv += ["--model", str(arguments(files.tmp).model)]
    argv += ["--output", str(files.tmp / "out")]
    argv += ["--server-cpus", "0-9", "--client-cpus", "10", "--gpu", "0"]
    return [*argv, *extra]


def test_shipped_experiments_load_with_their_scenario_solutions_and_images():
    assert EXPERIMENTS
    for file in EXPERIMENTS:
        experiment = configs.load_experiment(file)
        scenario = configs.load_scenario(CONFIGS / experiment.scenario)
        solutions = []
        for arm in experiment.arms:
            adapter, solution = configs.load_solution(CONFIGS / arm.solution, scenario)
            assert configs.load_image(CONFIGS / solution.image).engine == adapter.name
            assert solution not in solutions, f"{file.name}: {arm.name} repeats an arm"
            solutions.append(solution)


def test_shipped_images_are_named_after_their_commit():
    files = sorted((CONFIGS / "images").glob("*.yaml"))
    assert files
    for file in files:
        found = configs.load_image(file)
        commit = found.source.commit
        assert file.stem.endswith(commit[:7]) and found.name.endswith(commit[:12])
        if found.base:  # an image on another one of the same engine
            assert configs.load_image(CONFIGS / found.base).engine == found.engine


def test_shipped_solutions_are_saved_with_every_value():
    """Saved results redact secret-looking settings; no shipped setting is one,
    so a report shows everything that defines its arm."""
    files = sorted((CONFIGS / "solutions").glob("*.yaml"))
    for file in files:
        solution = yaml.safe_load(file.read_text())
        assert redacted(solution) == solution, file.name


def test_the_sglang_solutions_share_their_server_settings():
    """Their files say so: the solutions with shared-context attention differ
    in image and environment, the two with GR paged attention in neither, and
    the ones for a large model in the share of GPU memory SGLang reserves."""
    files = sorted(
        p
        for p in (CONFIGS / "solutions").glob("sglang*.yaml")
        if "_offline" not in p.stem
    )
    assert len(files) == 11
    shared = {}  # {attention: the settings its files share}
    for file in files:
        settings = configs.load_solution(file, shipped())[1].server_settings
        large = "mem_085" in file.name
        assert settings["mem_fraction_static"] == (0.85 if large else 0.7), file.name
        attention = "gr_paged" if "gr_paged" in file.name else "shared_context"
        settings = {**settings, "mem_fraction_static": 0.7}
        assert shared.setdefault(attention, settings) == settings, file.name
    assert shared["gr_paged"]["page_size"] == 16
    assert shared["shared_context"]["page_size"] == 1


def test_fixed_width_decode_graphs_get_their_token_capacity_without_a_trie():
    """Without a catalog, SGLang's fixed-width decode graphs need the number of
    new tokens they hold. Without it the arm decodes eagerly, and the report
    would only say so."""
    for file in EXPERIMENTS:
        experiment = configs.load_experiment(file)
        scenario = configs.load_scenario(CONFIGS / experiment.scenario)
        if (
            getattr(scenario, "mode", "http") == "offline"
            or scenario.catalog is not None
        ):
            continue
        for arm in experiment.arms:
            env = configs.load_solution(CONFIGS / arm.solution, scenario)[1].env
            if "SGLANG_BEAM_DECODE_GRAPH_FIXED_WIDTH" in env:
                capacity = env.get("SGLANG_BEAM_DECODE_GRAPH_NEW_TOKEN_CAPACITY")
                assert capacity == str(scenario.workload.output_tokens), arm.name


def test_each_arm_is_one_solution(files):
    """An arm names a solution file, which says everything about what the arm
    runs: the image that holds the engine, the environment and the settings."""
    experiment = configs.load_experiment(write_experiment(files))
    eager, graphs = experiment.arms
    assert (eager.solution, graphs.solution) == (
        "solutions/sglang.yaml",
        "solutions/graphs.yaml",
    )
    _, solution = configs.load_solution(files.root / graphs.solution, shipped())
    assert solution.image == "images/pull.yaml"
    assert solution.env == {**SHARED, **GRAPHS}


def test_refreshing_the_baseline_adds_one_more_arm(files):
    experiment = configs.load_experiment(write_experiment(files))
    *listed, refresh = experiment.measured_arms
    assert [arm.name for arm in listed] == ["eager", "graphs"]
    assert refresh == dataclasses.replace(listed[0], name="eager-refresh")
    assert experiment.refresh_name == "eager-refresh"
    once = configs.load_experiment(write_experiment(files, refresh_baseline=False))
    assert once.measured_arms == list(once.arms) and once.refresh_name is None


def arm(**changes):
    return [{"name": "eager", "solution": "solutions/sglang.yaml", **changes}]


INVALID = [
    ({"baseline": "other"}, "experiment.baseline must name an arm"),
    ({"arms": []}, "at least one arm"),
    ({"arms": arm() + arm()}, "distinct names"),
    ({"arms": arm(name="a b")}, "must start with a letter or digit"),
    ({"arms": arm(name="..")}, "must start with a letter or digit"),
    ({"arms": arm(name=".")}, "must start with a letter or digit"),
    ({"arms": arm() + arm(name="eager-refresh")}, "must not end with -refresh"),
    ({"arms": [{"name": "eager"}]}, r"missing keys \['solution'\]"),
    ({"arms": arm(env={"A": "1"})}, r"unknown keys \['env'\]"),
    ({"arms": arm(expect={})}, r"unknown keys \['expect'\]"),
    ({"solution": "solutions/sglang.yaml"}, r"unknown keys \['solution'\]"),
    ({"image": "images/main.yaml"}, r"unknown keys \['image'\]"),
    ({"rounds": 3}, r"unknown keys \['rounds'\]"),
]


@pytest.mark.parametrize("changes, message", INVALID)
def test_invalid_experiments_fail_before_launch(files, changes, message):
    with pytest.raises(ValueError, match=message):
        configs.load_experiment(write_experiment(files, **changes))


def test_rounds_alternate_the_order_of_the_arms():
    assert configs.round_order(["a", "b", "c"], 1) == ["a", "b", "c"]
    assert configs.round_order(["a", "b", "c"], 2) == ["c", "b", "a"]
    assert configs.round_order(["a", "b", "c"], 3) == ["a", "b", "c"]


def fake_run(name):
    adapter = engines.get("sglang")
    solution = SimpleNamespace(server_settings={"disable_overlap_schedule": True})
    return SimpleNamespace(name=name, adapter=adapter, solution=solution)


def test_an_experiment_takes_its_arms_in_turns_and_solutions_one_after_another():
    """Every round of an experiment measures each arm once before the next
    round starts, and the profiles come last; solutions from the command line
    each run all their phases in one block."""
    scenario = dataclasses.replace(
        shipped(), runs=dataclasses.replace(shipped().runs, rounds=2)
    )
    runs = [fake_run("a"), fake_run("b")]
    turns = [(run.name, phase) for run, phase in runner.schedule(runs, scenario, True)]
    assert turns == [
        ("a", "round_1"),
        ("b", "round_1"),
        ("b", "round_2"),
        ("a", "round_2"),
        ("a", "profile"),
        ("b", "profile"),
    ]
    blocks = [
        (run.name, phase) for run, phase in runner.schedule(runs, scenario, False)
    ]
    assert blocks == [
        ("a", "round_1"),
        ("a", "round_2"),
        ("a", "profile"),
        ("b", "round_1"),
        ("b", "round_2"),
        ("b", "profile"),
    ]


@pytest.mark.parametrize("cache_name", [None, "custom-cache"])
def test_an_experiment_dry_run_lists_every_server_in_its_order(
    files, capsys, cache_name
):
    cache = files.tmp / (cache_name or ".cache")
    flags = ["--cache-dir", str(cache)] if cache_name else []
    assert runner.main(command(files, *flags)) == 0
    out = capsys.readouterr().out
    turns = [line[3:] for line in out.splitlines() if line.startswith("== ")]
    # Five rounds of eager, graphs and the baseline again, in alternating order.
    assert turns[:6] == [
        "eager round_1",
        "graphs round_1",
        "eager-refresh round_1",
        "eager-refresh round_2",
        "graphs round_2",
        "eager round_2",
    ]
    assert out.count("docker run") == 3 * (5 + 1)
    # Each arm runs in the image its solution names: the baseline's two arms in
    # main's, the other in the pull request's.
    assert out.count(MAIN_ID) == 2 * (5 + 1) and out.count(PULL_ID) == 5 + 1
    for line in out.splitlines():
        if line.startswith("docker run"):
            image = MAIN_ID if MAIN_ID in line else PULL_ID
            assert f"src={cache}/{image[7:19]},dst=/cache" in line
    assert not cache.exists()
    assert not (files.tmp / "out").exists()


def test_each_arm_runs_in_the_image_its_solution_names(files):
    args = runner.parse_args(command(files))
    experiment = configs.load_experiment(args.experiment)
    runs = runner.experiment_runs(args, experiment, shipped())
    assert [run.name for run in runs] == ["eager", "graphs", "eager-refresh"]
    assert [run.image_pin.id for run in runs] == [MAIN_ID, PULL_ID, MAIN_ID]
    assert runs[1].image_pin.base == "images/main.yaml"
    assert [run.output for run in runs] == [args.output / run.name for run in runs]
    assert "SGLANG_ENABLE_BEAM_DECODE_GRAPH" in runs[1].solution.env
    assert "SGLANG_ENABLE_BEAM_DECODE_GRAPH" not in runs[2].solution.env
    assert set(runs[0].config_sha256) == {"scenario", "solution", "image"}


def test_a_solution_and_its_image_must_hold_the_same_engine(files):
    file = files.root / "images/pull.yaml"
    file.write_text(
        yaml.safe_dump({**yaml.safe_load(file.read_text()), "engine": "sid-gr"})
    )
    with pytest.raises(
        ValueError, match="graphs.yaml configures sglang, but its image"
    ):
        runner.main(command(files))


def test_an_experiment_excludes_scenario_and_solution_options(files, capsys):
    argv = command(files) + ["--scenario", str(path("qwen3_0_6b"))]
    with pytest.raises(SystemExit):
        runner.parse_args(argv)
    assert "names its own scenario" in capsys.readouterr().err


# ---- image files ----------------------------------------------------------------
@pytest.mark.parametrize(
    "changes, message",
    [
        ({"id": "sglang:latest"}, "image id must be"),
        ({"name": "sglang"}, "image name must be a Docker repository:tag"),
        ({"engine": "other"}, "engine must be one of"),
        ({"source": None}, "source must be a mapping"),
    ],
)
def test_invalid_image_files_fail(tmp_path, changes, message):
    file = tmp_path / "image.yaml"
    file.write_text(yaml.safe_dump({**image("main", "c" * 40, MAIN_ID), **changes}))
    with pytest.raises(ValueError, match=message):
        configs.load_image(file)


def test_an_image_file_names_its_source_with_a_branch(tmp_path):
    value = image("main", "c" * 40, MAIN_ID)
    del value["source"]["branch"]
    file = tmp_path / "image.yaml"
    file.write_text(yaml.safe_dump(value))
    with pytest.raises(ValueError, match=r"missing keys \['branch'\]"):
        configs.load_image(file)


# ---- the baseline measured again, in the summary -----------------------------------
def test_a_change_is_beyond_the_noise_floor_when_larger_than_the_refreshs_interval():
    rows = [
        {"name": "eager", "change": None},
        {"name": "graphs", "change": (-0.40, -0.41, -0.39)},
        {"name": "tuned", "change": (0.004, -0.002, 0.010)},
        {"name": "noisy", "change": (0.02, -0.025, 0.049)},
        {"name": "touching", "change": (-0.02, -0.03, -0.012)},
        {"name": "slower", "change": (0.03, 0.02, 0.04)},
        {"name": "eager-refresh", "change": (0.003, -0.006, 0.012)},
    ]
    summary.mark_noise_floor(rows, "eager-refresh")
    assert [row["beyond_noise"] for row in rows] == [
        None,
        True,
        False,
        False,
        False,
        True,
        None,
    ]
    summary.mark_noise_floor(rows, None)  # no such arm: nothing to compare with
    assert [row["beyond_noise"] for row in rows] == [None] * len(rows)


def test_two_arms_cannot_run_the_same_solution(files):
    """Two arms with one configuration compare nothing, whatever their names:
    a switch dropped from one solution file would otherwise go unnoticed."""
    file = files.root / "solutions/graphs.yaml"
    file.write_text((files.root / "solutions/sglang.yaml").read_text())
    with pytest.raises(ValueError, match="arms eager and graphs run the same solution"):
        runner.main(command(files))
