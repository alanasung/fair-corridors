from fair_corridors.experiment import LEARNED, Profile, run_heuristic, run_learned
from fair_corridors.reproducibility import differences


def test_identical_results_have_no_differences():
    results = {"meta": {"seeds": [0, 1]}, "methods": {"a": {"x": [1.0, 2.0]}}}
    assert differences(results, results) == []


def test_a_single_changed_value_is_reported_with_its_path():
    first = {"methods": {"a": {"x": [1.0, 2.0]}}}
    second = {"methods": {"a": {"x": [1.0, 2.0000001]}}}
    assert differences(first, second) == ["methods.a.x[1]: 2.0 != 2.0000001"]


def test_timing_metadata_is_ignored_but_other_metadata_is_not():
    first = {"meta": {"runtime_seconds": 10.0, "workers": 8, "seeds": [0]}}
    second = {"meta": {"runtime_seconds": 99.0, "workers": 1, "seeds": [1]}}
    assert differences(first, second) == ["meta.seeds[0]: 0 != 1"]


def test_missing_keys_and_length_changes_are_differences():
    assert differences({"a": 1}, {"b": 1}) == ["a: present in only one run", "b: present in only one run"]
    assert differences({"a": [1, 2]}, {"a": [1]}) == ["a: lengths 2 and 1"]


def test_a_learned_run_repeats_exactly_for_the_same_seed():
    profile = Profile(seeds=(3,), iterations=2, eval_batches=1, output_dir="")
    method = LEARNED[1]
    runs = [run for seed in (3, 3, 4) for run in run_learned(method, seed, profile)]
    assert [run["method"] for run in runs[:2]] == ["ippo_signal", "ippo_signal_sampled"]
    for run in runs:
        run.pop("cpu_seconds"), run.pop("train_cpu_seconds")
    assert differences(runs[0:2], runs[2:4]) == []
    assert differences(runs[0:2], runs[4:6]) != []


def test_a_stochastic_baseline_repeats_exactly_for_the_same_seed():
    profile = Profile(seeds=(3,), iterations=0, eval_batches=1, output_dir="")
    runs = [run_heuristic("random_access", 3, profile)[0] for _ in range(2)]
    for run in runs:
        run.pop("cpu_seconds")
    assert differences(runs[0], runs[1]) == []
