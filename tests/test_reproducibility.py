from fair_corridors.experiment import Method, Profile, run_learned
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
    profile = Profile(seeds=(3,), iterations=2, eval_batches=1, fairness_weights=(), output_dir="")
    method = Method("fair_w1", signal=True, fairness_weight=1.0)
    first = run_learned(method, 3, profile)
    second = run_learned(method, 3, profile)
    first.pop("cpu_seconds"), second.pop("cpu_seconds")
    assert differences(first, second) == []
    other_seed = run_learned(method, 4, profile)
    other_seed.pop("cpu_seconds")
    assert differences(first, other_seed) != []
