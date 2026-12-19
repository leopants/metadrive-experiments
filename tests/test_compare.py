"""The statistics and the published per-seed results."""
import pytest

from driving.compare import compare, load_results, mcnemar


def test_mcnemar_known_values():
    assert mcnemar(0, 0) == mcnemar(5, 5) == 1
    assert mcnemar(0, 5) == pytest.approx(2 / 2**5)
    assert mcnemar(1, 9) == mcnemar(9, 1) == pytest.approx(2 * (1 + 10) / 2**10)


def test_compare_uses_only_shared_seeds():
    a = {0: "pass", 1: "pass", 2: "timeout", 3: "pass"}
    b = {0: "pass", 1: "crash_vehicle", 2: "pass", 4: "pass"}
    assert compare(a, b) == (1, 1, 1.0)


def test_published_results():
    results = load_results()
    for policy, outcomes in results.items():
        assert sorted(outcomes) in (list(range(300)), list(range(1000))), policy
    # The headline numbers of the README.
    assert list(results["dagger_v3"].values()).count("pass") == 786
    assert compare(results["dagger_v3"], results["expert"])[:2] == (87, 55)
    assert compare(results["dagger_v3"], results["expert_stochastic"])[:2] == (89, 78)
