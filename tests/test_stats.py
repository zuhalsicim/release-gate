# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

import math
import time

import pytest

from release_gate import stats
from release_gate.stats import (
    most_even_split_below,
    paired_loss_interval,
    paired_noninferiority,
    sign_test,
    smallest_detectable_net_loss,
    wilson_interval,
)


def two_significant_digits(value: float) -> float:
    return float(f"{value:.2g}")


class TestSignTest:
    def test_59_lost_26_gained_gives_p_00045(self) -> None:
        assert two_significant_digits(sign_test(59, 26)) == 0.00045

    def test_is_symmetric(self) -> None:
        assert sign_test(59, 26) == sign_test(26, 59)

    def test_equal_counts_give_one(self) -> None:
        assert sign_test(6, 6) == 1.0
        assert sign_test(17, 17) == 1.0

    def test_no_differing_questions_gives_one(self) -> None:
        assert sign_test(0, 0) == 1.0

    def test_small_case_by_hand(self) -> None:
        # 5 to 0: two of the 32 outcomes of five tosses are this extreme.
        assert sign_test(5, 0) == pytest.approx(2 / 32)
        # 6 to 5 of q8_0 in the benchmark.
        assert sign_test(6, 5) == 1.0

    def test_benchmark_values(self) -> None:
        assert round(sign_test(14, 20), 3) == 0.392

    def test_large_counts_stay_finite(self) -> None:
        p = sign_test(600, 400)
        assert 0 < p < 1e-9
        assert math.isfinite(p)

    def test_negative_counts_are_refused(self) -> None:
        with pytest.raises(ValueError):
            sign_test(-1, 3)


class TestMostEvenSplitBelow:
    @pytest.mark.parametrize(
        ("differing", "expected"),
        [(14, (12, 2)), (11, (10, 1)), (34, (24, 10)), (85, (53, 32)), (6, (6, 0))],
    )
    def test_known_splits(self, differing: int, expected: tuple[int, int]) -> None:
        assert most_even_split_below(differing) == expected

    def test_the_answer_is_the_border(self) -> None:
        for differing in range(6, 120):
            split = most_even_split_below(differing)
            assert split is not None
            larger, smaller = split
            assert sign_test(larger, smaller) < 0.05
            if smaller + 1 <= differing - smaller - 1:
                assert sign_test(larger - 1, smaller + 1) >= 0.05

    @pytest.mark.parametrize("differing", [0, 1, 2, 3, 4, 5])
    def test_too_few_questions_give_none(self, differing: int) -> None:
        assert most_even_split_below(differing) is None

    def test_stricter_level_needs_a_clearer_split(self) -> None:
        assert most_even_split_below(85, 0.01) == (55, 30)
        assert sign_test(55, 30) < 0.01 <= sign_test(54, 31)
        assert most_even_split_below(85, 0.05) == (53, 32)

    @pytest.mark.parametrize("level", [0.0, 1.0, -0.1, 1.5])
    def test_level_outside_zero_to_one_is_refused(self, level: float) -> None:
        with pytest.raises(ValueError):
            most_even_split_below(10, level)

    def test_negative_count_is_refused(self) -> None:
        with pytest.raises(ValueError):
            most_even_split_below(-1)

    def test_matches_linear_scan_across_small_counts(self) -> None:
        for level in (0.01, 0.05, 0.25):
            for differing in range(31):
                expected: tuple[int, int] | None = None
                for smaller in range(differing // 2 + 1):
                    if sign_test(differing - smaller, smaller) >= level:
                        break
                    expected = (differing - smaller, smaller)
                assert most_even_split_below(differing, level) == expected

    def test_large_differing_count_stays_fast_and_exact(self) -> None:
        start = time.perf_counter()
        split = most_even_split_below(2000)
        elapsed = time.perf_counter() - start
        assert split == (1045, 955)
        assert sign_test(1045, 955) < 0.05 <= sign_test(1044, 956)
        assert elapsed < 0.05


class TestSmallestDetectableNetLoss:
    def test_benchmark_values(self) -> None:
        # The README of the benchmark: 9 questions for q8_0, 14 for q5_k_m, 21 for q4_k_m.
        assert smallest_detectable_net_loss(11) == 9
        assert smallest_detectable_net_loss(34) == 14
        assert smallest_detectable_net_loss(85) == 21

    def test_none_when_nothing_can_be_seen(self) -> None:
        assert smallest_detectable_net_loss(0) is None


class TestWilsonInterval:
    def test_benchmark_value(self) -> None:
        low, high = wilson_interval(647, 1034)
        assert round(low, 3) == 0.596
        assert round(high, 3) == 0.655

    def test_stays_inside_zero_and_one(self) -> None:
        assert wilson_interval(0, 10)[0] == 0.0
        assert wilson_interval(10, 10)[1] == 1.0

    @pytest.mark.parametrize(("successes", "trials"), [(1, 0), (-1, 5), (6, 5)])
    def test_impossible_counts_are_refused(self, successes: int, trials: int) -> None:
        with pytest.raises(ValueError):
            wilson_interval(successes, trials)


class TestPairedLossInterval:
    def test_swapping_lost_and_gained_negates_bounds(self) -> None:
        low, high = paired_loss_interval(59, 26, 1034)
        rev_low, rev_high = paired_loss_interval(26, 59, 1034)
        assert low == pytest.approx(-rev_high, abs=1e-9)
        assert high == pytest.approx(-rev_low, abs=1e-9)

    def test_small_zero_difference_sample_stays_wide(self) -> None:
        low, high = paired_loss_interval(0, 0, 5)
        assert low == pytest.approx(-high, abs=1e-9)
        assert high > 40.0

    def test_large_zero_difference_sample_narrows_below_one_point(self) -> None:
        _, high = paired_loss_interval(0, 0, 500)
        assert 0.5 < high < 1.0

    @pytest.mark.parametrize(("lost", "gained", "total"), [(0, 0, 0), (-1, 0, 10), (6, 5, 10)])
    def test_invalid_counts_are_refused(self, lost: int, gained: int, total: int) -> None:
        with pytest.raises(ValueError):
            paired_loss_interval(lost, gained, total)

    @pytest.mark.parametrize("level", [0.0, 1.0, -0.2, 1.2])
    def test_invalid_level_is_refused(self, level: float) -> None:
        with pytest.raises(ValueError):
            paired_loss_interval(1, 1, 10, level)


class TestPairedNonInferiority:
    def test_eight_losses_at_a_zero_margin_match_the_binomial_tail(self) -> None:
        # Every pair differs, and every one is a loss. On the boundary of no loss
        # the discordant rate that makes the upper tail largest is 1, so the tail is (1/2)^8.
        result = paired_noninferiority(8, 0, 8, 0.0)
        assert result.decision == "inferior"
        assert result.inferior_p == pytest.approx(1 / 256 + 0.001, abs=1e-6)
        assert result.non_inferior_p == pytest.approx(1.0)

    def test_eight_gains_at_a_zero_margin_are_non_inferior(self) -> None:
        result = paired_noninferiority(0, 8, 8, 0.0)
        assert result.decision == "non-inferior"
        assert result.non_inferior_p == pytest.approx(1 / 256 + 0.001, abs=1e-6)
        assert result.inferior_p == pytest.approx(1.0)

    def test_five_ties_cannot_rule_out_one_point(self) -> None:
        assert paired_noninferiority(0, 0, 5, 1.0).decision == "inconclusive"

    def test_no_disagreements_under_a_wide_margin_stop_at_the_gamma_floor(self) -> None:
        result = paired_noninferiority(0, 0, 30, 50.0)
        assert result.decision == "non-inferior"
        assert result.non_inferior_p == pytest.approx(0.001)
        assert result.inferior_p == pytest.approx(1.0)

    def test_a_stricter_level_lowers_the_gamma_floor(self) -> None:
        result = paired_noninferiority(0, 0, 30, 50.0, 0.001)
        assert result.decision == "non-inferior"
        assert result.non_inferior_p == pytest.approx(0.0005)

    @pytest.mark.parametrize(
        ("lost", "gained", "decision"),
        [(6, 5, "non-inferior"), (14, 20, "non-inferior"), (59, 26, "inferior")],
    )
    def test_published_counts_from_the_committed_benchmark(self, lost: int, gained: int, decision: str) -> None:
        assert paired_noninferiority(lost, gained, 1034, 1.0).decision == decision

    def test_large_counts_converge_without_crashing(self) -> None:
        balanced = paired_noninferiority(50000, 50000, 200000, 1.0)
        assert balanced.decision == "non-inferior"
        assert balanced.non_inferior_p < 0.05
        assert balanced.inferior_p == pytest.approx(1.0)

        skewed = paired_noninferiority(75000, 0, 150000, 1.0)
        assert skewed.decision == "inferior"
        assert skewed.inferior_p < 0.05
        assert skewed.non_inferior_p == pytest.approx(1.0)

        all_gains = paired_noninferiority(0, 75000, 150000, 1.0)
        assert all_gains.decision == "non-inferior"
        assert all_gains.non_inferior_p < 0.05
        assert all_gains.inferior_p == pytest.approx(1.0)

    def test_zero_margin_with_no_disagreements_is_inconclusive(self) -> None:
        result = paired_noninferiority(0, 0, 10, 0.0)
        assert result.decision == "inconclusive"
        assert result.non_inferior_p == pytest.approx(1.0)
        assert result.inferior_p == pytest.approx(1.0)

    def test_medium_counts_match_exact_tails(self) -> None:
        inconclusive = paired_noninferiority(500, 500, 2000, 1.0)
        assert inconclusive.decision == "inconclusive"
        assert inconclusive.non_inferior_p == pytest.approx(0.2768854077416835, abs=1e-9)
        assert inconclusive.inferior_p == pytest.approx(0.7507675058642614, abs=1e-9)

        non_inferior = paired_noninferiority(5000, 5000, 20000, 1.0)
        assert non_inferior.decision == "non-inferior"
        assert non_inferior.non_inferior_p == pytest.approx(0.025287802973223462, abs=1e-9)
        assert non_inferior.inferior_p == pytest.approx(0.9797688181120707, abs=1e-9)

    def test_non_convergence_is_raised(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(stats, "_BETA_MAX_ITERATIONS", 1)
        paired_noninferiority.cache_clear()
        try:
            with pytest.raises(stats._BetaConvergenceError, match="did not converge"):
                paired_noninferiority(50, 50, 200, 1.0)
        finally:
            paired_noninferiority.cache_clear()

    @pytest.mark.parametrize(
        ("lost", "gained", "total", "margin", "level"),
        [
            (-1, 0, 10, 1.0, 0.05),
            (6, 5, 10, 1.0, 0.05),
            (0, 0, 0, 1.0, 0.05),
            (0, 0, 10, -1.0, 0.05),
            (0, 0, 10, 101.0, 0.05),
            (0, 0, 10, 1.0, 0.0),
            (0, 0, 10, 1.0, 1.0),
        ],
    )
    def test_invalid_inputs_are_refused(self, lost: int, gained: int, total: int, margin: float, level: float) -> None:
        with pytest.raises(ValueError):
            paired_noninferiority(lost, gained, total, margin, level)
