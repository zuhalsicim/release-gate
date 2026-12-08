# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

"""Statistics for comparing two model versions on the same questions.

All functions are exact and use only the standard library. The non-inferiority
decision is reported beside a comparison with an allowance. It does not replace
that comparison, and it is not a regulatory non-inferiority claim.
"""

import math
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
from statistics import NormalDist
from typing import Literal


def wilson_interval(successes: int, trials: int, z: float = 1.96) -> tuple[float, float]:
    """Return the Wilson score interval for the share `successes / trials`.

    With z = 1.96 this is the 95 % interval. It stays inside 0 to 1 and keeps
    a sensible width when the share is 0 or 1.
    """
    if trials <= 0 or not 0 <= successes <= trials:
        raise ValueError(f"cannot compute an interval for {successes} out of {trials}")
    share = successes / trials
    denominator = 1 + z * z / trials
    centre = (share + z * z / (2 * trials)) / denominator
    half_width = z * math.sqrt(share * (1 - share) / trials + z * z / (4 * trials * trials)) / denominator
    return max(0.0, centre - half_width), min(1.0, centre + half_width)


def sign_test(lost: int, gained: int) -> float:
    """Return the p-value of the exact two-sided sign test.

    Only questions where the two versions differ count: `lost` went from right
    to wrong, `gained` from wrong to right. If both versions were equally good,
    each of these questions would be a fair coin toss. The p-value is the
    chance that fair tosses split at least as unevenly. For right-or-wrong
    answers this equals the exact McNemar test.
    """
    if lost < 0 or gained < 0:
        raise ValueError(f"cannot test {lost} lost and {gained} gained questions")
    tosses = lost + gained
    if tosses == 0:
        return 1.0
    smaller = min(lost, gained)
    term = 1
    one_side = 1
    for heads in range(1, smaller + 1):
        term = term * (tosses - heads + 1) // heads
        one_side += term
    # Python divides big integers exactly and rounds once, so this stays accurate for large counts.
    return min(1.0, 2 * one_side / (1 << tosses))


def most_even_split_below(differing: int, level: float = 0.05) -> tuple[int, int] | None:
    """Return the most even split (larger, smaller) of `differing` questions with a p-value below `level`.

    It says how clear a difference must be before the sign test can see it:
    for 14 differing questions the answer is (12, 2), because 12 to 2 is below
    0.05 and 11 to 3 is not. If no split is below the level, return None.

    The sign test's p-value is non-decreasing as the split gets more even, so
    binary search over `smaller` finds the exact boundary in O(log n) calls.
    """
    if differing < 0:
        raise ValueError(f"cannot split {differing} questions")
    if not 0 < level < 1:
        raise ValueError(f"the significance level must be between 0 and 1, not {level}")
    if sign_test(differing, 0) >= level:
        return None
    low = 0
    high = differing // 2
    while low < high:
        mid = (low + high + 1) // 2
        if sign_test(differing - mid, mid) < level:
            low = mid
        else:
            high = mid - 1
    return (differing - low, low)


def smallest_detectable_net_loss(differing: int, level: float = 0.05) -> int | None:
    """Return the smallest net loss (lost minus gained) the sign test would call significant.

    The number of differing questions is taken as observed. None means that
    no split of this many questions can reach the level.
    """
    split = most_even_split_below(differing, level)
    if split is None:
        return None
    return split[0] - split[1]


ZERO_TOL = 1e-15


def _tango_score(delta: float, lost: int, gained: int, total: int) -> float:
    """Tango's (1998) score statistic for H0: p_lost - p_gained = delta on paired binary outcomes."""
    a = 2.0 * total
    b = 2.0 * total * delta - (lost + gained) - (lost - gained) * delta
    c = -gained * delta * (1.0 - delta)
    disc = max(0.0, b * b - 4.0 * a * c)
    q_hat = (-b + math.sqrt(disc)) / (2.0 * a)
    q_hat = min(max(q_hat, 0.0, -delta), (1.0 - delta) / 2.0)
    variance = (2.0 * q_hat + delta - delta * delta) / total
    diff = (lost - gained) / total - delta
    if variance <= 0.0:
        return 0.0 if abs(diff) < ZERO_TOL else math.copysign(math.inf, diff)
    return diff / math.sqrt(variance)


def paired_loss_interval(lost: int, gained: int, total: int, level: float = 0.05) -> tuple[float, float]:
    """Return Tango's (1 - level) score confidence interval for net accuracy loss, in percentage points.

    Positive bounds mean the candidate loses accuracy against the baseline; negative bounds mean a gain.
    Unlike raw differing counts, this interval stays wide on small samples even when zero answers differ.
    """
    if total <= 0 or lost < 0 or gained < 0 or lost + gained > total:
        raise ValueError(f"invalid paired counts: lost={lost}, gained={gained}, total={total}")
    if not 0 < level < 1:
        raise ValueError(f"the significance level must be between 0 and 1, not {level}")
    z = NormalDist().inv_cdf(1.0 - level / 2.0)

    def solve(target: float) -> float:
        lo, hi = -1.0 + 1e-12, 1.0 - 1e-12
        if _tango_score(lo, lost, gained, total) < target:
            return -1.0
        if _tango_score(hi, lost, gained, total) > target:
            return 1.0
        for _ in range(64):
            mid = 0.5 * (lo + hi)
            if _tango_score(mid, lost, gained, total) > target:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)

    return 100.0 * solve(z), 100.0 * solve(-z)


# Binomial tails for the exact non-inferiority decision. Probabilities use the
# regularized incomplete beta function. The nuisance maximum is a grid plus
# golden-section refinement, so a reported p-value is the largest value found.
_BETA_FPMIN = 1e-300
_BETA_EPS = 3e-14
_BETA_MAX_ITERATIONS = 10_000
_LOG_FLOOR = -700.0
_PMF_UNDERFLOW = 1e-306
_HALF = 0.5
_GRID_POINTS = 65
_GOLDEN_ITERATIONS = 30
_WINDOW_SDS = 8.5
_WINDOW_PAD = 8.0
_FULL_SUPPORT_LIMIT = 64
_NUISANCE_GAMMA_CAP = 0.001
_ROOT_ITERATIONS = 64
_OMITTED_MASS_LIMIT = 1e-9
_PSI_TOLERANCE = 1e-10
_MAX_MARGIN_POINTS = 100.0

NonInferiorityDecision = Literal["non-inferior", "inferior", "inconclusive"]


class _BetaConvergenceError(ValueError):
    """Raised when the incomplete beta continued fraction does not converge."""


@dataclass(frozen=True)
class NonInferiority:
    """Additional decision. It does not replace ship, hold or cannot tell."""

    decision: NonInferiorityDecision
    non_inferior_p: float
    inferior_p: float
    margin_points: float
    level: float


def _nonzero(value: float) -> float:
    return _BETA_FPMIN if -_BETA_FPMIN < value < _BETA_FPMIN else value


def _betacf(a: float, b: float, x: float) -> float:
    """Continued fraction for the incomplete beta function."""
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 / _nonzero(1.0 - qab * x / qap)
    h = d
    for m in range(1, _BETA_MAX_ITERATIONS + 1):
        doubled = 2 * m
        first = m * (b - m) * x / ((qam + doubled) * (a + doubled))
        d = 1.0 / _nonzero(1.0 + first * d)
        c = _nonzero(1.0 + first / c)
        h *= d * c
        second = -(a + m) * (qab + m) * x / ((a + doubled) * (qap + doubled))
        d = 1.0 / _nonzero(1.0 + second * d)
        c = _nonzero(1.0 + second / c)
        factor = d * c
        h *= factor
        if -_BETA_EPS < factor - 1.0 < _BETA_EPS:
            return h
    raise _BetaConvergenceError("the incomplete beta continued fraction did not converge")


def _regularized_incomplete_beta(a: float, b: float, x: float) -> float:
    """Return I_x(a, b), the regularized incomplete beta function."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    log_prefix = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1.0 - x)
    use_direct = x < (a + 1.0) / (a + b + 2.0)
    if log_prefix < _LOG_FLOOR:
        return 0.0 if use_direct else 1.0
    prefix = math.exp(log_prefix)
    if use_direct:
        return prefix * _betacf(a, b, x) / a
    return 1.0 - prefix * _betacf(b, a, 1.0 - x) / b


def _binom_cdf(successes_at_most: int, trials: int, probability: float) -> float:
    """Return P(X <= successes_at_most) for X ~ Binomial(trials, probability)."""
    if successes_at_most < 0:
        return 0.0
    if successes_at_most >= trials:
        return 1.0
    if probability <= 0.0:
        return 1.0
    if probability >= 1.0:
        return 0.0
    # P(X <= k) = I_{1-p}(n - k, k + 1).
    probability_at_most = _regularized_incomplete_beta(
        trials - successes_at_most, successes_at_most + 1, 1.0 - probability
    )
    return min(1.0, max(0.0, probability_at_most))


def _binom_p_for_cdf(successes_at_most: int, trials: int, target: float) -> float:
    """Return p such that the binomial CDF at `successes_at_most` equals `target`."""
    low = 0.0
    high = 1.0
    for _ in range(_ROOT_ITERATIONS):
        mid = _HALF * (low + high)
        if mid in (low, high):
            break
        if _binom_cdf(successes_at_most, trials, mid) > target:
            low = mid
        else:
            high = mid
    return _HALF * (low + high)


def _clopper_pearson(successes: int, trials: int, gamma: float) -> tuple[float, float]:
    """Return the Clopper-Pearson interval for a binomial proportion, confidence 1 - gamma."""
    tail = gamma / 2.0
    if successes == 0:
        lower = 0.0
    elif successes == trials:
        lower = tail ** (1.0 / trials)
    else:
        lower = _binom_p_for_cdf(successes - 1, trials, 1.0 - tail)
    if successes == trials:
        upper = 1.0
    elif successes == 0:
        upper = 1.0 - tail ** (1.0 / trials)
    else:
        upper = _binom_p_for_cdf(successes, trials, tail)
    return lower, upper


def _conditional_tails(discordant: int, net_loss: int, loss_probability: float) -> tuple[float, float]:
    """P(net loss <= observed) and P(net loss >= observed), given the discordant count.

    A discordant pair is a loss with probability `loss_probability`. Net loss is
    lost minus gained, which is `2 * lost - discordant`.
    """
    lower = _binom_cdf((discordant + net_loss) // 2, discordant, loss_probability)
    upper = 1.0 - _binom_cdf((discordant + net_loss + 1) // 2 - 1, discordant, loss_probability)
    return lower, upper


def _log_binom_pmf(trials: int, successes: int, probability: float) -> float:
    log_success = 0.0 if successes == 0 else successes * math.log(probability)
    failures = trials - successes
    log_failure = 0.0 if failures == 0 else failures * math.log(1.0 - probability)
    return math.lgamma(trials + 1) - math.lgamma(successes + 1) - math.lgamma(failures + 1) + log_success + log_failure


def _window_bounds(total: int, psi: float, full: bool) -> tuple[int, int]:
    if full:
        return 0, total
    mean = total * psi
    deviation = math.sqrt(total * psi * (1.0 - psi))
    radius = math.ceil(_WINDOW_SDS * deviation + _WINDOW_PAD)
    return max(0, math.floor(mean - radius)), min(total, math.ceil(mean + radius))


def _discordant_weights(total: int, low: int, high: int, psi: float) -> tuple[list[float], float]:
    """Return Binomial(total, psi) probabilities on [low, high] and the exact omitted mass."""
    omitted = _binom_cdf(low - 1, total, psi) + (1.0 - _binom_cdf(high, total, psi))
    raw = [0.0] * (high - low + 1)
    mode = min(high, max(low, int((total + 1) * psi)))
    raw[mode - low] = 1.0
    odds = psi / (1.0 - psi)
    inv_odds = (1.0 - psi) / psi
    current = 1.0
    for discordant in range(mode + 1, high + 1):
        current *= (total - discordant + 1) / discordant * odds
        raw[discordant - low] = current
    current = 1.0
    for discordant in range(mode - 1, low - 1, -1):
        current *= (discordant + 1) / (total - discordant) * inv_odds
        raw[discordant - low] = current
    scale = max(0.0, 1.0 - omitted) / math.fsum(raw)
    return [weight * scale for weight in raw], omitted


class _BinomPmfCursor:
    """Step Binomial(d, q) point probabilities by one trial at a time."""

    __slots__ = ("_d", "_inv_one_minus_q", "_inv_q", "_k", "_log_pmf", "_one_minus_q", "_pmf", "_q", "_valid")

    def __init__(self, probability: float) -> None:
        self._q = probability
        self._one_minus_q = 1.0 - probability
        self._inv_q = 1.0 / probability
        self._inv_one_minus_q = 1.0 / self._one_minus_q
        self._d = 0
        self._k = 0
        self._pmf = 0.0
        self._log_pmf = -math.inf
        self._valid = False

    def at(self, trials: int, successes: int) -> float:
        if successes < 0 or successes > trials:
            self._valid = False
            return 0.0
        if not self._valid:
            self._reset(trials, successes)
            return self._pmf
        ratio = self._step_ratio(trials, successes)
        self._d = trials
        self._k = successes
        if self._pmf > 0.0:
            self._pmf *= ratio
            if self._pmf < _PMF_UNDERFLOW:
                self._pmf = 0.0
                self._log_pmf = _log_binom_pmf(trials, successes, self._q)
        else:
            self._log_pmf += math.log(ratio)
            if self._log_pmf > _LOG_FLOOR:
                self._pmf = math.exp(self._log_pmf)
        return self._pmf

    def _reset(self, trials: int, successes: int) -> None:
        self._d = trials
        self._k = successes
        self._log_pmf = _log_binom_pmf(trials, successes, self._q)
        self._pmf = math.exp(self._log_pmf) if self._log_pmf > _LOG_FLOOR else 0.0
        self._valid = True

    def _step_ratio(self, trials: int, successes: int) -> float:
        if trials > self._d:
            if successes > self._k:
                return trials / successes * self._q
            return trials / (trials - successes) * self._one_minus_q
        if successes < self._k:
            return self._k / self._d * self._inv_q
        return (self._d - successes) / self._d * self._inv_one_minus_q


@dataclass(frozen=True)
class _WindowSpec:
    low: int
    high: int
    net_loss: int
    loss_probability: float
    weights: list[float]


def _sweep_tail(
    spec: _WindowSpec,
    start_tail: float,
    kind: Literal["lower-forward", "lower-backward", "upper"],
    start: int = 0,
    end: int = 0,
) -> float:
    """Walk one window edge, updating the conditional tail and its weighted sum.

    The lower edge steps to the next success count. The upper edge uses the
    keep probability when the step is even. Every step uses the same update:
    one flag chooses the probability, and the other chooses whether an even step subtracts.
    """
    if kind == "upper":
        discordants: range = range(spec.low, spec.high)
        initial_weight_index = 0
        success_bias = 0
        weight_shift = 1
        keep_when_even = True
        subtract_when_even = True
    elif kind == "lower-forward":
        discordants = range(start, end)
        initial_weight_index = start - spec.low
        success_bias = 1
        weight_shift = 1
        keep_when_even = False
        subtract_when_even = True
    else:
        discordants = range(start - 1, end - 1, -1)
        initial_weight_index = start - spec.low
        success_bias = 1
        weight_shift = 0
        keep_when_even = False
        subtract_when_even = False
    tail = start_tail
    acc = spec.weights[initial_weight_index] * tail
    cursor = _BinomPmfCursor(spec.loss_probability)
    loss_probability = spec.loss_probability
    keep_probability = 1.0 - loss_probability
    net_loss = spec.net_loss
    for discordant in discordants:
        pmf = cursor.at(discordant, (discordant + net_loss + success_bias) // 2)
        even = (discordant + net_loss) % 2 == 0
        probability = keep_probability if keep_when_even == even else loss_probability
        if subtract_when_even == even:
            tail -= probability * pmf
        else:
            tail += probability * pmf
        tail = min(1.0, max(0.0, tail))
        acc += spec.weights[discordant + weight_shift - spec.low] * tail
    return acc


def _lower_window_sum(spec: _WindowSpec, mass: float, peak_d: int) -> float:
    low_tail = _binom_cdf((spec.low + spec.net_loss) // 2, spec.low, spec.loss_probability)
    high_tail = _binom_cdf((spec.high + spec.net_loss) // 2, spec.high, spec.loss_probability)
    if low_tail >= 1.0 and high_tail >= 1.0:
        return mass
    has_interior_peak = spec.low < peak_d < spec.high
    if (
        low_tail <= 0.0
        and high_tail <= 0.0
        and (not has_interior_peak or _binom_cdf((peak_d + spec.net_loss) // 2, peak_d, spec.loss_probability) <= 0.0)
    ):
        return 0.0
    if has_interior_peak:
        return _sweep_tail(spec, low_tail, "lower-forward", spec.low, peak_d) + _sweep_tail(
            spec, high_tail, "lower-backward", spec.high, peak_d + 1
        )
    if spec.net_loss < 0 and (spec.loss_probability <= _HALF or peak_d >= spec.high):
        return _sweep_tail(spec, low_tail, "lower-forward", spec.low, spec.high)
    return _sweep_tail(spec, high_tail, "lower-backward", spec.high, spec.low)


def _upper_window_sum(spec: _WindowSpec, mass: float, trough_d: int) -> float:
    low_tail = 1.0 - _binom_cdf((spec.low + spec.net_loss + 1) // 2 - 1, spec.low, spec.loss_probability)
    high_tail = 1.0 - _binom_cdf((spec.high + spec.net_loss + 1) // 2 - 1, spec.high, spec.loss_probability)
    if low_tail <= 0.0 and high_tail <= 0.0:
        return 0.0
    has_interior_trough = spec.low < trough_d < spec.high
    if (
        low_tail >= 1.0
        and high_tail >= 1.0
        and (
            not has_interior_trough
            or 1.0 - _binom_cdf((trough_d + spec.net_loss + 1) // 2 - 1, trough_d, spec.loss_probability) >= 1.0
        )
    ):
        return mass
    return _sweep_tail(spec, low_tail, "upper")


def _sum_window(
    spec: _WindowSpec,
    omitted: float,
    sides: Literal["both", "lower", "upper"],
) -> tuple[float, float, float]:
    """Sum discordant-count probabilities on `spec`. The third value is the omitted mass."""
    if spec.loss_probability <= 0.0 or spec.loss_probability >= 1.0:
        lower = 0.0
        upper = 0.0
        for index, discordant in enumerate(range(spec.low, spec.high + 1)):
            lower_piece, upper_piece = _conditional_tails(discordant, spec.net_loss, spec.loss_probability)
            lower += spec.weights[index] * lower_piece
            upper += spec.weights[index] * upper_piece
        return lower, upper, omitted
    mass = max(0.0, 1.0 - omitted)
    turning_d = (
        int(-spec.net_loss / (2.0 * spec.loss_probability - 1.0))
        if spec.net_loss < 0 and spec.loss_probability > _HALF
        else -1
    )
    lower = _lower_window_sum(spec, mass, turning_d) if sides != "upper" else 0.0
    upper = _upper_window_sum(spec, mass, turning_d) if sides != "lower" else 0.0
    return lower, upper, omitted


def _tails_at_boundary(
    total: int,
    net_loss: int,
    psi: float,
    delta: float,
    *,
    sides: Literal["both", "lower", "upper"] = "both",
) -> tuple[float, float]:
    """P(net loss <= observed) and P(net loss >= observed) on p_lost - p_gained = delta.

    `psi` is p_lost + p_gained. The two tails include any probability mass the
    window did not add, so a later maximum cannot understate the p-value.
    """
    if psi <= 0.0:
        lower = 1.0 if net_loss >= 0 else 0.0
        upper = 1.0 if net_loss <= 0 else 0.0
        return lower, upper
    if psi >= 1.0:
        q = (1.0 + delta) / 2.0
        lower = _binom_cdf((total + net_loss) // 2, total, q) if sides != "upper" else 0.0
        upper = 1.0 - _binom_cdf((total + net_loss + 1) // 2 - 1, total, q) if sides != "lower" else 0.0
        return lower, upper
    psi = max(psi, delta)
    loss_probability = min(1.0, max(0.0, (psi + delta) / (2.0 * psi)))
    full = total <= _FULL_SUPPORT_LIMIT
    low, high = _window_bounds(total, psi, full)
    weights, omitted = _discordant_weights(total, low, high, psi)
    if omitted > _OMITTED_MASS_LIMIT and not full:
        low, high = 0, total
        weights, omitted = _discordant_weights(total, low, high, psi)
    spec = _WindowSpec(low=low, high=high, net_loss=net_loss, loss_probability=loss_probability, weights=weights)
    lower, upper, omitted = _sum_window(spec, omitted, sides)
    return min(1.0, lower + omitted), min(1.0, upper + omitted)


def _local_peak_spans(values: list[float]) -> list[tuple[int, int]]:
    """Collapse contiguous local maxima, including a flat stretch, into spans."""
    last = len(values) - 1
    peaks: list[int] = []
    for index, value in enumerate(values):
        left = values[index - 1] if index else float("-inf")
        right = values[index + 1] if index < last else float("-inf")
        if value >= left and value >= right:
            peaks.append(index)
    if not peaks:
        return [(0, last)]
    spans: list[tuple[int, int]] = []
    start = previous = peaks[0]
    for index in peaks[1:]:
        if index == previous + 1:
            previous = index
            continue
        spans.append((start, previous))
        start = previous = index
    spans.append((start, previous))
    return spans


def _golden_max(func: Callable[[float], float], left: float, right: float) -> float:
    ratio = (math.sqrt(5.0) - 1.0) / 2.0
    c = right - ratio * (right - left)
    d = left + ratio * (right - left)
    value_c = func(c)
    value_d = func(d)
    for _ in range(_GOLDEN_ITERATIONS):
        if abs(right - left) <= _PSI_TOLERANCE * (1.0 + abs(left) + abs(right)):
            break
        if value_c > value_d:
            right, d, value_d = d, c, value_c
            c = right - ratio * (right - left)
            value_c = func(c)
        else:
            left, c, value_c = c, d, value_d
            d = left + ratio * (right - left)
            value_d = func(d)
    return max(value_c, value_d, func(left), func(right))


def _maximize_tails(total: int, net_loss: int, delta: float, low: float, high: float) -> tuple[float, float]:
    """Return the largest lower and upper tails on psi in [low, high]."""
    lower_cache: dict[float, float] = {}
    upper_cache: dict[float, float] = {}

    def at_both(psi: float) -> tuple[float, float]:
        lower_tail, upper_tail = _tails_at_boundary(total, net_loss, psi, delta, sides="both")
        lower_cache[psi] = lower_tail
        upper_cache[psi] = upper_tail
        return lower_tail, upper_tail

    def at_side(side: int, psi: float) -> float:
        cache = lower_cache if side == 0 else upper_cache
        found = cache.get(psi)
        if found is None:
            tails = _tails_at_boundary(total, net_loss, psi, delta, sides="lower" if side == 0 else "upper")
            found = tails[side]
            cache[psi] = found
        return found

    if high <= low:
        return at_both(low)
    step = _GRID_POINTS - 1
    grid = [low + (high - low) * index / step for index in range(_GRID_POINTS)]
    values = [at_both(psi) for psi in grid]
    best = [max(value[0] for value in values), max(value[1] for value in values)]

    def refine(side: int) -> None:
        if best[side] >= 1.0:
            return
        for start, end in _local_peak_spans([value[side] for value in values]):
            left_index = start - 1 if start > 0 else start
            right_index = end + 1 if end + 1 < len(grid) else end
            if grid[right_index] <= grid[left_index]:
                continue
            refined = _golden_max(lambda psi: at_side(side, psi), grid[left_index], grid[right_index])
            best[side] = max(best[side], refined)

    refine(0)
    refine(1)
    return best[0], best[1]


def _validated_margin(lost: int, gained: int, total: int, margin_points: float, level: float) -> float:
    if total <= 0 or lost < 0 or gained < 0 or lost + gained > total:
        raise ValueError(f"invalid paired counts: lost={lost}, gained={gained}, total={total}")
    if not 0.0 <= margin_points <= _MAX_MARGIN_POINTS:
        raise ValueError(f"the margin must be between 0 and {_MAX_MARGIN_POINTS:g} points, not {margin_points}")
    if not 0.0 < level < 1.0:
        raise ValueError(f"the significance level must be between 0 and 1, not {level}")
    return margin_points / _MAX_MARGIN_POINTS


def _pack(non_inferior_p: float, inferior_p: float, margin_points: float, level: float) -> NonInferiority:
    if non_inferior_p < level:
        decision: NonInferiorityDecision = "non-inferior"
    elif inferior_p < level:
        decision = "inferior"
    else:
        decision = "inconclusive"
    return NonInferiority(
        decision=decision,
        non_inferior_p=non_inferior_p,
        inferior_p=inferior_p,
        margin_points=margin_points,
        level=level,
    )


@lru_cache(maxsize=128)
def paired_noninferiority(
    lost: int,
    gained: int,
    total: int,
    margin_points: float,
    level: float = 0.05,
) -> NonInferiority:
    """Return non-inferior, inferior, or inconclusive for a margin on paired accuracy loss.

    Two exact one-sided tests use the questions where the versions differ.
    One tests whether the true loss is at least `margin_points`; the other tests
    whether the loss is at most that margin. Each p-value is the largest exact
    tail of the net loss (lost minus gained) on the boundary, with the
    discordant-pair rate restricted to a Clopper-Pearson interval and the
    interval's error added (Berger and Boos, 1994). Rejecting the first test
    gives "non-inferior", rejecting the second gives "inferior", and when
    neither is rejected the result is "inconclusive".

    The result is additional. It is not a regulatory non-inferiority claim:
    the margin and the level are whatever the caller passes. If the incomplete
    beta does not converge, that error propagates. A p-value of 1 would be
    reported as inconclusive, which is not what a failed computation means.
    """
    delta = _validated_margin(lost, gained, total, margin_points, level)
    gamma = min(_NUISANCE_GAMMA_CAP, level / 2.0)
    lower_ci, upper_ci = _clopper_pearson(lost + gained, total, gamma)
    low = max(delta, lower_ci)
    high = min(1.0, upper_ci)
    if high < low:
        if low - high > _PSI_TOLERANCE:
            return _pack(gamma, 1.0, margin_points, level)
        high = low
    lower_tail, upper_tail = _maximize_tails(total, lost - gained, delta, low, high)
    return _pack(min(1.0, lower_tail + gamma), min(1.0, upper_tail + gamma), margin_points, level)
