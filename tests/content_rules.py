"""The rules on what is inside a weekly file, written again in plain Python
from their text in docs/DECISIONS.md ("Wider checks on what's inside the
file"), so the tests compare the data check with something that shares none
of its code."""

import math
from statistics import median


def level(xs, share):
    """A percentile with linear interpolation."""
    xs, k = sorted(xs), (len(xs) - 1) * share
    low = math.floor(k)
    return xs[low] + (xs[min(low + 1, len(xs) - 1)] - xs[low]) * (k - low)


def others(v, i):
    return [x for j, x in enumerate(v) if j != i and x > 0]


def spikes(v):
    """Weeks that are more than all the others put together."""
    return {i for i, x in enumerate(v) if len(others(v, i)) >= 8 and x > math.fsum(others(v, i))}


def far_above(v):
    return {i for i, x in enumerate(v) if x > 0 and len(others(v, i)) >= 8 and x > 5 * level(others(v, i), 0.9)}


def outliers(v):
    log = [math.log(x / median(v[max(0, i - 4):i] + v[i + 1:i + 5])) for i, x in enumerate(v)]
    middle = median(log)
    sd = 1.4826 * median(abs(x - middle) for x in log)

    def seasonal(i):
        far = [log[j] for d in (51, 52, 53) for j in (i - d, i + d) if 0 <= j < len(v)]
        return any(x / log[i] >= 0.5 for x in far)
    return {i for i, x in enumerate(log)
            if (math.exp(x) >= 1.5 or math.exp(x) < 2 / 3) and abs(x - middle) > 5 * sd and not seasonal(i)}


def runs_of_zero(v):
    """[(first week, weeks)] between the first and the last week of spend."""
    on = [i for i, x in enumerate(v) if x > 0]
    return [(a + 1, b - a - 1) for a, b in zip(on, on[1:]) if b - a > 1]


def zero_runs(v):
    on, runs = [i for i, x in enumerate(v) if x > 0], runs_of_zero(v)
    return {(i, k) for i, k in runs if k >= 4 and len(on) >= 0.8 * (on[-1] - on[0] + 1 - k)
            and all(k > 2 * other for j, other in runs if j != i)}


def edges(v):
    """{"start", "stop"}, whichever is abrupt."""
    on = [i for i, x in enumerate(v) if x > 0]
    if not on:
        return set()
    pause, usual = max((k for _, k in runs_of_zero(v)), default=0), median(v[i] for i in on)
    return {what for what, off, near in (("start", on[0], on[:4]), ("stop", len(v) - 1 - on[-1], on[-4:]))
            if off >= 13 and off > 2 * pause and sum(v[i] for i in near) / len(near) >= usual / 2}


def dark(v):
    """The 26-week warning, which the two rules above leave alone."""
    longest = run = 0
    for x in v:
        run = 0 if x > 0 else run + 1
        longest = max(longest, run)
    return longest >= 26


def units_off(outcome, spend, count=False):
    return outcome > 10 * spend if count else outcome < spend or outcome > 1000 * spend
