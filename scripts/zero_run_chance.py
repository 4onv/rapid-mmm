"""How often the data check names a pause that was planned, and how often it
finds weeks of spend that were lost.

    python scripts/zero_run_chance.py

The rule (`contents.zero_runs` in rapid_mmm.diagnose) names a run of 4 or more
zero weeks in a channel that spends in at least 80% of its other weeks. "As
first written" is that rule. "Now" adds that the run must be over twice as long
as the channel's longest other pause.

- Flighted channels: each block of weeks is on air or off by chance, for a
  planned share of blocks on air. Every one named is a false alarm. The few
  dark for 26 weeks are counted, though the check names those elsewhere.
- Always-on channels: on air every week apart from a share of single weeks off
  by chance, with one gap of 6 zero weeks planted, or two. The gaps are never
  in the first or last 4 weeks or within 4 weeks of each other. A gap counts as
  found when the rule names the run of zeros it is in.

The tables in docs/DECISIONS.md come from this script (seed 1228; 5,000
channels a line). It reads no data, and no truth file.
"""
import numpy as np

from rapid_mmm.diagnose import contents

SEED, RUNS = 1228, 5000
WEEKS = (104, 156)
BLOCKS, ON_AIR = (4, 6), (.6, .7, .8, .9)
GAP, EDGE, SCATTERED = 6, 4, (0, .02, .05, .10)


def as_first_written(on: np.ndarray) -> list[tuple[int, int]]:
    weeks = np.flatnonzero(on)
    span = weeks[-1] - weeks[0] + 1 if len(weeks) else 0
    return [(i, k) for i, k in contents._pauses(on)
            if k >= contents.PAUSE_WEEKS and len(weeks) >= contents.STEADY_SHARE * (span - k)]


def now(on: np.ndarray) -> list[tuple[int, int]]:
    run = contents.odd_pause(on)
    return [run] if run else []


RULES = (as_first_written, now)


def flighted(rng, weeks: int, block: int, share: float) -> np.ndarray:
    return np.repeat(rng.random(-(-weeks // block)) < share, block)[:weeks]


def always_on(rng, weeks: int, off: float, gaps: int) -> tuple[np.ndarray, list[int]]:
    """(on air by week, the first week of each planted gap)."""
    while True:
        starts = sorted(int(i) for i in rng.integers(EDGE, weeks - EDGE - GAP + 1, size=gaps))
        if all(b - a >= GAP + EDGE for a, b in zip(starts, starts[1:])):
            break
    on = rng.random(weeks) >= off
    for i in starts:
        on[i:i + GAP] = False
    return on, starts


def main() -> None:
    rng = np.random.default_rng(SEED)
    print("Flighted channels named (every one a false alarm)")
    for weeks in WEEKS:
        for block in BLOCKS:
            for share in ON_AIR:
                got = [[bool(rule(on)) for rule in RULES]
                       for on in (flighted(rng, weeks, block, share) for _ in range(RUNS))]
                first, second = np.mean(got, axis=0)
                print(f"  weeks {weeks:3}  blocks of {block}  on air {share:.0%}: as first written {first:6.1%}  now {second:6.1%}")
    print("Always-on channels with 6 weeks of spend lost")
    for weeks in WEEKS:
        for gaps in (1, 2):
            for off in SCATTERED:
                found = np.zeros((RUNS, len(RULES)), int)
                for n in range(RUNS):
                    on, starts = always_on(rng, weeks, off, gaps)
                    for r, rule in enumerate(RULES):
                        runs = rule(on)
                        found[n, r] = sum(any(i <= s and s + GAP <= i + k for i, k in runs) for s in starts)
                said = "  ".join(f"{name} {np.mean(found[:, r] > 0):6.1%}" + (
                    f" (both {np.mean(found[:, r] == 2):6.1%})" if gaps == 2 else "")
                    for r, name in enumerate(("as first written", "now")))
                print(f"  weeks {weeks:3}  gaps {gaps}  other weeks off {off:3.0%}: found {said}")


if __name__ == "__main__":
    main()
