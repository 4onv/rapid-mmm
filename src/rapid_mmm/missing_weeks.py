"""Every region has a row for every week, or the file isn't fitted.

Only hb refused a file with missing region-weeks (issue 120). Robyn and the
ARIMA benchmark added up the regions that were there, so those weeks' sales
and spend came out too low. PyMC-Marketing put the rows on a region by week
grid and fitted the holes as weeks with no sales. And every engine counts
weeks by their position, so a week missing from every region made spend
before the gap carry over as if it were the week before.

``check_rows`` is the one rule, for the reader every engine shares
(``data_file``). The data check says the same in the same words
(``by_region``, ``gaps`` and the sentence for each). A missing row is never
filled in: what was sold and spent in it isn't known here.
``with_check`` marks an export already made from such a file, as far as the
export shows it. It can't show region-weeks missing inside the holdout (the
spend record covers the training weeks) or in a region with no spend, a gap
in some fits that held weeks out (``lost_weeks``), or anything in an export
that doesn't record its weeks.

Standard library only, so the server stays light.
"""

from __future__ import annotations

import datetime
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from pathlib import Path

from .errors import UserValueError
from .health_rules import sampled

# Two names: health checks are matched by name, so two with one name drop one.
CHECK, GAP_CHECK = "Weeks per region", "Weeks in the data"
# The engines whose fit went ahead with region-weeks missing (hb refused
# them), and with weeks missing from every region (Meridian refused both).
AFFECTED = ("Robyn", "PyMC-Marketing")
GAPS_ACCEPTED = (*AFFECTED, "rapid-mmm hb", "hb")
WHY = ("a model needs every week for every region: without the row, that week's sales and spend are "
       "left out or read as zero, and carryover runs across the gap.")


def some(items: Iterable[object], most: int = 3) -> str:
    """The first few, and how many more there are."""
    items = [str(i) for i in items]
    return ", ".join(items[:most]) + (f" and {len(items) - most} more" if len(items) > most else "")


def _count(n: int, noun: str) -> str:
    return f"{n} {noun}" + ("" if n == 1 else "s")


# -------------------------------------------------- what is missing, and where

def spelled_twice(names: Iterable[str]) -> str:
    """The sentence about a region written with spaces around it in some
    rows only, or nothing."""
    alike = defaultdict(list)
    for g in sorted(names):
        alike[g.strip()].append(g)
    twice = next((v for v in alike.values() if len(v) > 1), None)
    return f"one region is written in more than one way: {', '.join(map(repr, twice))}." if twice else ""


def by_region(rows: Iterable[tuple[str, str]]) -> dict[str, list[str]]:
    """{region: the weeks others have and it doesn't}, for each region short
    of any. ``rows``: the file's (region, date) pairs."""
    per = set(rows)
    dates = sorted({d for _, d in per})
    return {g: gone for g in sorted({g for g, _ in per}) if (gone := [d for d in dates if (g, d) not in per])}


def said_by_region(lost: Mapping[str, list[str]]) -> str:
    n, first = sum(map(len, lost.values())), next(iter(lost))
    where = (f"{first} ({some(lost[first])})" if len(lost) == 1 else
             f"{some(lost)} (for {first}: {some(lost[first])})")
    return f"every geo needs every date, and {_count(n, 'geo-week')} {'is' if n == 1 else 'are'} missing in {where}."


def gaps(dates: Iterable[str]) -> list[tuple[str, str, int]]:
    """(week before, week after, weeks missing) for each break in weekly
    dates. Nothing when the dates aren't weekly or aren't YYYY-MM-DD: the
    data check speaks of those. A date a few days off isn't a missing week."""
    try:
        days = sorted({datetime.date.fromisoformat(d) for d in dates})
    except ValueError:
        return []
    steps = [(a, b, (b - a).days) for a, b in zip(days, days[1:])]
    if not steps or Counter(s[2] for s in steps).most_common(1)[0][0] != 7:
        return []
    return [(a.isoformat(), b.isoformat(), round(n / 7) - 1) for a, b, n in steps if round(n / 7) > 1]


def weeks_in(breaks: Iterable[tuple[str, str, int]]) -> list[str]:
    """The dates missing from ``gaps``."""
    return [(datetime.date.fromisoformat(a) + datetime.timedelta(weeks=k)).isoformat()
            for a, _, n in breaks for k in range(1, n + 1)]


def said_everywhere(breaks: list[tuple[str, str, int]], regional: bool) -> str:
    weeks, (a, b, _) = weeks_in(breaks), breaks[0]
    return (f"{_count(len(weeks), 'week')} missing{' from every region' if regional else ''} ({some(weeks)}); "
            f"the first gap is between {a} and {b}.")


def first_weeks(lost: Mapping[str, list[str]], dates: list[str]) -> dict[str, str]:
    """{region: its first week}, for the regions whose only missing weeks are
    the first ones: they may have opened partway through. ``dates``: every
    week of the file, in order."""
    try:
        for d in dates:
            datetime.date.fromisoformat(d)
    except ValueError:          # other forms don't sort by date
        return {}
    return {g: dates[len(gone)] for g, gone in lost.items() if gone == dates[:len(gone)]}


def opened_late(first: Mapping[str, str]) -> str:
    """What to do about ``first_weeks``, or nothing: there may be no rows to
    add. Zero sales isn't the answer: the model would credit the launch to
    the spend that started with it."""
    if not first:
        return ""
    if len(first) == 1:
        (g, week), = first.items()
        who, them = f"{g} didn't exist before {week}", "the region"
    else:
        week = max(first.values())
        who = f"these regions didn't exist before their first week ({some(f'{g}: {d}' for g, d in first.items())})"
        them = "them"
    return (f"if {who}, leave {them} out, or start the file at {week} for every region. Don't add the weeks before a "
            "launch with zero sales: the model would credit the launch to the spend that started with it.")


def check_rows(path: str | Path, rows: Iterable[tuple[str, str]], regional: bool) -> None:
    """Refuse a week missing from one region or from all of them. ``rows``:
    the file's (region, date) pairs. Regions are compared as written, as
    every engine does."""
    per = set(rows)
    dates, twice = sorted({d for _, d in per}), spelled_twice({g for g, _ in per})
    if twice:
        raise UserValueError(
            what=f"{path}: {twice}",
            why="the spaces make them different regions, each with weeks missing.",
            next_step="write the region the same way in every row, with no spaces around it.")
    lost = by_region(per)
    if lost:
        late = opened_late(first_weeks(lost, dates))
        raise UserValueError(
            what=f"{path}: {said_by_region(lost)}",
            why=WHY,
            next_step=((f"{late} Otherwise, " if late else "") + "add the missing rows with the sales and spend each "
                       "really had, leave the region out, or keep only a run of weeks that every region has. If a "
                       "model was already fitted on this file, fit it again."))
    breaks = gaps(dates)
    if breaks:
        raise UserValueError(
            what=f"{path}: {said_everywhere(breaks, regional)}",
            why=("every engine counts weeks by their position in the file, so spend before a gap would carry "
                 "over into the week after it as if no time had passed."),
            next_step=("add the missing weeks with the sales and spend each really had, or use a file whose weeks "
                       "run without a break. If a model was already fitted on this file, fit it again."))


def short_regions(info: Mapping) -> dict[str, int]:
    """Regions with fewer weeks than the model's data, and how many fewer,
    from the export's own record of spend (``spend_range``, over the weeks
    the fit was trained on). Empty when the export doesn't record it."""
    def weeks(stats: object) -> int:
        return max((int(s.get("weeks") or 0) for s in stats.values()), default=0) if isinstance(stats, Mapping) else 0
    whole = weeks(info.get("spend_range"))
    return {str(g): whole - weeks(by) for g, by in (info.get("spend_range_geo") or {}).items()
            if 0 < weeks(by) < whole}


def lost_weeks(info: Mapping) -> int:
    """Weeks missing from every region, from the export's own record: the
    weeks its period spans, less the weeks it counts. 0 when the record can't
    tell, or when the data aren't weekly."""
    try:
        start, end = (datetime.date.fromisoformat(d) for d in str(info.get("period") or "").split("/"))
    except ValueError:
        return 0
    if str(info.get("engine") or "").startswith("Robyn"):
        # Its period_weeks comes from the window's dates, not from the rows.
        if info.get("spend_range_weeks") != "every week of the data":
            return 0
        counted = max((int(s.get("weeks") or 0) for s in (info.get("spend_range") or {}).values()), default=0)
    else:
        # From 0.10 to 0.11 hb left its held-out weeks out of the count, which
        # leaves a gap when they aren't the last ones.
        window = (info.get("health") or {}).get("holdout_window") or {}
        if any(str(w[1])[:10] < end.isoformat() for w in window.get("dates") or []):
            return 0
        counted = int(info.get("period_weeks") or 0)
    spans = round((end - start).days / 7) + 1
    return max(spans - counted, 0) if spans <= 1.5 * counted else 0


def with_check(info: Mapping, health: Mapping) -> dict:
    """``health``, with a check at REVIEW when the export was made from data
    with weeks missing. REVIEW and not a failure: a region that wasn't
    trading in those weeks had nothing to add, and the export can't tell
    which it was. A health block that says nothing stays as it is, so that a
    model with unknown health isn't read as one that passed with reviews."""
    engine = str(info.get("engine") or "")
    short = short_regions(info) if engine.startswith(AFFECTED) else {}
    gone = lost_weeks(info) if engine.startswith(GAPS_ACCEPTED) else 0
    if not (short or gone) or not (health.get("status") or health.get("checks") or sampled(health)):
        return dict(health)
    said = {}
    if short:
        said[CHECK] = (f"{_count(sum(short.values()), 'region-week')} had no row in the data this model was fitted on "
                    f"({', '.join(short)}). Those weeks' sales and spend were left out or read as zero, so if the regions "
                    "were trading, the totals and returns are wrong: add the rows and fit the model again. If a "
                    "region opened partway through, leave it out or start the data at its first week, and fit "
                    "the model again.")
    if gone:
        said[GAP_CHECK] = (f"The data this model was fitted on had {_count(gone, 'week')} missing from its period. Spend before "
                    "a gap carried over into the week after it as if no time had passed, so the returns can be "
                    "wrong: add the weeks and fit the model again.")
    checks = [c for c in health.get("checks") or [] if c.get("name") not in (CHECK, GAP_CHECK)]
    out = {**health, "checks": [*checks, *({"name": name, "status": "REVIEW", "channels": [], "message": message}
                                           for name, message in said.items())]}
    if (health.get("status") or "").upper() == "PASS":
        out |= {"status": "REVIEW", "summary": f"Passed with reviews: {' '.join(said.values())}"}
    return out


def marked(health: Mapping) -> bool:
    return any(c.get("name") in (CHECK, GAP_CHECK) for c in health.get("checks") or [])
