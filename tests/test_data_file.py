"""Any odd weekly file: every engine's reader and the data check either all
refuse it with a clear message, or all read the figures that are in it.
Hypothesis writes the files (a test-only dependency, in the dev extra)."""

import json
import math
import tempfile
from pathlib import Path

import pytest

pytest.importorskip("pandas")

from rapid_mmm import data_check
from rapid_mmm.errors import UserValueError
import content_rules as rules
from weekly_files import SPEND, as_csv, config, read_all, regional

REGIONS = sorted({r["geo"] for r in regional()})[:2]
WEEKS = sorted({r["date"] for r in regional()})[:26]     # the benchmark needs 20
SMALL = [r for r in regional() if r["geo"] in REGIONS and r["date"] in WEEKS]
ONE = [{k: v for k, v in r.items() if k != "geo"} for r in SMALL if r["geo"] == REGIONS[0]]

NUMBER_CELLS = ["0", "7", " 12.5 ", "+3", "5.", ".5", "1e3", "1E-2", "-0", "-1", "-0.01", "007", "1_000", "1,000", "1.234,5",
                "$5", "5%", "TRUE", "", " ", "NA", "N/A", "null", "None", "nan", "inf", "-inf", "1e999", "0x10", "1d5",
                "--5", "\u0661\u0662", "\uff11\uff12", "\u22125", "5\u00a0", "1 000", "=A1", "'5", '"', "5\n", "5\r\n6", "5145330", "91204118.25"]
DATE_CELLS = [f"{WEEKS[2]} 00:00:00", f"{WEEKS[2]}T00:00", f"{WEEKS[2]} 06:00", f" {WEEKS[2]}", WEEKS[2], "2023-1-9",
              "16/01/2023", "01/16/2023", "2023/01/16", "20230116", "45000", "Total", "", "2023-01-17", "2023-02-30",
              "2099-01-05"]
REGION_CELLS = [REGIONS[1], REGIONS[1].upper(), f"{REGIONS[1]} ", "", "NA", "null", "01", "a,b", 'a"b']
HEADERS = ["", "date", "revenue", "Revenue", "tv_spend ", "\ufefftv_spend", "other"]


def edited(rows, edits):
    rows = [dict(r) for r in rows]
    for kind, at, column, cell in edits:
        if not rows:
            break
        i = at % len(rows)
        if kind == "cell":
            rows[i][list(rows[i])[column % len(rows[i])]] = cell
        elif kind == "drop":
            del rows[i]
        elif kind == "repeat":
            rows.append(dict(rows[i]))
        elif kind == "empty":
            rows.insert(len(rows) if at % 2 else i, dict.fromkeys(rows[0], ""))
        elif kind == "move":
            rows.append(rows.pop(i))
    return rows


def written(rows, header, eol):
    """The rows as CSV, with one column renamed when ``header`` says so (two
    columns can end up with one name, which a dictionary can't hold)."""
    lines = as_csv(rows, lineterminator=eol)
    if header:
        column, name = header
        names = list(rows[0])
        names[column % len(names)] = name
        first = lines.index(eol)
        lines = ",".join(names) + lines[first:]
    return lines


def holds(geo, edits, header=None, eol="\n"):
    """The property, for one file."""
    from rapid_mmm.diagnose import checks

    rows = edited(SMALL if geo else ONE, edits)
    if not rows:
        return
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "weekly.csv"
        path.write_text(written(rows, header, eol), encoding="utf-8", newline="")
        got = read_all(path, geo)
        refused = {k: v for k, v in got.items() if isinstance(v, UserValueError)}
        assert len(refused) in (0, len(got)), f"only {sorted(refused)} refused it"
        assert len({e.what for e in refused.values()}) <= 1, refused         # and for the same reason
        assert all(e.what and e.why and e.next_step for e in refused.values())

        cfg = path.with_suffix(".json")
        cfg.write_text(json.dumps(config(path, geo)), encoding="utf-8")
        try:
            found = [c for c in checks.structure(checks.load(cfg)) if c["status"] == "block"]
            # A week that dwarfs the others can be read, so no reader refuses it.
            stops = any(data_check._to_skip(c) is None for c in found if c["check"] != "structure.outcome_spike")
        except UserValueError:
            stops = True
        assert stops == bool(refused), (found if not stops else "the check stops it, the readers don't", refused)
        if not refused:
            figures = [r for r in rows if any(v.strip() for v in r.values())]
            for reader, totals in got.items():
                for c, total in totals.items():
                    really = math.fsum(float(r[c]) for r in figures)
                    assert total == pytest.approx(really, rel=1e-9, abs=1e-9), (reader, c)
            spikes_are_as_written(figures, checks.load(cfg), found)


def spikes_are_as_written(rows, panel, found):
    """The rules on what is inside the file, against their text."""
    from rapid_mmm.diagnose import contents
    series: dict = {}
    for r in sorted(rows, key=lambda r: r["date"]):
        series.setdefault(r.get("geo") if not panel.national else None, []).append(r)

    def written(rule, columns):
        return {(c, g, day(rs[i])) for c in columns for g, rs in series.items() for i in rule([float(r[c]) for r in rs])}
    named = {c["check"]: {(s["column"], s["region"], s["date"]) for s in c["details"]["spikes"]} for c in found  # one column a channel
             if c["check"].endswith("_spike")}
    assert named.get("structure.spend_spike", set()) == written(rules.spikes, SPEND)
    assert named.get("structure.outcome_spike", set()) == written(rules.spikes, ["revenue"])
    assert {(w["column"], w["region"], w["date"]) for w in contents.spend(panel)["details"].get("weeks", [])} == \
        written(rules.far_above, SPEND)
    outcome, spend = (math.fsum(float(r[c]) for r in rows for c in cs) for cs in (["revenue"], SPEND))
    if spend:
        assert (contents.units(panel)["status"] == "warn") == rules.units_off(outcome, spend)


def day(row):
    return row["date"].strip()[:10]


@pytest.mark.parametrize("geo", [True, False])
def test_the_small_files_are_read_as_they_are(geo):
    holds(geo, [])


def test_every_reader_and_the_check_agree_on_any_file():
    hypothesis = pytest.importorskip("hypothesis")
    from hypothesis import strategies as st

    text = st.text(st.characters(exclude_categories=("Cs",)), max_size=6)
    cell = st.sampled_from([*NUMBER_CELLS, *DATE_CELLS, *REGION_CELLS]) | text \
        | st.floats(allow_nan=False, allow_infinity=False, width=32).map(repr)
    edit = st.tuples(st.sampled_from(["cell"] * 4 + ["drop", "repeat", "empty", "move"]), st.integers(0, 51),
                     st.integers(0, 20), cell)

    @hypothesis.settings(max_examples=250, deadline=None, derandomize=True, database=None,
                         suppress_health_check=list(hypothesis.HealthCheck))
    @hypothesis.given(st.booleans(), st.lists(edit, max_size=4),
                      st.none() | st.tuples(st.integers(0, 20), st.sampled_from(HEADERS)),
                      st.sampled_from(["\n", "\r\n"]))
    def any_file(geo, edits, header, eol):
        holds(geo, edits, header, eol)
    any_file()
