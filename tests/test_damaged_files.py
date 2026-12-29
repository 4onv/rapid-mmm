"""A damaged weekly file is refused by every engine and the data check, with
a message that names the problem, or read by all of them with the clean
file's totals. One kind of damage per file, on business F by region and on
its regions added up into one national series."""

import datetime
import json
import random
import zlib

import pytest

pytest.importorskip("pandas")

from rapid_mmm.data_file import find, look, roles
from rapid_mmm.diagnose import DataNotReady
from rapid_mmm.errors import UserValueError
from weekly_files import NUMBERS, SPEND, as_csv, config, national, read_all, regional, the_check

BASES = {"by region": regional(), "national": national()}
SAME = None                     # read, with the clean totals


def cells(column, k, change):
    def damage(rows, rng):
        for i in rng.sample(range(len(rows)), k):
            rows[i][column] = change(rows[i][column])
        return rows
    return damage


def days(change, some=lambda i: True):
    def damage(rows, rng):
        for i, r in enumerate(rows):
            if some(i):
                r["date"] = change(r["date"])
        return rows
    return damage


def day_first(iso):
    return "{2}/{1}/{0}".format(*iso.split("-"))


def repeated(rows, rng):
    i = rng.randrange(len(rows))
    return [*rows[:i], dict(rows[i]), *rows[i:]]


def repeated_with_other_figures(rows, rng):
    row = dict(rows[rng.randrange(len(rows))])
    return [*rows, {**row, "revenue": str(float(row["revenue"]) * 1.1)}]


def shuffled(rows, rng):
    rng.shuffle(rows)
    return rows


def total_row(rows, rng):
    blank = dict.fromkeys(rows[0], "")
    return [*rows, {**blank, "date": "Total", "revenue": str(sum(float(r["revenue"]) for r in rows))}]


def empty_rows(rows, rng):
    return [*rows, dict.fromkeys(rows[0], ""), dict.fromkeys(rows[0], "")]


def a_last_row_of_spaces(rows, rng):
    return [*rows, dict.fromkeys(rows[0], " ")]


def empty_row_in_the_middle(rows, rng):
    return [*rows[:810], dict.fromkeys(rows[0], ""), *rows[810:]] if len(rows) > 810 else \
        [*rows[:50], dict.fromkeys(rows[0], ""), *rows[50:]]


def a_day_late(rows, rng):
    week = sorted({r["date"] for r in rows})[40]
    late = (datetime.date.fromisoformat(week) + datetime.timedelta(days=1)).isoformat()
    return [{**r, "date": late} if r["date"] == week else r for r in rows]


def region_as(change, first, last=None):
    def damage(rows, rng):
        region, weeks = rows[0]["geo"], sorted({r["date"] for r in rows})[first:last]
        return [{**r, "geo": change(region)} if r["geo"] == region and r["date"] in weeks else r for r in rows]
    return damage


def header(column, name):
    return lambda rows, rng: [{(name if k == column else k): v for k, v in r.items()} for r in rows]


def money(v):
    return f"${float(v):,.2f}"


NOT_A_NUMBER = "the {} column has a value that isn't a plain number"
A_CODE = 'the {} column has "{}" where a number belongs'
# {damage: (how, a phrase of the refusal, or SAME)}
ROWS = {
    "blank outcome cells": (cells("revenue", 3, lambda v: ""), "the revenue column has an empty cell"),
    "blank spend cells": (cells("tv_spend", 3, lambda v: ""), "the tv_spend column has an empty cell"),
    "blank control cells": (cells("price", 3, lambda v: ""), "the price column has an empty cell"),
    "NA in spend": (cells("tv_spend", 3, lambda v: "NA"), A_CODE.format("tv_spend", "NA")),
    "#N/A in the outcome": (cells("revenue", 2, lambda v: "#N/A"), A_CODE.format("revenue", "#N/A")),
    "nan in a control": (cells("price", 2, lambda v: "nan"), A_CODE.format("price", "nan")),
    "a stray letter in spend": (cells("tv_spend", 3, lambda v: "B"), NOT_A_NUMBER.format("tv_spend")),
    "a currency sign and commas in spend": (cells("search_spend", 5, money), NOT_A_NUMBER.format("search_spend")),
    "thousands commas in the outcome": (cells("revenue", 5, lambda v: f"{float(v):,.2f}"),
                                        NOT_A_NUMBER.format("revenue")),
    "decimal commas in spend": (cells("search_spend", 5, lambda v: v.replace(".", ",")),
                                NOT_A_NUMBER.format("search_spend")),
    "spaces around numbers": (cells("search_spend", 5, lambda v: f" {v} "), SAME),
    "scientific notation": (cells("search_spend", 5, lambda v: f"{float(v):.9e}"), SAME),
    "a percent sign in a control": (cells("price", 3, lambda v: f"{v}%"), NOT_A_NUMBER.format("price")),
    "negative spend": (cells("tv_spend", 2, lambda v: str(-abs(float(v)) - 500)),
                       "the tv_spend column has negative spend: -"),
    "a negative outcome": (cells("revenue", 2, lambda v: str(-abs(float(v)))),
                           "the revenue column has a negative value: -"),
    "a repeated row": (repeated, "twice (row "),
    "a repeated week with other figures": (repeated_with_other_figures, "twice (row "),
    "rows in random order": (shuffled, SAME),
    # (by region, national): a region's message already speaks of a total.
    "a Total row": (total_row, ("the geo column has an empty region",
                                "date that isn't written YYYY-MM-DD: \"Total\"")),
    "empty rows at the end": (empty_rows, SAME),
    "a last row of spaces": (a_last_row_of_spaces, SAME),
    "an empty row in the middle": (empty_row_in_the_middle, "is empty, with more data below it"),
    "day/month/year dates": (days(day_first), "date that isn't written YYYY-MM-DD: \"02/01/2023\" (row 2,"),
    "some dates day/month/year": (days(day_first, lambda i: i % 7 == 3), "date that isn't written YYYY-MM-DD"),
    "a week dated a day late": (a_day_late, "is a Tuesday, and the file's other weeks start on a Monday"),
    "dates with a midnight time": (days(lambda d: f"{d} 00:00:00"), SAME),
    "dates with another time": (days(lambda d: f"{d} 06:00:00"), "date that isn't written YYYY-MM-DD"),
    "the outcome's name in capitals": (header("revenue", "Revenue"), "has no column 'revenue'"),
    "a space after a column's name": (header("tv_spend", "tv_spend "), "has no column 'tv_spend'"),
    "an empty column at the end": (lambda rows, rng: [{**r, "": ""} for r in rows], SAME),
}
REGIONS = {
    "a region in capitals for some weeks": (region_as(str.upper, 60, 70), "every geo needs every date"),
    "a region renamed partway": (region_as(lambda r: r.replace("_", " ").title(), 100), "every geo needs every date"),
}
FILES = {               # {damage: (csv options, encoding, end of line, phrase or SAME)}
    "a byte-order mark": ({}, "utf-8-sig", "\n", SAME),
    "Windows line endings": ({}, "utf-8", "\r\n", SAME),
    "semicolons": ({"delimiter": ";"}, "utf-8", "\n", "has no column 'date'"),
}


# What the reader can read and the data check judges: {damage: (how, the check
# that says so, block or warn, a phrase of it)}. Each is one change to the file.
def typed(column, times, at=61):
    """One region's week (or one national week) with a figure that is off by ``times``."""
    def damage(rows, rng):
        row = next(r for r in rows if r["date"] == sorted({x["date"] for x in rows})[at] and r.get("geo") == rows[0].get("geo"))
        row[column] = f"{float(row[column]) * times:.2f}"
        return rows
    return damage


def off_air(column, first, last, one_region=False):
    def damage(rows, rng):
        weeks = set(sorted({r["date"] for r in rows})[first:last])
        for r in rows:
            if r["date"] in weeks and (not one_region or r.get("geo") == rows[0].get("geo")):
                r[column] = "0"
        return rows
    return damage


def rescaled(columns, times):
    return lambda rows, rng: [{**r, **{c: f"{float(r[c]) * times:.6f}" for c in columns}} for r in rows]


CONTENTS = {
    "a week of spend without its decimal point": (
        typed("social_spend", 1000), "structure.spend_spike", "block", "more than all its other weeks"),
    "a week of revenue typed a thousand times too high": (
        typed("revenue", 1000), "structure.outcome_spike", "block", "more than all its other weeks"),
    "a week of spend with a digit too many": (typed("social_spend", 20), "contents.spend", "warn", "times its usual high"),
    "a week of revenue with a digit too many": (
        typed("revenue", 10), {"by region": "anomalies", "national": "contents.outcome"}, "warn", ""),
    "a week of revenue cut short": (
        typed("revenue", 0.1), {"by region": "anomalies", "national": "contents.outcome"}, "warn", ""),
    "six weeks of spend lost as zeros": (
        off_air("search_spend", 60, 66, one_region=True), "contents.zero_runs", "warn", "6 weeks from"),
    "a channel's first weeks lost as zeros": (
        off_air("search_spend", 0, 20), "contents.starts_and_stops", "warn", "Search starts abruptly on"),
    "a channel's last weeks lost as zeros": (
        off_air("search_spend", 140, 156), "contents.starts_and_stops", "warn", "Search stops abruptly after"),
    "revenue in thousands": (rescaled(["revenue"], 0.001), "contents.units", "warn", "less than the spend"),
    "spend in thousands": (rescaled(list(SPEND), 0.001), "contents.units", "warn", "times the media spend"),
}
NEW = {"structure.spend_spike", "structure.outcome_spike", "contents.spend", "contents.outcome", "contents.zero_runs",
       "contents.starts_and_stops", "contents.units"}


@pytest.mark.parametrize("base", BASES)
@pytest.mark.parametrize("damage", CONTENTS)
def test_figures_that_can_be_read_and_look_wrong(tmp_path, base, damage):
    """Every reader gives the figures in the file; the check says what is
    odd about them, and a fit stops where it blocks."""
    from rapid_mmm import data_check
    from rapid_mmm.diagnose import checks, diagnose
    from weekly_files import meridian_config

    how, name, status, phrase = CONTENTS[damage]
    name = name[base] if isinstance(name, dict) else name
    geo = base == "by region"
    rows = how([dict(r) for r in BASES[base]], random.Random(1))
    path = tmp_path / "weekly.csv"
    path.write_text(as_csv(rows), encoding="utf-8", newline="")
    totals = {c: sum(float(r[c]) for r in rows) for c in NUMBERS}
    for reader, answer in read_all(path, geo).items():
        assert not isinstance(answer, UserValueError), (reader, answer.what)
        assert answer == pytest.approx({c: totals[c] for c in answer}, rel=1e-9), reader

    cfg = tmp_path / "c.json"
    cfg.write_text(json.dumps(config(path, geo)), encoding="utf-8")
    found = {c["check"]: c for c in (checks.structure(checks.load(cfg)) if status == "block" else diagnose(cfg)["checks"])}
    assert found[name]["status"] == status and phrase in found[name]["finding"], found[name]
    assert {k for k in NEW & set(found) if found[k]["status"] != "pass"} <= {name}      # and nothing else new
    for engine in ("hb", "pymc", "meridian", "robyn", "arima"):
        cfg.write_text(json.dumps((meridian_config if engine == "meridian" else config)(path, geo)), encoding="utf-8")
        fit = lambda skip=None: data_check.before_fit(       # noqa: E731
            cfg, json.loads(cfg.read_text(encoding="utf-8")), extra=engine, command="a fit", skip=skip)
        if status == "warn":
            assert fit() is None
            continue
        with pytest.raises(DataNotReady, match="more than all its other weeks"):
            fit()
        if name == "structure.spend_spike":
            assert fit("a launch")["problems"][0]["code"] == "spend_spike"
        else:
            with pytest.raises(DataNotReady, match="more than all its other weeks"):
                fit("a launch")


@pytest.mark.parametrize("base", BASES)
def test_the_clean_file_raises_none_of_these(tmp_path, base):
    from rapid_mmm.diagnose import diagnose
    (tmp_path / "weekly.csv").write_text(as_csv(BASES[base]), encoding="utf-8", newline="")
    (tmp_path / "c.json").write_text(json.dumps(config(tmp_path / "weekly.csv", base == "by region")), encoding="utf-8")
    found = {c["check"]: c["status"] for c in diagnose(tmp_path / "c.json")["checks"]}
    assert {found[k] for k in NEW & set(found)} == {"pass"}


def expect(path, geo, phrase):
    clean = {c: sum(float(r[c]) for r in BASES["by region" if geo else "national"]) for c in NUMBERS}
    got = read_all(path, geo)
    totals, blocks = the_check(path, geo)
    for reader, answer in [*got.items(), ("the data check", totals)]:
        if phrase is not SAME:
            if reader != "the data check":
                assert isinstance(answer, UserValueError), f"{reader} read it"
                assert phrase in answer.what, (reader, answer.what)
                assert answer.why and answer.next_step
        else:
            assert not isinstance(answer, UserValueError), (reader, answer.what)
            assert answer == pytest.approx({c: clean[c] for c in answer}, rel=1e-9), reader
    assert bool(blocks) == (phrase is not SAME), blocks


@pytest.mark.parametrize("base", BASES)
@pytest.mark.parametrize("damage", [*ROWS, *REGIONS])
def test_damaged_rows_are_refused_or_read_right_by_every_reader(tmp_path, base, damage):
    geo = base == "by region"
    if damage in REGIONS and not geo:
        return                                          # there is no region to misspell
    how, phrase = {**ROWS, **REGIONS}[damage]
    phrase = phrase[not geo] if isinstance(phrase, tuple) else phrase
    rows = how([dict(r) for r in BASES[base]], random.Random(zlib.crc32(damage.encode())))
    path = tmp_path / "weekly.csv"
    path.write_text(as_csv(rows), encoding="utf-8", newline="")
    expect(path, geo, phrase)


@pytest.mark.parametrize("base", BASES)
@pytest.mark.parametrize("damage", FILES)
def test_a_file_saved_another_way(tmp_path, base, damage):
    options, encoding, eol, phrase = FILES[damage]
    path = tmp_path / "weekly.csv"
    path.write_text(as_csv(BASES[base], **{"lineterminator": eol, **options}), encoding=encoding, newline="")
    expect(path, base == "by region", phrase)


@pytest.mark.xfail(strict=True, raises=UnicodeDecodeError, reason="read with the upload screen (0.12.4, the wizard)")
def test_a_file_saved_as_latin_1_with_an_accent(tmp_path):
    rows = [{**r, "geo": r["geo"].replace("on_toronto", "qc_montréal")} for r in BASES["by region"]]
    path = tmp_path / "weekly.csv"
    path.write_text(as_csv(rows), encoding="latin-1", newline="")
    expect(path, True, SAME)


def test_the_regions_of_the_file_are_those_every_reader_finds(tmp_path):
    """A fit compares them with the model's before it samples."""
    from rapid_mmm.regions import in_file
    path = tmp_path / "weekly.csv"
    path.write_text(as_csv(a_last_row_of_spaces(BASES["by region"], None)), encoding="utf-8", newline="")
    assert in_file(path, "geo") == sorted({r["geo"] for r in BASES["by region"]})


def test_a_blank_line_stops_a_fit_and_not_what_reads_the_file_afterwards(tmp_path):
    """A model may have been fitted on the file, and deleting the line would
    change its fingerprint."""
    from rapid_mmm import data_changes, data_file
    lines = as_csv(BASES["by region"]).splitlines(keepends=True)
    text = "".join([*lines[:50], "\n", *lines[50:]])
    path = tmp_path / "weekly.csv"
    path.write_text(text, encoding="utf-8", newline="")
    with pytest.raises(UserValueError, match="row 51 is empty, with more data below it"):
        data_file.for_fit(config(path, True))
    assert data_file.records(path) == BASES["by region"]
    with_line, without = (data_changes.profile(x.encode(), config(path, True), b"k" * 32, "weekly.csv")
                          for x in (text, "".join(lines)))
    assert with_line.pop("data_fingerprint") != without.pop("data_fingerprint")     # of the file as it is
    assert with_line == without


def test_midnight_times_are_gone_before_an_engine_reads_the_dates(tmp_path):
    """Meridian is handed the dates as text."""
    from rapid_mmm import data_file
    path = tmp_path / "weekly.csv"
    rows = BASES["by region"]
    path.write_text(as_csv([{**r, "date": f"{r['date']} 00:00:00"} for r in rows]), encoding="utf-8", newline="")
    table = data_file.for_fit(config(path, True))
    assert list(table.frame()["date"]) == [r["date"] for r in rows]


def test_two_columns_of_one_name_are_refused_when_the_config_names_it(tmp_path):
    from rapid_mmm import data_file
    path = tmp_path / "weekly.csv"
    lines = as_csv(BASES["by region"]).splitlines()
    for name, refused in (("tv_spend", True), ("a note", False)):
        twice = [f"{lines[0]},{name},{name}", *(f"{x},1,2" for x in lines[1:])]
        path.write_text("\n".join(twice) + "\n", encoding="utf-8", newline="")
        if refused:
            with pytest.raises(UserValueError, match="has 3 columns called 'tv_spend'"):
                data_file.for_fit(config(path, True))
        else:
            data_file.for_fit(config(path, True))


def test_a_clean_file_reaches_the_engines_as_pandas_reads_it():
    """The values, types, columns and row order the fits had before 0.12.4."""
    import pandas as pd
    from weekly_files import F, fake_meridian, meridian_config
    from rapid_mmm import meridian_export, pymc_export
    path = F / "weekly.csv"
    pd.testing.assert_frame_equal(
        pymc_export._read_frame(config(path, True))[0],
        pd.read_csv(path, parse_dates=["date"]).rename(columns=config(path, True)["channel_columns"]))
    with fake_meridian() as given, pytest.raises(Exception, match="^$"):
        meridian_export.build_model(meridian_config(path, True))
    pd.testing.assert_frame_equal(given["df"], pd.read_csv(path))


@pytest.mark.parametrize("base", BASES)
def test_the_clean_file_is_read_as_it_is(tmp_path, base):
    """Nothing is rewritten when nothing is wrong, so a clean file's fit
    can't move."""
    path = tmp_path / "weekly.csv"
    path.write_text(as_csv(BASES[base]), encoding="utf-8", newline="")
    table = look(find(tmp_path / "c.json", path), roles(config(path, base == "by region")))
    assert not table.problems and not table.changed and table.text == as_csv(BASES[base])
    expect(path, base == "by region", SAME)
