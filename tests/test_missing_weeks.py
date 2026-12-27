"""A weekly file with missing weeks is refused by every engine (issue 120).

Robyn and the ARIMA benchmark added up the regions that were there, and
PyMC-Marketing fitted the holes as weeks with no sales.
"""

import csv
import json
import shutil
import sys
import types
from pathlib import Path

import pytest

from rapid_mmm import arima_benchmark, hb_export, missing_weeks
from rapid_mmm import meridian_export as mx
from rapid_mmm import robyn_export as rx
from rapid_mmm.errors import MissingExtra, UserValueError
from rapid_mmm.export_common import spend_range_fields
from rapid_mmm.results import MMMResults

DATA = Path(__file__).resolve().parents[1] / "data"
F = DATA / "business_f"
with open(F / "weekly.csv", newline="", encoding="utf-8") as _f:
    ROWS = list(csv.DictReader(_f))
DATES = sorted({r["date"] for r in ROWS})
REGION = "on_toronto"
HOLE = set(DATES[10:20])


def in_hole(r):
    return r["geo"] == REGION and r["date"] in HOLE


def write(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    return path


def config(name, path, **changes):
    c = json.loads((F / "configs" / f"{name}.json").read_text(encoding="utf-8"))
    return {**c, "csv_path": str(path), "experiments": False, **changes}


def robyn(path, **changes):
    return sum(r["revenue"] for r in rx.read_national(config("robyn_f", path, **changes))[0])


def arima(path, **changes):
    return sum(arima_benchmark.read_series(config("robyn_f", path, **changes))["y"])


def hb(path, **changes):
    panel = hb_export.read_panel(hb_export.parse_hb_config(config("hb", path, **changes)))
    return sum(map(sum, panel["y"]))


def pymc(path, **changes):
    pytest.importorskip("pandas")
    from rapid_mmm import pymc_export
    return float(pymc_export._read_frame(config("pymc", path, **changes))[0]["revenue"].sum())


ENGINES = {"Robyn": robyn, "ARIMA": arima, "hb": hb, "PyMC-Marketing": pymc}


def test_without_pymc_marketing_the_file_is_still_checked_and_the_fit_still_stops(tmp_path, monkeypatch):
    from rapid_mmm import pymc_export

    def missing(extra, for_what):
        raise MissingExtra(what=f"{for_what} needs the {extra} extra.", why="made up", next_step="made up", extra=extra)

    monkeypatch.setattr(pymc_export, "require_extra", missing)
    with pytest.raises(UserValueError, match="10 geo-weeks are missing in on_toronto"):
        pymc_export.fit(config("pymc", write(tmp_path / "weekly.csv", [r for r in ROWS if not in_hole(r)])))
    # The next step in each, so neither can pass by stopping further on.
    for step in ("check_config", "pymc_prior_check_for"):
        monkeypatch.setattr(pymc_export.regions if step == "check_config" else pymc_export, step,
                            lambda *a, **k: pytest.fail("went on without the extra"))
    for go in (pymc_export.fit, pymc_export.prior_check_report):
        with pytest.raises(MissingExtra):
            go(config("pymc", F / "weekly.csv"))
    monkeypatch.setattr(pymc_export, "find_spec", lambda name: None)      # nor pandas
    with pytest.raises(MissingExtra):
        pymc_export._read_frame(config("pymc", F / "weekly.csv"))


@pytest.mark.parametrize("engine", ENGINES)
def test_a_whole_file_is_read_in_full(engine):
    assert ENGINES[engine](F / "weekly.csv") == pytest.approx(sum(float(r["revenue"]) for r in ROWS), rel=1e-9)


@pytest.mark.parametrize("engine", ENGINES)
def test_missing_region_weeks_are_refused_with_the_region_and_the_weeks(tmp_path, engine):
    path = write(tmp_path / "weekly.csv", [r for r in ROWS if not in_hole(r)])
    with pytest.raises(UserValueError) as e:
        ENGINES[engine](path)
    assert "10 geo-weeks are missing in on_toronto (for on_toronto: 2023-03-13, 2023-03-20, 2023-03-27 and 7 more)" in e.value.what
    assert "fit it again" in e.value.next_step


@pytest.mark.parametrize("engine", ENGINES)
def test_weeks_missing_from_every_region_are_refused_with_the_gap(tmp_path, engine):
    path = write(tmp_path / "weekly.csv", [r for r in ROWS if r["date"] not in DATES[50:58]])
    with pytest.raises(UserValueError) as e:
        ENGINES[engine](path)
    assert f"8 weeks missing from every region; the first gap is between {DATES[49]} and {DATES[58]}" in e.value.what


@pytest.mark.parametrize("engine, column", [
    (e, c) for e in ("Robyn", "ARIMA", "PyMC-Marketing") for c in ("revenue", "tv_spend", "price")
    if (e, c) != ("ARIMA", "tv_spend")])       # the benchmark doesn't read spend
def test_an_empty_cell_is_refused_and_never_read_as_zero(tmp_path, engine, column):
    path = write(tmp_path / "weekly.csv", [{**r, column: ""} if in_hole(r) else r for r in ROWS])
    row = 2 + next(i for i, r in enumerate(ROWS) if in_hole(r))
    with pytest.raises(UserValueError) as e:
        ENGINES[engine](path)
    assert f"the {column} column has an empty cell (row {row}, counting the header as row 1)" in e.value.what


def national(rows):
    out = {}
    for r in rows:
        d = out.setdefault(r["date"], {"date": r["date"]})
        for c in r.keys() - {"date", "geo"}:
            d[c] = float(d.get(c, 0)) + float(r[c])
    return list(out.values())


@pytest.mark.parametrize("engine", ENGINES)
def test_national_data_is_read_and_a_gap_is_refused(tmp_path, engine):
    rows = national(ROWS)
    keys = {"geo_column": None}
    total = ENGINES[engine](write(tmp_path / "whole.csv", rows), **keys)
    assert total == pytest.approx(sum(float(r["revenue"]) for r in ROWS), rel=1e-9)
    with pytest.raises(UserValueError, match="1 week missing; the first gap"):
        ENGINES[engine](write(tmp_path / "gap.csv", rows[:30] + rows[31:]), **keys)


def test_a_regional_file_read_as_national_needs_the_same_rows_every_week(tmp_path):
    path = write(tmp_path / "weekly.csv", [r for r in ROWS if not in_hole(r)])
    with pytest.raises(UserValueError, match="most weeks have 12 rows, but 2023-03-13.* have a different number"):
        robyn(path, geo_column=None)
    assert robyn(F / "weekly.csv", geo_column=None) == pytest.approx(robyn(F / "weekly.csv"))


@pytest.mark.parametrize("engine", ENGINES)
def test_a_region_written_with_a_stray_space_is_refused(tmp_path, engine):
    path = write(tmp_path / "weekly.csv", [{**r, "geo": REGION + " "} if in_hole(r) else r for r in ROWS])
    with pytest.raises(UserValueError, match="written in more than one way: 'on_toronto', 'on_toronto '"):
        ENGINES[engine](path)


@pytest.mark.parametrize("engine", ["Robyn", "ARIMA"])
def test_a_week_with_one_of_its_rows_missing_or_repeated_is_refused(tmp_path, engine):
    """Two rows for each region and week (two sales channels), one absent."""
    twice = [r for r in ROWS for _ in range(2)]
    assert ENGINES[engine](write(tmp_path / "two.csv", twice)) == pytest.approx(2 * ENGINES[engine](F / "weekly.csv"))
    first = ROWS[0]
    for name, rows in (("absent", twice[1:]), ("repeated", [first, *ROWS])):
        with pytest.raises(UserValueError, match=f"for {first['geo']}, but {first['date']} has a different number"):
            ENGINES[engine](write(tmp_path / f"{name}.csv", rows))


@pytest.mark.parametrize("engine", ["Robyn", "ARIMA", "hb", "PyMC-Marketing"])
@pytest.mark.parametrize("value", ["nan", "inf"])
def test_a_cell_that_is_not_a_finite_number_is_refused(tmp_path, engine, value):
    path = write(tmp_path / "weekly.csv", [{**r, "revenue": value} if r is ROWS[4] else r for r in ROWS])
    with pytest.raises(UserValueError, match="the revenue column has .*row 6"):
        ENGINES[engine](path)


def test_a_region_column_the_file_lacks_is_named(tmp_path):
    with pytest.raises(UserValueError, match="has no column 'region'"):
        missing_weeks.check_file(F / "weekly.csv", "date", "region")
    with pytest.raises(UserValueError, match="no column 'region'"):
        pymc(F / "weekly.csv", geo_column="region")


def test_pymc_marketing_finds_missing_weeks_whatever_the_date_form(tmp_path):
    """pandas reads dates the other engines refuse."""
    def other(rows):
        return [{**r, "date": "{1}/{2}/{0}".format(*r["date"].split("-"))} for r in rows]
    assert pymc(write(tmp_path / "whole.csv", other(ROWS))) == pytest.approx(pymc(F / "weekly.csv"))
    with pytest.raises(UserValueError, match="8 weeks missing from every region"):
        pymc(write(tmp_path / "gap.csv", other([r for r in ROWS if r["date"] not in DATES[50:58]])))
    with pytest.raises(UserValueError, match="10 geo-weeks are missing in on_toronto"):
        pymc(write(tmp_path / "hole.csv", other([r for r in ROWS if not in_hole(r)])))


def test_long_dates_and_dates_with_a_time_are_told_apart(tmp_path):
    for days in (["September 2, 2024", "September 9, 2024"], ["2024-09-02 00:00:00", "2024-09-09 00:00:00"]):
        missing_weeks.check_file(write(tmp_path / "d.csv", [{"date": d, "y": 1} for d in days]), "date")
    gap = write(tmp_path / "t.csv", [{"date": f"{d} 00:00:00", "y": 1} for d in DATES[:4] + DATES[5:9]])
    with pytest.raises(UserValueError, match="1 week missing"):
        missing_weeks.check_file(gap, "date")


def test_meridian_refuses_before_its_loader_reads_the_file(tmp_path, monkeypatch):
    """Meridian stops on such a file by itself; this one names the region."""
    pytest.importorskip("pandas")
    load = types.ModuleType("meridian.data.load")

    def loader(**kw):
        raise AssertionError("the file reached Meridian")
    load.CoordToColumns, load.DataFrameDataLoader = lambda **kw: kw, loader
    data, model = types.ModuleType("meridian.data"), types.ModuleType("meridian.model")
    data.load, model.model, model.spec = load, object(), object()
    for name, mod in {"meridian": types.ModuleType("meridian"), "meridian.data": data,
                      "meridian.data.load": load, "meridian.model": model}.items():
        monkeypatch.setitem(sys.modules, name, mod)
    monkeypatch.setattr(mx, "require_extra", lambda *a: None)
    cfg = {"coord_to_columns": {"time": "date", "geo": "geo", "kpi": "revenue", "media": ["tv_spend"],
                                "media_spend": ["tv_spend"]}}
    path = write(tmp_path / "weekly.csv", [r for r in ROWS if not in_hole(r)])
    with pytest.raises(UserValueError, match="10 geo-weeks are missing in on_toronto"):
        mx.build_model({**cfg, "csv_path": str(path)})
    gap = write(tmp_path / "gap.csv", [r for r in ROWS if r["date"] not in DATES[50:58]])
    with pytest.raises(UserValueError, match="8 weeks missing from every region"):
        mx.build_model({**cfg, "csv_path": str(gap)})
    whole = write(tmp_path / "national.csv", national(ROWS))
    for path in (F / "weekly.csv", whole):                              # a whole file goes on
        with pytest.raises(AssertionError, match="reached Meridian"):
            mx.build_model({**cfg, "csv_path": str(path)})


def test_dates_that_are_not_weekly_are_left_to_the_data_check(tmp_path):
    def file(days):
        return write(tmp_path / "d.csv", [{"date": d, "y": 1} for d in days])
    missing_weeks.check_file(file(["2024-01-31", "2024-02-29", "2024-03-31"]), "date")      # monthly
    missing_weeks.check_file(file(["01/02/2024", "15/02/2024", "22/02/2024"]), "date")      # not YYYY-MM-DD
    # A week dated a day late isn't a missing week.
    missing_weeks.check_file(file(["2024-01-01", "2024-01-08", "2024-01-16", "2024-01-22", "2024-01-29"]), "date")
    missing_weeks.check_file(file(["2024-01-01"]), "other")


# --- exports made before the check ------------------------------------------

def old_export(tmp_path, engine, rows, name="fit"):
    """Business F's PyMC-Marketing export, as if it had been fitted on ``rows``."""
    path = write(tmp_path / f"{name}.csv", rows)
    out = tmp_path / name
    shutil.copytree(F / "pymc_fit", out)
    info = json.loads((out / "model_info.json").read_text(encoding="utf-8"))
    info |= {"engine": engine, **spend_range_fields(config("pymc", path))}
    (out / "model_info.json").write_text(json.dumps(info), encoding="utf-8")
    return MMMResults.load(out).model_health()


@pytest.mark.parametrize("engine", ["Robyn 3.12.1", "PyMC-Marketing 1.6.0"])
def test_an_older_export_says_that_its_data_had_missing_region_weeks(tmp_path, engine):
    bad = old_export(tmp_path, engine, [r for r in ROWS if not in_hole(r)], "short")
    said = [w for w in bad["warnings"] if w.startswith("Weeks per region")]
    assert len(said) == 1 and "10 region-weeks had no row" in said[0] and "(on_toronto)" in said[0]
    assert bad["verdict"] != "Healthy"
    good = old_export(tmp_path, engine, ROWS, "whole")
    assert not [c for c in good["checks"] if c["name"] == missing_weeks.CHECK]


GAPPY = [r for r in ROWS if r["date"] not in DATES[50:58]]


@pytest.mark.parametrize("fit, engine", [("pymc_fit", "PyMC-Marketing 1.6.0"), ("hb_fit", "rapid-mmm hb (PyMC 6.4.0)")])
def test_an_older_export_says_that_weeks_were_missing_from_every_region(tmp_path, fit, engine):
    shutil.copytree(F / fit, tmp_path / fit)
    path = tmp_path / fit / "model_info.json"
    info = json.loads(path.read_text(encoding="utf-8"))
    assert info["engine"].split()[0] == engine.split()[0]
    path.write_text(json.dumps({**info, "period_weeks": info["period_weeks"] - 8}), encoding="utf-8")
    health = MMMResults.load(tmp_path / fit).model_health()
    assert [w for w in health["warnings"] if "had 8 weeks missing from its period" in w]
    assert health["verdict"] != "Healthy"


def test_an_older_robyn_export_shows_a_gap_unless_it_held_weeks_out(tmp_path):
    cfg = config("robyn_f", write(tmp_path / "gap.csv", GAPPY))
    info = {"engine": "Robyn 3.12.1", "period": f"{DATES[0]}/{DATES[-1]}", "period_weeks": len(DATES)}
    assert missing_weeks.lost_weeks({**info, **spend_range_fields({**cfg, "holdout": None})}) == 8
    held = {**cfg, "holdout": {"dates": [[DATES[-13], DATES[-1]]]}}
    assert missing_weeks.lost_weeks({**info, **spend_range_fields(held)}) == 0      # can't tell


def test_weeks_held_out_mid_period_are_not_a_gap():
    """hb's exports from 0.10 and 0.11 counted the training weeks only."""
    info = {"engine": "rapid-mmm hb", "period": f"{DATES[0]}/{DATES[19]}", "period_weeks": 16}
    held = {"dates": [[DATES[8], DATES[11]]]}
    assert missing_weeks.lost_weeks(info) == 4
    assert missing_weeks.lost_weeks({**info, "health": {"holdout_window": held}}) == 0


def test_monthly_data_has_no_missing_weeks():
    assert missing_weeks.lost_weeks({"engine": "hb", "period": "2023-01-01/2024-12-01", "period_weeks": 24}) == 0


def test_no_committed_export_is_marked():
    seen = 0
    for path in DATA.rglob("model_info.json"):
        info = json.loads(path.read_text(encoding="utf-8"))
        assert missing_weeks.lost_weeks(info) == 0 and not missing_weeks.short_regions(info), path
        health = info.get("health") or {}
        assert missing_weeks.with_check(info, health) == health, path
        seen += 1
    assert seen > 10


SHORT = {"engine": "Robyn 3.12.1", "spend_range": {"tv": {"weeks": 10}}, "spend_range_geo": {"a": {"tv": {"weeks": 9}}}}


def test_a_pass_becomes_a_review_and_a_failure_stays():
    out = missing_weeks.with_check(SHORT, {"status": "PASS", "summary": "All checks passed.", "checks": []})
    assert out["status"] == "REVIEW" and out["summary"].startswith("Passed with reviews: 1 region-week had no row")
    out = missing_weeks.with_check(SHORT, {"status": "FAIL", "summary": "Failed: x", "checks": []})
    assert out["status"] == "FAIL" and out["summary"] == "Failed: x" and out["checks"][0]["status"] == "REVIEW"
    assert missing_weeks.with_check({**SHORT, "engine": "hb"}, {"status": "PASS"}) == {"status": "PASS"}


@pytest.mark.parametrize("health", [{}, {"notes": ["x"]}])
def test_unknown_health_stays_unknown(health):
    """A mark would read as "passed with reviews" and let the model into the grades."""
    assert missing_weeks.with_check(SHORT, health) == health


def test_sampler_numbers_without_a_status_are_marked():
    """model_health judges such a block, and could call it healthy."""
    out = missing_weeks.with_check(SHORT, {"max_r_hat": 1.0, "divergences": 0, "draws": 4000, "min_ess_bulk": 900})
    assert missing_weeks.marked(out)


def test_an_empty_yes_no_cell_is_refused(tmp_path):
    """pandas reads such a column as text, not numbers."""
    rows = [{**r, "price": "" if i == 4 else "TRUE"} for i, r in enumerate(ROWS)]
    with pytest.raises(UserValueError, match="the price column has an empty cell .row 6"):
        pymc(write(tmp_path / "weekly.csv", rows))


def late(first):
    """Business F with some regions opening at a later week."""
    return [r for r in ROWS if r["date"] >= first.get(r["geo"], "")]


def test_a_region_that_opened_partway_gets_a_way_through(tmp_path):
    with pytest.raises(UserValueError) as e:
        missing_weeks.check_file(write(tmp_path / "a.csv", late({REGION: DATES[26]})), "date", "geo")
    said = e.value.next_step
    assert said.startswith(f"if {REGION} didn't exist before {DATES[26]}, leave the region out, "
                           f"or start the file at {DATES[26]} for every region.")
    assert "Don't add the weeks before a launch with zero sales" in said
    # both ways through work
    for rows in ([r for r in ROWS if r["geo"] != REGION], [r for r in ROWS if r["date"] >= DATES[26]]):
        missing_weeks.check_file(write(tmp_path / "b.csv", rows), "date", "geo")


def test_two_regions_that_opened_partway_start_at_the_later_one(tmp_path):
    other = next(r["geo"] for r in ROWS if r["geo"] != REGION)
    rows = late({REGION: DATES[26], other: DATES[40]})
    with pytest.raises(UserValueError) as e:
        missing_weeks.check_file(write(tmp_path / "a.csv", rows), "date", "geo")
    assert f"{REGION}: {DATES[26]}" in e.value.next_step and f"{other}: {DATES[40]}" in e.value.next_step
    assert f"start the file at {DATES[40]} for every region" in e.value.next_step
    missing_weeks.check_file(write(tmp_path / "b.csv", [r for r in ROWS if r["date"] >= DATES[40]]), "date", "geo")


@pytest.mark.parametrize("gone", [slice(10, 20), slice(-5, None)])
def test_other_missing_weeks_arent_called_a_launch(tmp_path, gone):
    rows = [r for r in ROWS if not (r["geo"] == REGION and r["date"] in DATES[gone])]
    with pytest.raises(UserValueError) as e:
        missing_weeks.check_file(write(tmp_path / "a.csv", rows), "date", "geo")
    assert e.value.next_step.startswith("add the missing rows")


def test_a_launch_isnt_read_from_dates_that_dont_sort(tmp_path):
    form = {d: f"{d[8:]}/{d[5:7]}/{d[:4]}" for d in DATES}
    early = set(sorted(form.values())[:3])          # first as text, from different months
    rows = [{**r, "date": form[r["date"]]} for r in ROWS
            if not (r["geo"] == REGION and form[r["date"]] in early)]
    with pytest.raises(UserValueError) as e:
        missing_weeks.check_file(write(tmp_path / "a.csv", rows), "date", "geo")
    assert "didn't exist before" not in e.value.next_step


def test_the_message_is_in_french_on_a_french_page():
    from rapid_mmm import i18n
    from rapid_mmm.known_text import known
    gap = {"engine": "hb", "period": f"{DATES[0]}/{DATES[-1]}", "period_weeks": 148}
    texts = [c["message"] for i in (SHORT, gap)
             for c in missing_weeks.with_check(i, {"status": "PASS"})["checks"]]
    with i18n.use("fr"):
        short, weeks = (known(x) for x in texts)
    assert "1 semaine-région n'avait aucune ligne" in short and "(a)" in short
    assert "Si une région a ouvert en cours de période, retirez-la" in short
    assert "Il manque 8 semaines à la période" in weeks


@pytest.mark.parametrize("lang, said", [("en", "Missing weeks"), ("fr", "Semaines manquantes")])
def test_the_client_report_names_the_model(tmp_path, lang, said):
    pytest.importorskip("pandas")
    from rapid_mmm.report import build_report
    root = tmp_path / "f"
    shutil.copytree(F, root)
    path = root / "pymc_fit" / "model_info.json"
    info = json.loads(path.read_text(encoding="utf-8"))
    info |= spend_range_fields(config("pymc", write(tmp_path / "short.csv", [r for r in ROWS if not in_hole(r)])))
    run = root / "report_2026-12-23.json"

    def notes():
        (a17,) = [s for s in build_report(run, lang=lang).slides if s.kicker.startswith("A17")]
        return [n for n in a17.footnotes if n.startswith(said)]
    if lang == "en":
        assert not notes()
    path.write_text(json.dumps(info), encoding="utf-8")
    (note,) = notes()
    assert "PyMC-Marketing" in note and "Meridian" not in note
