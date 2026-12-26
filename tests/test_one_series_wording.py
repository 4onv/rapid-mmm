"""Data with one region, or no region column, never read as if they had
several: "from week to week while on air", not "within regions" (0.12.3).

Two stand-in businesses are made from business F by adding its regions
together: one file with no region column, one whose region column holds only
"Canada". Search runs two weeks in three at one level and social follows TV,
so the grades give the sentences that used to name regions. The report's HTML
is scanned as drawn; the PDF and PowerPoint draw the same laid-out slides.
"""

from __future__ import annotations

import csv
import html
import json
import re
import shutil

import pytest

pd = pytest.importorskip("pandas")

from dashboard_helpers import ROOT, embedded, node, read_page  # noqa: E402,F401  (node is a fixture)
from rapid_mmm import dashboard, diagnose, grades, grading  # noqa: E402
from rapid_mmm.errors import UserValueError  # noqa: E402
from rapid_mmm.export_common import stamp_fingerprint  # noqa: E402
from rapid_mmm.report import build_report  # noqa: E402
from rapid_mmm.report.appendix import _footnotes_for  # noqa: E402
from rapid_mmm.report.business import Facts  # noqa: E402
from rapid_mmm.report.data import load  # noqa: E402
from rapid_mmm.report.html import render_html  # noqa: E402
from rapid_mmm.report.model import texts  # noqa: E402

F = ROOT / "data" / "business_f"
LANGS = ("en", "fr")
REGION = re.compile(r"r[ée]gion|\bgeos?\b|\bzones?\b|canada", re.I)
# What may still name regions: a test compares regions, so advice about one
# does, and says that this data can't show it.
ADVICE = {
    "en": ("run a geo test on", "Run a geo test on", "(for example a geo holdout)",
           "the run has no weekly data by region", "a test needs at least four regions",
           "Size the test on weekly data, by enough regions, before funding it."),
    "fr": ("l'analyse n'a pas de données hebdomadaires par région", "un test demande au moins quatre régions",
           "Dimensionner le test sur des données hebdomadaires, avec assez de régions, avant de le financer."),
}


def _cut(path, kind: str) -> list[dict]:
    """One export file's rows for the whole country."""
    with open(path, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if "geo" not in rows[0]:
        return rows
    rows = [r for r in rows if not r["geo"]]
    if kind == "one region":
        return rows + [{**r, "geo": "Canada"} for r in rows]
    return [{k: v for k, v in r.items() if k != "geo"} for r in rows]


def _json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def make(folder, kind: str):
    folder.mkdir(parents=True)
    df = pd.read_csv(F / "weekly.csv")
    how = {c: "mean" if c in ("price", "holiday") else "sum" for c in df.columns if c not in ("date", "geo")}
    one = df.groupby("date", as_index=False).agg(how)
    # On and off air at one level: its spend changes from week to week, but not while on air.
    one["search_spend"] = one["search_spend"].mean() * 1.5 * (one.index % 3 != 2)
    one["social_spend"] = one["tv_spend"] * one["social_spend"].sum() / one["tv_spend"].sum()
    if kind == "one region":
        one.insert(1, "geo", "Canada")
    one.to_csv(folder / "weekly.csv", index=False, lineterminator="\n")

    def config(source, target):
        c = _json(F / source)
        if kind == "national":
            c.pop("geo_column")
        _write(folder / target, c)
    config("diagnosis/config.json", "diagnosis/config.json")
    for e in ("hb", "pymc"):
        config(f"configs/{e}.json", f"configs/{e}.json")
        info = _json(F / f"{e}_fit" / "model_info.json")
        for k in ("geos", "spend_range_geo", "fit_identity"):
            info.pop(k, None)
        if "geo" in info["health"]["fit"]:         # one region: exporters write the national figures twice
            info["health"]["fit"]["geo"] = info["health"]["fit"]["national"]
        if kind == "one region" and e == "hb":
            info["geos"] = {"Canada": {k: info[k] for k in ("total_outcome", "baseline_outcome")}}
        _write(folder / f"{e}_fit" / "model_info.json", info)
        for name in ("channel_summary", "response_curves", "response_curve_draws", "holdout_predictions"):
            rows = _cut(F / f"{e}_fit" / f"{name}.csv", kind)
            with open(folder / f"{e}_fit" / f"{name}.csv", "w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
                w.writeheader()
                w.writerows(rows)
        shutil.copy(F / f"{e}_fit" / "prior_check.json", folder / f"{e}_fit")
        stamp_fingerprint(folder / f"{e}_fit", folder / "weekly.csv")
    g = _json(F / "grading.json")
    g["models"].pop("meridian_fit")
    _write(folder / "grading.json", g)
    run = _json(F / "report_2026-12-23.json")
    run["models"].pop("meridian_fit")
    _write(folder / "report.json", {**run, "client": "Business One", "about": "one series", "grades": "grades.json"})
    grading.grade_models(dataset=str(folder), out_dir=str(folder))
    return folder


@pytest.fixture(scope="module")
def made(tmp_path_factory):
    """Both stand-ins, graded once."""
    root = tmp_path_factory.mktemp("series")
    return {kind: make(root / kind.replace(" ", "_"), kind) for kind in ("national", "one region")}


@pytest.fixture(scope="module", params=["national", "one region"])
def folder(request, made):
    return made[request.param]


@pytest.fixture(scope="module")
def decks(folder):
    return {lang: build_report(folder / "report.json", lang) for lang in LANGS}


def named(found, lang: str) -> list[str]:
    """The texts that name a region outside the advice about tests."""
    out = []
    for text in found:
        # A sentence broken over two lines or spaced as French is, on one line.
        left = re.sub(r"\s+", " ", str(text))
        for said in ADVICE[lang]:
            left = left.replace(said, "")
        if m := REGION.search(left):
            out.append(left[max(0, m.start() - 80):m.end() + 80])
    return out


def everything(x):
    if isinstance(x, dict):
        x = x.values()
    elif isinstance(x, str):
        return [x]
    elif not isinstance(x, (list, tuple)):
        return []
    return [t for v in x for t in everything(v)]


# ------------------------------------------------------------- the grades

def test_the_grades_say_from_week_to_week(folder):
    g = _json(folder / "grades.json")
    assert g["flagged_pairs"] and all(REGION.search(why) is None for *_, why in g["flagged_pairs"])
    assert re.fullmatch(r"r 1\.00 after carryover", g["flagged_pairs"][0][2])
    q = g["models"]["hb_fit"]["channels"]["search"]["questions"]["data"]
    assert q["reason"] == "its spend barely varies from week to week while on air"
    assert "On air in 67% of weeks; spend varies 0% from week to week while on air" in q["evidence"]
    assert q["fix"] == "Vary its spend more over time, or run a test."
    assert g["headline"]["search"]["next_step"] == q["fix"]
    assert "within" not in json.dumps([m["channels"][c]["questions"]["data"]
                                       for m in g["models"].values() for c in m["channels"]])
    assert "by region" not in json.dumps(g), "a step that varies spend by region"
    assert grades.fix_routes([g["headline"]["search"]["raise_grade"]["action"]], "search") == {grades.ROUTE_VARIATION}
    # Beside a second engine, the step joins as today's does.
    for vary in (grades.FIX_VARIATION, grades.FIX_VARIATION_ONE_SERIES):
        assert grades.action_text({"action": grades.FIX_SECOND_MODEL, "also_needed": [vary]}) == \
            grades.SECOND_THEN_SPEND


def test_no_letter_or_figure_depends_on_the_region_column(made):
    """The same series with no region column, and with one region in it."""
    a, b = (_json(made[k] / "grades.json") for k in ("national", "one region"))
    assert a["headline"] == b["headline"]
    for g in (a, b):
        for m in g["models"].values():
            m.pop("data_fingerprint")       # two files
    assert a["models"] == b["models"]


def test_two_regions_or_more_keep_their_words():
    """The same facts from data with regions: today's sentences, unchanged."""
    pair = {"a": "tv", "b": "social", "after_carryover": {"within_geo": 0.8}, "regions_cannot_separate": True}
    assert grading.flagged_pair(pair, {}) == ("r 0.80 within regions after carryover, and the regions can't "
                                              "separate it")
    assert "from week to week" not in json.dumps(_json(F / "grades.json"))
    flags = grading.data_flags(diagnose.diagnose(F / "diagnosis" / "config.json"))
    assert not any(f["one_series"] for f in flags.values())


# ------------------------------------------------------------- the report

@pytest.mark.parametrize("lang", LANGS)
def test_no_slide_names_a_region_the_data_dont_have(decks, lang):
    said = texts([vars(s) for s in decks[lang].slides])
    assert len(said) > 500 and named(said, lang) == []
    # As drawn: the renderer writes some words itself. A line of text is one
    # element, so a sentence is read across the lines of its slide.
    drawn = [" ".join(html.unescape(x) for x in re.findall(r">([^<>]+)<", slide))
             for slide in re.findall(r"<section.*?</section>", render_html(decks[lang]), re.S)]
    assert len(drawn) == len(decks[lang].slides) and named(drawn, lang) == []


@pytest.mark.parametrize("lang, said", [
    ("en", ("Its spend barely varies from week to week while on air",
            "spend varies 45% from week to week while on air", "vary its spend more over time, or run a test",
            "BUDGET SCENARIOS", "A7 · SCENARIOS · BY CHANNEL")),
    ("fr", ("ses dépenses varient à peine d'une semaine de diffusion à l'autre",
            "% d'une semaine de diffusion à l'autre", "faire varier davantage ses dépenses dans le temps, ou lancer un test",
            "SCÉNARIOS DE BUDGET", "A7 · SCÉNARIOS · PAR CANAL"))])
def test_the_slides_say_it_the_new_way(decks, lang, said):
    all_ = " | ".join(texts([vars(s) for s in decks[lang].slides]))
    for s in said:
        assert s.lower() in all_.lower(), s


def test_a_channels_page_draws_its_weekly_spend(decks):
    """National data drew an empty chart under "Weekly spend, all regions"."""
    dives = [s for s in decks["en"].slides if s.kind == "deepdive"]
    assert dives
    for s in dives:
        assert s.data["weekly_title"] == "Weekly spend" and s.data["weekly_legend"] == []
        assert [len(line["y"]) for line in s.data["weekly"]["series"]] == [156]


def test_spend_levels_are_the_same_on_both_slides(decks):
    """Dropping the one region took the count off the channel's page."""
    slides = decks["en"].slides
    table = next(s for s in slides if s.headline_rule == "a16.pairs_explain_grades")
    counted = {r["cells"][0]["t"]: r["cells"][2]["t"] for r in table.data["rows"]}
    assert counted and all(v.isdigit() for v in counted.values())
    for name, levels in counted.items():
        page = next(s for s in slides if s.kind == "deepdive" and s.headline.startswith(name))
        assert next(k for k in page.data["kpis"] if k[0] == "Weeks on air")[2] == f"{levels} distinct spend levels"


def test_a_limit_on_the_one_region_isnt_a_regional_split(folder):
    f = Facts(load(folder / "report.json"))

    class Scenarios:
        class constraints:
            uses_funnel, regions = False, {"Canada": {"max": 1.0}}
    f._scen = Scenarios
    assert _footnotes_for(f) == []


def test_grades_written_before_read_the_new_way(folder, tmp_path):
    """A grades file from 0.12.2 says "within regions" of one region too; the
    report reads the data, so it doesn't repeat it."""
    old = tmp_path / "old"
    shutil.copytree(folder, old)
    text = (old / "grades.json").read_text(encoding="utf-8")
    for new, was in (("its spend barely varies from week to week while on air", "its spend barely varies within regions"),
                     ("Its spend barely varies from week to week while on air", "Its spend barely varies within regions"),
                     (grades.FIX_VARIATION_ONE_SERIES, grades.FIX_VARIATION)):
        assert new in text
        text = text.replace(new, was)
    text = re.sub(r',\s*"one_series": true|"one_series": true,\s*', "", text)
    assert "one_series" not in text
    (old / "grades.json").write_text(text, encoding="utf-8")
    deck = build_report(old / "report.json", "en")
    assert named(texts([vars(s) for s in deck.slides]), "en") == []


def test_one_series_is_read_from_the_data(made):
    alone = {"weekly_data": None, "grades": None}
    for kind, folder in made.items():
        run = folder / "report.json"
        assert load(run).one_series is True
        assert load(run, {"weekly_data": None}).one_series is True          # from the grades
        # From the export with one region; national exports don't say either way.
        assert load(run, alone).one_series is (kind == "one region")
    # The region's label is still a known name, and a wrong one still stops the report.
    run = made["one region"] / "report.json"
    assert load(run, {**alone, "region_labels": {"Canada": "All of Canada"}}).one_series is True
    with pytest.raises(UserValueError, match="region_labels names a region"):
        load(run, {**alone, "region_labels": {"Kanada": "All of Canada"}})
    for kept in ({}, {"weekly_data": None}, alone):
        assert load(F / "report_2026-12-23.json", kept).one_series is False


def test_the_spend_record_counts_as_regions(made, tmp_path):
    """0.12.3 exports list the data's regions even without regional results:
    one is one series, and one regional result among several isn't, so that
    result is kept. Nor are two models that each name a different region."""
    alone = {"weekly_data": None, "grades": None}
    cases = (("one", "national", ["Canada"], ["Canada"], True, 0),
             # Only hb has regional results in this stand-in.
             ("several", "one region", ["Canada", "Quebec"], ["Canada", "Quebec"], False, 1),
             ("different", "national", ["Canada"], ["Quebec"], False, 0))
    for case, kind, hb, pymc, one, kept in cases:
        copy = tmp_path / case
        shutil.copytree(made[kind], copy)
        for e, names in (("hb", hb), ("pymc", pymc)):
            path = copy / f"{e}_fit" / "model_info.json"
            info = _json(path)
            info["spend_range_geo"] = {n: info["spend_range"] for n in names}
            _write(path, info)
        inp = load(copy / "report.json", alone)
        assert inp.one_series is one, case
        assert {k: len(m.results.geos) for k, m in inp.models.items()} == {"hb_fit": kept, "pymc_fit": 0}, case


# ------------------------------------------------------------- the dashboard

@pytest.mark.parametrize("lang", LANGS)
def test_no_page_text_names_a_region_the_data_dont_have(folder, node, tmp_path, lang):  # noqa: F811
    page = dashboard.build(None, tmp_path, run=folder / "report.json", langs=[lang])
    assert "geos" not in embedded(page)               # no region to pick: the page is the whole country
    got = read_page(node, page, f"?lang={lang}")
    assert named(everything(got), lang) == []
