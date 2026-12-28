"""A model whose fit figures are missing is never called healthy (issue 121).

A one-week holdout has no R², and an export can lack its fit figures
altogether. Both read "Healthy" on the dashboard and in the client report.
"""

import json
import shutil
from pathlib import Path

import pytest
from dashboard_helpers import node, read_page  # noqa: F401

from rapid_mmm import health_rules as hr
from rapid_mmm import missing_weeks
from rapid_mmm.export_common import fit_stats
from rapid_mmm.results import MMMResults

DATA = Path(__file__).resolve().parents[1] / "data"
F = DATA / "business_f"
ONE_WEEK = fit_stats([4.0e6], [3.9e6])          # MAPE 2.5%, no R²


def info_of(folder):
    return json.loads((folder / "model_info.json").read_text(encoding="utf-8"))


def damage(health, case):
    """As 0.12.3 and earlier wrote it: a pass, or no check at all."""
    health = json.loads(json.dumps(health))
    checks = [c for c in health["checks"] if c["name"] != hr.GOODNESS]
    if case == "one week":
        health["fit"]["national"]["test"] = dict(ONE_WEEK)
        checks.append({"name": hr.GOODNESS, "status": "PASS", "channels": [],
                       "message": "Holdout fit metrics incomplete."})
    else:
        health.pop("fit")
    return {**health, "checks": checks, "status": "PASS", "summary": "All checks passed."}


def damaged(root, fit, case):
    info = info_of(root / fit)
    info["health"] = damage(info["health"], case)
    (root / fit / "model_info.json").write_text(json.dumps(info), encoding="utf-8")
    return MMMResults.load(root / fit)


SAYS = {"one week": "Goodness of fit not assessed: the holdout has no R².",
        "none": "Goodness of fit not assessed: the export records no fit figures."}


@pytest.mark.parametrize("case", SAYS)
@pytest.mark.parametrize("fit", ["hb_fit", "pymc_fit", "meridian_fit", "robyn_fit"])
def test_an_export_with_missing_figures_is_not_healthy(tmp_path, fit, case):
    shutil.copytree(F / fit, tmp_path / fit)
    r = damaged(tmp_path, fit, case)
    health = r.model_health()
    assert health["verdict"] == "Usable with caution"
    assert [w for w in health["warnings"] if w.startswith(SAYS[case])]
    assert hr.apply_standard(r.health)["status"] == "REVIEW"        # what the report shows


@pytest.mark.parametrize("fit, said", [
    ({}, "the export records no fit figures"),
    ({"test": ONE_WEEK, "all": {"r_squared": 0.9, "mape": 0.02}}, "the holdout has no R²"),
    ({"test": {"r_squared": 0.9, "mape": None}}, "the holdout has no MAPE"),
    ({"all": {"r_squared": float("nan"), "mape": 0.02}}, "the export records no R²"),
    ({"test": {"r_squared": None, "mape": None}, "all": {"r_squared": 0.9, "mape": 0.02}},
     "the holdout has no R² or MAPE"),
])
def test_new_exports_say_what_is_missing(fit, said):
    h = {"max_r_hat": 1.0, "divergences": 0, "draws": 4000, "min_ess_bulk": 900, "fit": {"national": fit}}
    last = hr.fit_checks(h)[-1]
    assert last["name"] == hr.GOODNESS and last["status"] == "REVIEW" and said in last["message"]


def test_a_large_error_is_still_named_when_r_squared_is_missing():
    fit = {"national": {"test": fit_stats([4.0e6], [2.6e6])}}
    last = hr.fit_checks({"fit": fit})[-1]
    assert (last["status"], last["message"]) == ("REVIEW", "Holdout MAPE 35.0%.")
    failed = {"status": "FAIL", "checks": [{"name": hr.GOODNESS, "status": "FAIL", "message": "x"}]}
    assert hr.with_fit_check(failed) == failed


SAMPLER = {"max_r_hat": 1.0, "divergences": 0, "draws": 4000, "min_ess_bulk": 900}
# The engine's own review, which a complete export has (0.12.4): without it
# every case below would need review for that alone, whatever its fit says.
OWN = {"status": "PASS", "checks": [{"name": "Baseline", "status": "PASS", "message": "fine", "channels": []}]}
GOOD, NONE = {"r_squared": 0.9, "mape": 0.02}, {"r_squared": None, "mape": None}


def verdict(tmp_path, health):
    shutil.copytree(F / "hb_fit", tmp_path / "fit", dirs_exist_ok=True)
    info = {**info_of(F / "hb_fit"), "health": health}
    (tmp_path / "fit" / "model_info.json").write_text(json.dumps(info), encoding="utf-8")
    return MMMResults.load(tmp_path / "fit").model_health()["verdict"]


def test_unknown_health_stays_unknown(tmp_path):
    assert verdict(tmp_path, {}) == "Unknown"
    assert verdict(tmp_path, {"notes": ["x"]}) == "Unknown"


@pytest.mark.parametrize("extra", [
    {},                                                     # sampler numbers alone
    {"fit": None},
    {"status": "PASS", "holdout_window": {"dates": [["2025-10-06", "2025-12-22"]]},
     "fit": {"national": {"test": None, "all": GOOD}}},      # never the in-sample fit instead
    {"status": "PASS", "fit": {"national": {}, "geo": {"test": ONE_WEEK, "all": GOOD}}},
    {"status": "PASS", "masked_geo_weeks": 3, "fit": {"national": {"train": NONE, "test": GOOD, "all": GOOD}}},
    {"status": "PASS", "checks": [{"name": hr.GOODNESS, "status": "pass", "message": "x"}]},
])
def test_other_ways_to_lack_figures_are_not_healthy(tmp_path, extra):
    assert verdict(tmp_path, {**SAMPLER, **OWN, **extra}) == "Usable with caution"
    assert verdict(tmp_path, {**SAMPLER, **OWN, "fit": {"national": {"all": GOOD}}}) == "Healthy"


def test_masked_weeks_are_not_read_as_a_holdout():
    fit = {"national": {"test": NONE, "train": GOOD}}
    assert hr.missing_fit({"fit": fit})
    assert hr.missing_fit({"fit": fit, "masked_geo_weeks": 3}) is None


def test_robyn_with_a_one_week_test_says_so():
    """It used to say that there was no holdout."""
    from rapid_mmm import robyn_export as rx
    dates = [f"2024-{m:02d}-01" for m in range(1, 11)]
    raw = {"cluster": {"models": ["1_1_1"]}, "select_model": "1_1_1", "convergence": [],
           "fitted": {"ds": dates, "actual": [10.0 + i for i in range(10)], "predicted": [10.5 + i for i in range(10)]},
           "metrics": {}}
    health = rx.extract_health(raw, {"train_size": 0.9, "n_holdout": 1, "dates": [dates[9:]]}, "Robyn 3.12.1")
    (said,) = [c for c in health["checks"] if c["name"] == hr.GOODNESS]
    assert said["status"] == "REVIEW" and "the holdout has no R²" in said["message"]
    assert health["status"] == "REVIEW"


def test_the_partial_messages_have_french():
    from rapid_mmm import i18n
    from rapid_mmm.known_text import known
    with i18n.use("fr"):
        for text in ("Holdout MAPE 35.0%.", "Holdout R² -0.20.", "In-sample MAPE 35.0%.", "In-sample R² -0.20."):
            assert known(text), text


def test_no_committed_export_changes():
    seen = 0
    for path in DATA.rglob("model_info.json"):
        health = info_of(path.parent).get("health") or {}
        assert hr.with_fit_check(health) is health, path
        seen += 1
    assert seen > 10


@pytest.fixture(scope="module")
def business_f(tmp_path_factory):
    """hb with a one-week holdout and PyMC-Marketing with no fit figures."""
    pytest.importorskip("pandas")
    root = tmp_path_factory.mktemp("f") / "f"
    shutil.copytree(F, root)
    damaged(root, "hb_fit", "one week")
    damaged(root, "pymc_fit", "none")
    return root


@pytest.mark.parametrize("lang, healthy, said", [
    ("en", "Healthy", ["the holdout has no R²", "the export records no fit figures"]),
    ("fr", "Fiable", ["la période de test n'a pas de R²", "l'export ne contient aucune mesure d'ajustement"])])
def test_the_dashboard_never_says_healthy(business_f, node, tmp_path, lang, healthy, said):  # noqa: F811
    from rapid_mmm.dashboard import main
    main(["--run", str(business_f / "report_2026-12-23.json"), "--out", str(tmp_path), "--lang", lang])
    page = read_page(node, next(tmp_path.rglob("index.html")), charts=False)
    assert healthy not in [x for tab in page["tabs"].values() for x in tab["visible"]]
    texts = page["tabs"]["health"]["visible"]
    for reason in said:
        assert any(reason in x for x in texts), reason


def test_the_report_never_says_healthy(business_f):
    from rapid_mmm.report import build_report
    (a17,) = [s for s in build_report(business_f / "report_2026-12-23.json").slides if s.kicker.startswith("A17")]
    rows = {r["cells"][0]["t"]: (r["cells"][1]["t"], r["cells"][2]["t"]) for r in a17.data["rows"]}
    assert len(rows) == 3 and set(rows.values()) == {("REVIEW", "Usable with caution")}


def test_meridians_pass_with_goodness_at_review_is_not_healthy(tmp_path):
    """Meridian's review passes a model with checks at REVIEW, which is what
    a one-week holdout gets there. The report reads the overall status."""
    shutil.copytree(F / "meridian_fit", tmp_path / "meridian_fit")
    info = info_of(tmp_path / "meridian_fit")
    health = damage(info["health"], "one week")
    own = {"name": hr.GOODNESS, "status": "REVIEW", "channels": [], "message": "Meridian's own words."}
    health["checks"] = [c for c in health["checks"] if c["name"] != hr.GOODNESS] + [own]
    info["health"] = health | {"max_r_hat": 1.001, "divergences": 0, "min_ess_bulk": 900}
    (tmp_path / "meridian_fit" / "model_info.json").write_text(json.dumps(info), encoding="utf-8")
    r = MMMResults.load(tmp_path / "meridian_fit")
    said = hr.apply_standard(r.health)
    assert said["status"] == "REVIEW" and "the holdout has no R²" in said["summary"]
    assert own in said["checks"]


def test_meridians_exporter_writes_the_mark():
    """Loading adds it too, so only the exporter's own answer shows this."""
    from rapid_mmm.meridian_export import judged
    out = judged({"status": "PASS", "summary": "All checks passed.", "checks": [], "max_r_hat": 1.001,
                  "divergences": 0, "draws": 4000, "min_ess_bulk": 900, "masked_geo_weeks": 3,
                  "fit": {"national": {"train": dict(ONE_WEEK), "test": {"r_squared": 0.9, "mape": 0.02}}}})
    assert out["status"] == "REVIEW"            # masked weeks: judged on the fitted ones
    assert "test" not in out["fit"]["national"]     # and their own figures aren't kept
    assert any(c["name"] == hr.GOODNESS and "no R²" in c["message"] for c in out["checks"])


def test_missing_weeks_and_missing_figures_are_both_said():
    info = {"engine": "Robyn 3.12.1", "spend_range": {"tv": {"weeks": 10}},
            "spend_range_geo": {"a": {"tv": {"weeks": 9}}}}
    out = hr.with_fit_check(missing_weeks.with_check(info, {"status": "PASS", "summary": "", "checks": []}))
    assert out["status"] == "REVIEW"
    assert [c["name"] for c in out["checks"]] == [missing_weeks.CHECK, hr.GOODNESS]
