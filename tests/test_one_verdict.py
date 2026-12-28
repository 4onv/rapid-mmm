"""One health verdict for the report, the dashboard, the grades and the tools
(issue 126): the worst of the model's figures, the checks in its export and
its overall status. docs/model_health.md defines it for readers.

The audit takes business F's four exports, makes each one clean, and spoils
one signal at a time.
"""

import copy
import json
import re
import shutil
from pathlib import Path

import pytest
from dashboard_helpers import node, read_page  # noqa: F401

import rapid_mmm
from rapid_mmm import health_rules as hr
from rapid_mmm.results import MMMResults

ROOT = Path(__file__).resolve().parents[1]
F = ROOT / "data" / "business_f"
ENGINES = ("hb", "pymc", "meridian", "robyn")
SAMPLED = ENGINES[:3]
STATUS = {v: k for k, v in hr.VERDICTS.items()}


def clean(engine):
    """An export whose every signal passes."""
    info = json.loads((F / f"{engine}_fit" / "model_info.json").read_text(encoding="utf-8"))
    h = info["health"]
    for c in h["checks"]:
        c["status"] = "PASS"
        c.pop("engine_status", None)
    for k in ("engine_status", "engine_summary", "status_standard", "holdout_leak"):
        h.pop(k, None)
    h |= {"status": "PASS", "summary": "All checks passed."}
    if engine in SAMPLED:
        h["divergences"] = 0
    return info


def put(key, value):
    return lambda i: i["health"].__setitem__(key, value)


def drop(key):
    return lambda i: i["health"].pop(key)


def share(value):
    return lambda i: i["health"].__setitem__("divergences", int(i["health"]["draws"] * value))


def holdout(**figures):
    return lambda i: i["health"]["fit"]["national"]["test"].update(figures)


def in_sample(**figures):
    def edit(i):
        i["health"].pop("holdout_window", None)
        i["health"]["fit"]["national"].pop("test")
        i["health"]["fit"]["national"]["all"].update(figures)
    return edit


def check(name, status):
    def edit(i):
        checks = [c for c in i["health"]["checks"] if c["name"] != name]
        i["health"]["checks"] = [*checks, {"name": name, "status": status, "message": "Its words.", "channels": []}]
    return edit


def without(name):
    return lambda i: i["health"].__setitem__("checks", [c for c in i["health"]["checks"] if c["name"] != name])


def lose_weeks(i):
    for cell in i["spend_range_geo"][next(iter(i["spend_range_geo"]))].values():
        cell["weeks"] -= 5


def lose_a_region(i):
    i["regions"] = list(i["spend_range_geo"])[1:]


NAN = float("nan")
SIGNALS = [
    # the signal, what it must give, the engines it applies to, the edit
    ("nothing wrong", "PASS", ENGINES, lambda i: None),
    ("R-hat 1.03", "REVIEW", SAMPLED, put("max_r_hat", 1.03)),
    ("R-hat 1.2", "FAIL", SAMPLED, put("max_r_hat", 1.2)),
    ("R-hat undefined", "FAIL", SAMPLED, put("r_hat_undefined", ["a"])),
    ("R-hat missing", "REVIEW", SAMPLED, drop("max_r_hat")),
    ("R-hat NaN", "FAIL", SAMPLED, put("max_r_hat", NAN)),
    ("divergences 0.5%", "REVIEW", SAMPLED, share(0.005)),
    ("divergences 5%", "FAIL", SAMPLED, share(0.05)),
    ("divergences missing", "REVIEW", SAMPLED, drop("divergences")),
    ("divergences NaN", "REVIEW", SAMPLED, put("divergences", NAN)),
    ("draws missing", "REVIEW", SAMPLED, drop("draws")),
    ("draws NaN", "REVIEW", SAMPLED, put("draws", NAN)),
    ("ESS 200", "REVIEW", SAMPLED, put("min_ess_bulk", 200)),
    ("ESS 50", "FAIL", SAMPLED, put("min_ess_bulk", 50)),
    ("ESS missing", "REVIEW", SAMPLED, drop("min_ess_bulk")),
    ("ESS NaN", "FAIL", SAMPLED, put("min_ess_bulk", NAN)),
    ("holdout R² below 0", "FAIL", ENGINES, holdout(r_squared=-0.4)),
    ("holdout MAPE 30%", "REVIEW", ENGINES, holdout(mape=0.3)),
    ("holdout R² missing", "REVIEW", ENGINES, holdout(r_squared=None)),
    ("holdout MAPE missing", "REVIEW", ENGINES, holdout(mape=None)),
    ("holdout figures gone", "REVIEW", ENGINES, lambda i: i["health"]["fit"]["national"].pop("test")),
    ("no holdout, good fit", "PASS", ENGINES, in_sample()),
    ("in-sample R² below 0", "FAIL", ENGINES, in_sample(r_squared=-0.4)),
    ("in-sample MAPE 30%", "REVIEW", ENGINES, in_sample(mape=0.3)),
    ("in-sample R² missing", "REVIEW", ENGINES, in_sample(r_squared=None)),
    ("fit figures missing", "REVIEW", ENGINES, drop("fit")),
    ("a check at REVIEW", "REVIEW", ENGINES, check("Baseline", "REVIEW")),
    ("a check at FAIL", "FAIL", ENGINES, check("Baseline", "FAIL")),
    ("a check with a status nobody knows", "REVIEW", ENGINES, check("Baseline", "ODD")),
    ("a check with no status", "REVIEW", ENGINES, check("Baseline", None)),
    ("overall status REVIEW, checks pass", "REVIEW", ENGINES, put("status", "REVIEW")),
    ("overall status FAIL, checks pass", "FAIL", ENGINES, put("status", "FAIL")),
    ("overall status nobody knows", "REVIEW", ENGINES, put("status", "ODD")),
    ("overall status missing", "REVIEW", ENGINES, drop("status")),
    ("overall status UNKNOWN", "REVIEW", ENGINES, put("status", "UNKNOWN")),
    ("list of checks missing", "REVIEW", ENGINES, drop("checks")),
    ("list of checks empty", "REVIEW", ENGINES, put("checks", [])),
    ("Robyn's search didn't converge", "REVIEW", ("robyn",), check("Convergence", "REVIEW")),
    ("Robyn's convergence check missing", "REVIEW", ("robyn",), without("Convergence")),
    ("weeks missing in one region", "REVIEW", ("pymc", "robyn"), lose_weeks),
    ("region missing from the model", "FAIL", SAMPLED, lose_a_region),
    ("every sampler figure missing", "REVIEW", SAMPLED,
     lambda i: [i["health"].pop(k, None) for k in ("mcmc", "source", *hr.SAMPLER_KEYS)]),
    ("Robyn, with nothing in the block to say so", "REVIEW", ("robyn",),
     lambda i: [without("Convergence")(i), *(i["health"].pop(k, None) for k in ("source", "robyn"))]),
    ("only a bad fit to go on", "FAIL", ENGINES,
     lambda i: i.__setitem__("health", {"fit": {"national": {"all": {"r_squared": -0.4, "mape": 0.5}}}})),
    ("nothing to judge", "UNKNOWN", ENGINES, lambda i: i.__setitem__("health", {})),
]
CASES = [pytest.param(e, want, edit, id=f"{e}: {name}") for name, want, engines, edit in SIGNALS for e in engines]


@pytest.fixture(scope="module")
def exports(tmp_path_factory):
    root = tmp_path_factory.mktemp("audit")
    for e in ENGINES:
        shutil.copytree(F / f"{e}_fit", root / e)
    shutil.copy(F / "weekly.csv", root)         # what Meridian's input was made from
    return root


def load(exports, engine, edit):
    info = clean(engine)
    edit(info)
    (exports / engine / "model_info.json").write_text(json.dumps(info), encoding="utf-8")
    return MMMResults.load(exports / engine)


@pytest.mark.parametrize("engine, want, edit", CASES)
def test_each_signal_alone_gives_one_verdict_everywhere(exports, engine, want, edit):
    from rapid_mmm.dashboard import model_status
    from rapid_mmm.grading import raw_health
    r = load(exports, engine, edit)
    tool, graded = r.model_health(), raw_health(r)
    assert (STATUS[tool["verdict"]], model_status(r), r.health_status()) == (want,) * 3
    assert (graded["failed"], graded["unknown"]) == (want == "FAIL", want == "UNKNOWN")
    assert bool(tool["warnings"]) == (want in ("REVIEW", "FAIL"))       # it says why
    judged = r.judged_health()
    if want == "FAIL":
        assert graded["summary"] and "passed" not in graded["summary"].lower()
    if want != "UNKNOWN":
        assert hr.worst(c["status"] for c in judged["checks"]) == want  # and lists it
        assert tool["status"] == want
    assert hr.judged(copy.deepcopy(judged), engine) == judged           # judging twice changes nothing
    assert len({c["name"] for c in judged.get("checks") or []}) == len(judged.get("checks") or [])


@pytest.mark.parametrize("path", ["business_d/pymc_fit", "business_e/meridian_calibrated"])
def test_a_failed_model_never_repeats_the_engines_pass(path):
    """Two committed exports that fail while the engine's own summary says
    "Passed": no reader shows it, and the export still records it."""
    from rapid_mmm.grading import raw_health
    r = MMMResults.load(F.parent / path)
    assert "passed" in r.health["summary"].lower() and "passed" in r.health["engine_summary"].lower()
    for said in (r.model_health()["status_summary"], raw_health(r)["summary"], r.judged_health()["summary"]):
        assert said.startswith("FAIL on the shared convergence standard (Max R-hat is ")
        assert "passed" not in said.lower() and hr.OWN_SUMMARY not in said


BAD_FIT = {"name": "Goodness of fit", "status": "FAIL", "message": "Holdout R² is -0.40."}


@pytest.mark.parametrize("said", [None, "", "Healthy: no issues found.", "Model looks good.", 5, ["a"]])
def test_a_failed_models_summary_always_says_why(said):
    h = {"status": "FAIL", "summary": said, "checks": [BAD_FIT]}
    assert hr.judged(h)["summary"] == "FAIL: Holdout R² is -0.40."
    # beside a failed sampler figure, whatever the export's summary is
    sampled = hr.judged({**h, "status": "PASS", "max_r_hat": 1.2, "divergences": 0, "draws": 4000})["summary"]
    assert "Max R-hat is 1.200" in sampled and "Holdout R² is -0.40" in sampled
    # the record quotes it whatever it is
    raised = hr.apply_standard({"status": "PASS", "summary": said, "max_r_hat": 1.2, "divergences": 0, "draws": 4000})
    assert raised["summary"].endswith(f"{hr.OWN_SUMMARY}{said}" if said else "unreliable).")


def test_an_engines_own_failure_text_stays_and_gains_what_it_leaves_out():
    own = "Failed: Model did not converge. Other checks were skipped."
    h = {"status": "FAIL", "summary": own, "max_r_hat": 1.2, "divergences": 0, "draws": 4000}
    assert hr.judged({**h, "checks": [{"name": "Convergence", "status": "FAIL"}]})["summary"] == own
    assert hr.judged({**h, "checks": [BAD_FIT]})["summary"] == own + " Also: Holdout R² is -0.40."


def test_two_checks_with_one_name_both_give_their_reason():
    h = {"status": "FAIL", "checks": [BAD_FIT, {"status": "FAIL", "message": "One."}, {"status": "FAIL", "message": "Two."}]}
    assert hr.judged(h)["summary"] == "FAIL: Holdout R² is -0.40; One; Two."


def test_a_model_to_check_never_says_only_that_all_passed():
    h = {"status": "REVIEW", "summary": "All checks passed.",
         "checks": [{"name": "Baseline", "status": "REVIEW", "message": "The baseline goes below zero."}]}
    assert hr.judged(h)["summary"].startswith("REVIEW: The baseline goes below zero; ")
    honest = "Passed with reviews: look at the flagged checks."
    assert hr.judged({**h, "summary": honest})["summary"] == honest


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("want, edit", [("PASS", lambda i: None), ("REVIEW", holdout(mape=0.3)),
                                        ("FAIL", holdout(r_squared=-0.4)), ("UNKNOWN", put("status", None))])
def test_the_report_itself_reads_the_verdict(exports, tmp_path, engine, want, edit):
    """Through the report's own loader, which was the lenient side."""
    pytest.importorskip("pandas")
    from rapid_mmm.report.data import load as load_run
    if want == "UNKNOWN":
        edit = lambda i: i.__setitem__("health", {})                               # noqa: E731
    load(exports, engine, edit)
    run = json.loads((F / "report_2026-12-23.json").read_text(encoding="utf-8"))
    run["models"] = {"m": {"export": (exports / engine).as_posix(), "engine": engine}}
    for key in ("weekly_data", "config"):
        run[key] = (F / run[key]).as_posix()
    run.pop("grades")
    (tmp_path / "run.json").write_text(json.dumps(run), encoding="utf-8")
    inputs = load_run(tmp_path / "run.json")
    assert inputs.left_out.get("m") == (want if want in ("FAIL", "UNKNOWN") else None)
    if want in ("PASS", "REVIEW"):
        assert inputs.models["m"].status == want


def test_losing_to_the_no_media_forecast_lowers_the_status_too(exports, monkeypatch):
    from rapid_mmm import evidence
    monkeypatch.setattr(evidence, "media_adds", lambda *a: {"comparable": True, "verdict": "worse", "text": "Worse."})
    out = evidence.health_with_benchmarks("m", load(exports, "hb", lambda i: None), {"b": None})
    assert (out["verdict"], out["status"]) == ("Usable with caution", "REVIEW")
    assert "no-media" in out["status_summary"]


def test_what_isnt_there_is_said_to_be_not_assessed(exports):
    for engine, edit, said in [
            ("hb", drop("status"), "the export records no status of the engine's own"),
            ("hb", drop("checks"), "the export lists no checks of the engine's own"),
            ("robyn", without("Convergence"), "the export doesn't say whether Robyn's search converged")]:
        (warning,) = load(exports, engine, edit).model_health()["warnings"]
        assert " not assessed: " in warning and said in warning


def test_robyns_exporter_judges_the_weeks_it_was_fitted_on():
    """With no holdout it passed whatever the figures were."""
    from rapid_mmm import robyn_export as rx

    def goodness(actual, predicted):
        raw = {"cluster": {"models": ["1_1_1"] * 5}, "select_model": "1_1_1", "metrics": {},
               "convergence": [], "fitted": {"ds": [f"2024-01-{d:02d}" for d in range(1, len(actual) + 1)],
                                             "actual": actual, "predicted": predicted}}
        (c,) = [c for c in rx.extract_health(raw, None, "Robyn 3.12.1")["checks"] if c["name"] == hr.GOODNESS]
        return c
    y = [10.0, 20.0, 30.0, 40.0]
    assert goodness(y, [10.5, 20.5, 29.0, 41.0])["status"] == "PASS"
    assert goodness(y, [40.0, 30.0, 20.0, 10.0])["status"] == "FAIL"
    high = goodness(y, [16.0, 28.0, 30.0, 40.0])
    assert high["status"] == "REVIEW" and "In-sample error is high" in high["message"]
    flat = goodness([10.0] * 4, [10.0] * 4)
    assert flat["status"] == "REVIEW" and "records no R²" in flat["message"]


# ------------------------------------------- what the exporters write

GOOD_FIT = {"r_squared": 0.95, "mape": 0.03}


def pymc_health(monkeypatch, computes):
    """PyMC-Marketing's own extract_health on a stand-in model."""
    np = pytest.importorskip("numpy")
    from types import SimpleNamespace as NS

    from rapid_mmm import pymc_export as pe
    monkeypatch.setattr(pe, "_engine", lambda: "PyMC-Marketing (stand-in)")
    idata = type("Idata", (dict,), {"attrs": {}})()
    if computes:
        stats = NS(to_dataset=lambda: {"diverging": np.zeros((4, 1000), bool)})
        idata["sample_stats"] = stats
        monkeypatch.setattr(pe, "rhat_summary", lambda m: {"max_r_hat": 1.002, "max_r_hat_parameter": "x"})
        monkeypatch.setattr(pe, "_free_posterior", lambda m: {})
        monkeypatch.setattr(pe, "ess_summary", lambda post: {"min_ess_bulk": 1500.0, "min_ess_parameter": "x"})
        monkeypatch.setattr(pe, "_fit_frame", lambda m: NS(drop=lambda columns: None))
        monkeypatch.setattr(pe, "_predict", lambda *a, **k: None)
        monkeypatch.setattr(pe, "_observed", lambda *a: None)
        monkeypatch.setattr(pe, "_stats_by_level", lambda *a: {"national": dict(GOOD_FIT)})
    return pe.extract_health(NS(dims=(), idata=idata, model=None, target_column="y"), fit_seed=0)


def meridian_health(monkeypatch, computes):
    """Meridian's own extract_health, with stand-ins for Meridian's modules."""
    np = pytest.importorskip("numpy")
    import sys
    from types import ModuleType, SimpleNamespace as NS

    from rapid_mmm import meridian_export as mx

    def broken(*a, **k):
        raise RuntimeError("not available")
    analyzer = NS(Analyzer=lambda **k: NS(predictive_accuracy=broken, get_rhat=(
        lambda: {"roi_m": np.array([1.001, 1.004])}) if computes else broken))
    ok = NS(case=NS(status=NS(name="PASS")), recommendation="Fine.", channel_results=[])
    review = NS(overall_status=NS(name="PASS"), summary_message="Passed.", health_score=95, results=[ok])
    reviewer = NS(ModelReviewer=lambda **k: NS(run=(lambda: review) if computes else broken))
    top, analysis, rev = (ModuleType(n) for n in ("meridian", "meridian.analysis", "meridian.analysis.review"))
    analysis.analyzer, analysis.review, rev.reviewer, rev.results = analyzer, rev, reviewer, NS(Status=NS(PASS="PASS"))
    for name, module in {"meridian": top, "meridian.analysis": analysis, "meridian.analysis.analyzer": analyzer,
                         "meridian.analysis.review": rev, "meridian.analysis.review.reviewer": reviewer,
                         "meridian.analysis.review.results": rev.results}.items():
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(mx, "_engine", lambda: "Google Meridian (stand-in)")
    monkeypatch.setattr(mx, "holdout_window_from_model", lambda m: None)
    monkeypatch.setattr(mx, "masked_geo_weeks_from_model", lambda m: [])
    monkeypatch.setattr(mx, "_holdout_predictions", lambda *a: None)
    if computes:
        analyzer.Analyzer = lambda **k: NS(predictive_accuracy=lambda use_kpi: None,
                                           get_rhat=lambda: {"roi_m": np.array([1.001, 1.004])})
        monkeypatch.setattr(mx, "_fit_metrics", lambda m: {"national": {"all": dict(GOOD_FIT)}})
        monkeypatch.setattr(mx, "posterior_sampler_numbers", lambda *a, **k: {"min_ess_bulk": 1500.0})
    stats = {"diverging": np.zeros((4, 1000), bool)} if computes else None
    return mx.extract_health(NS(input_data=NS(revenue_per_kpi=None), model_context=None,
                                inference_data=NS(posterior=None, sample_stats=stats)))


def robyn_health(monkeypatch, computes):
    from rapid_mmm import robyn_export as rx
    y = [10.0, 20.0, 30.0, 40.0]
    raw = {"cluster": {"models": ["1_1_1"] * 5}, "select_model": "1_1_1", "metrics": {},
           "convergence": ["NRMSE converged: sd", "DECOMP.RSSD converged: sd"] if computes else [],
           "fitted": {"ds": [f"2024-01-0{d}" for d in range(1, 5)], "actual": y,
                      "predicted": [10.5, 20.5, 29.0, 41.0] if computes else y}}
    return rx.extract_health(raw, None, "Robyn 3.12.1")


def hb_health(monkeypatch, computes):
    """hb's list is this one call on its diagnostics (hb_export.extract); an
    opt-in fit reads it from a real export (test_hb_rhat.py)."""
    from rapid_mmm import hb_export
    h = {"source": "hb", "mcmc": True}
    if computes:
        h |= {"max_r_hat": 1.002, "divergences": 0, "draws": 4000, "min_ess_bulk": 1500.0,
              "fit": {"national": {"all": dict(GOOD_FIT)}}}
    checks = hb_export._checks(h)
    return {**h, "checks": checks, "status": hr.worst(c["status"] for c in checks), "summary": "s"}


@pytest.mark.parametrize("engine", ENGINES)
def test_every_exporter_lists_its_checks_so_a_healthy_fit_reads_healthy(monkeypatch, engine):
    """A new export always has the list, so "the export lists no checks"
    can't hold a good new fit at "Usable with caution". With nothing
    computed the list is still there and says what is missing."""
    write = {"hb": hb_health, "pymc": pymc_health, "meridian": meridian_health, "robyn": robyn_health}[engine]
    good = write(monkeypatch, True)
    assert good["status"] == "PASS" and good["checks"]
    read = hr.judged(good, engine)
    assert read["status"] == "PASS", [c for c in read["checks"] if c["status"] != "PASS"]
    assert hr.ENGINE_REVIEW not in {c["name"] for c in read["checks"]}
    bad = write(monkeypatch, False)
    assert bad["checks"] and hr.judged(bad, engine)["status"] != "PASS"


@pytest.mark.parametrize("engine, health, want", [
    # PyMC-Marketing 0.4.0-0.11.3 wrote PASS and an empty list when it could compute nothing.
    ("pymc", {"source": "PyMC-Marketing 1.5", "status": "PASS", "checks": [], "notes": ["R-hat unavailable: x"]}, "REVIEW"),
    # Meridian 0.3.0-0.9.1 wrote no status and no list when Meridian's own review didn't run.
    ("meridian", {"source": "Google Meridian", "max_r_hat": 1.0, "fit": {"national": {"all": GOOD_FIT}}}, "REVIEW"),
    # 0.2.0 wrote no health block.
    ("meridian", {}, "UNKNOWN")])
def test_older_exports_without_the_list_are_not_healthy(engine, health, want):
    assert hr.judged(health, engine)["status"] == want


# ------------------------------------------------------- the definition page

PAGE = ROOT / hr.DOCS_PAGE


def row(first):
    (line,) = [x for x in PAGE.read_text(encoding="utf-8").splitlines() if x.startswith(f"| {first} |")]
    return [c.strip() for c in line.strip("|").split("|")]


def test_the_page_states_the_thresholds_the_code_uses():
    from rapid_mmm import robyn_export as rx
    pct = lambda v: f"{v:.0%}"                                                     # noqa: E731
    assert row("Max R-hat")[1:4] == [f"≤ {hr.RHAT_PASS}", f"≤ {hr.RHAT_REVIEW}", f"above {hr.RHAT_REVIEW}, or undefined"]
    assert row("Divergent draws")[1:4] == ["none", f"≤ {pct(hr.DIVERGENCE_REVIEW)} of draws",
                                           f"above {pct(hr.DIVERGENCE_REVIEW)}"]
    assert row("Minimum bulk effective sample size")[1:4] == [f"≥ {hr.ESS_PASS}", f"≥ {hr.ESS_REVIEW}",
                                                              f"below {hr.ESS_REVIEW}, or undefined"]
    assert row("R²")[1:4] == [f"{hr.FIT_R2_FAIL:g} or above", "", f"below {hr.FIT_R2_FAIL:g}"]
    assert row("MAPE")[1:4] == [f"≤ {pct(hr.HOLDOUT_MAPE_REVIEW)}", f"above {pct(hr.HOLDOUT_MAPE_REVIEW)}", ""]
    assert row(f"DECOMP.RSSD above {rx.DECOMP_RSSD_REVIEW}")[1:] == ["REVIEW", "Robyn"]
    assert row(f"Fewer than {rx.MIN_CLUSTER_MODELS} models in the selected cluster")[1:] == ["REVIEW", "Robyn"]
    assert row(f"A lift test missed by more than {pct(rx.LIFT_MAPE_REVIEW)} (MAPE.LIFT)")[1:] == ["REVIEW", "Robyn"]
    for status, verdict in hr.VERDICTS.items():
        assert row(f"**{verdict}**")[1] == status


def test_the_thresholds_are_applied_at_the_edge():
    """What the page says of the exact value: 1.01 passes, 1.05 is a review."""
    def of(**h):
        good = {"max_r_hat": 1.0, "divergences": 0, "draws": 1000, "min_ess_bulk": 900, "status": "PASS",
                "checks": [{"name": "Baseline", "status": "PASS"}],
                "fit": {"national": {"all": {"r_squared": 0.9, "mape": 0.02}}}}
        return hr.health_status({**good, **h})
    fit = lambda r2, mape: {"national": {"all": {"r_squared": r2, "mape": mape}}}  # noqa: E731
    assert of() == "PASS"
    assert (of(max_r_hat=1.01), of(max_r_hat=1.0101), of(max_r_hat=1.05), of(max_r_hat=1.0501)) == (
        "PASS", "REVIEW", "REVIEW", "FAIL")
    assert (of(divergences=1), of(divergences=10), of(divergences=11)) == ("REVIEW", "REVIEW", "FAIL")
    assert (of(min_ess_bulk=400), of(min_ess_bulk=399), of(min_ess_bulk=100), of(min_ess_bulk=99)) == (
        "PASS", "REVIEW", "REVIEW", "FAIL")
    assert (of(fit=fit(0.0, 0.2)), of(fit=fit(-0.01, 0.2)), of(fit=fit(0.0, 0.201))) == ("PASS", "FAIL", "REVIEW")


def test_other_pages_point_to_the_definition():
    for page in ("tools.md", "validation.md", "dashboard.md"):
        assert "(model_health.md" in (ROOT / "docs" / page).read_text(encoding="utf-8"), page


# ---------------------------------------------- the link, by version, never main

URL = f"https://github.com/dataloton/rapid-mmm/blob/v{rapid_mmm.__version__}/docs/model_health.md"


def test_the_link_follows_the_version(monkeypatch):
    assert hr.docs_url() == URL and "/main/" not in URL
    monkeypatch.setattr(rapid_mmm, "__version__", "9.9.9")
    assert hr.docs_url() == "https://github.com/dataloton/rapid-mmm/blob/v9.9.9/docs/model_health.md"


SAYS = {"en": f"What each verdict means, in version {rapid_mmm.__version__}",
        "fr": f"Ce que signifie chaque verdict, dans la version {rapid_mmm.__version__} (page en anglais)"}


@pytest.mark.parametrize("lang", SAYS)
def test_the_report_links_to_it_in_every_format(tmp_path, lang):
    pytest.importorskip("pandas")
    pytest.importorskip("reportlab")
    pytest.importorskip("pptx")
    pypdf = pytest.importorskip("pypdf")
    from pptx import Presentation
    from rapid_mmm.report import build_report, render
    w = render(build_report(ROOT / "data" / "report.json", lang), tmp_path)

    page = w["html"].read_text(encoding="utf-8")
    links = re.findall(r'<a href="([^"]+)"[^>]*><text[^>]*>(.*?)</text></a>', page)
    assert {href for href, _ in links} == {URL}
    assert " ".join(text for _, text in links) == SAYS[lang] + "."

    uris = [a.get_object()["/A"]["/URI"] for p in pypdf.PdfReader(w["pdf"]).pages for a in p.get("/Annots") or []]
    assert set(uris) == {URL}

    runs = [r for s in Presentation(w["pptx"]).slides for sh in s.shapes if sh.has_text_frame
            for para in sh.text_frame.paragraphs for r in para.runs if r.hyperlink.address]
    assert {r.hyperlink.address for r in runs} == {URL}
    assert " ".join(r.text.strip() for r in runs) == SAYS[lang] + "."


@pytest.mark.parametrize("lang", SAYS)
def test_the_dashboard_links_to_it(tmp_path, node, lang):  # noqa: F811
    from rapid_mmm.dashboard import main
    main(["--run", str(F / "report_2026-12-23.json"), "--out", str(tmp_path), "--lang", lang])
    page = read_page(node, next(tmp_path.rglob("index.html")), charts=False)
    assert {"text": SAYS[lang], "href": URL} in page["tabs"]["health"]["links"]


def test_every_new_sentence_has_french(exports):
    from rapid_mmm import i18n
    from rapid_mmm.known_text import known
    missing = []
    for name, _, engines, edit in SIGNALS:
        for e in engines:
            for w in load(exports, e, edit).model_health()["warnings"]:
                if "Its words." in w or name == "region missing from the model":
                    continue
                with i18n.use("fr"):
                    if not known(w):
                        missing.append((name, e, w))
    assert not missing
