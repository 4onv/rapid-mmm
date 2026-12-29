"""The report and a dashboard built from a run file say when a model doesn't
beat a forecast with no media, as the tools do (issue 128).

Business F's clean exports (test_one_verdict) are set against a forecast
written to be worse than the model, as good, or better.
"""

import json
import re
import shutil
from pathlib import Path

import pytest

pytest.importorskip("pandas")

from test_one_verdict import clean  # noqa: E402

from rapid_mmm import dashboard, i18n  # noqa: E402
from rapid_mmm.errors import UserFacingError  # noqa: E402
from rapid_mmm.models import ModelSet  # noqa: E402
from rapid_mmm.report import build_report  # noqa: E402
from rapid_mmm.report import data as rdata  # noqa: E402
from rapid_mmm.report.model import texts  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
F = DATA / "business_f"
VS = "Against no media"


def forecast(folder, ratio, model="hb", **edits):
    """A no-media forecast whose held-out error is ``ratio`` times the model's."""
    shutil.copytree(DATA / "arima_sample", folder)
    of = clean(model)
    path = folder / "model_info.json"
    info = json.loads(path.read_text(encoding="utf-8"))
    info["holdout_window"] = of["health"]["holdout_window"]
    info["primary"]["fit"]["test"]["mape"] = of["health"]["fit"]["national"]["test"]["mape"] * ratio
    info["secondary"] = None
    info["data_fingerprint"] = of["data_fingerprint"]
    for key, value in edits.items():
        (info["primary"] if key == "converged" else info)[key] = value
    path.write_text(json.dumps(info), encoding="utf-8")


@pytest.fixture
def run(tmp_path):
    """A run file on clean exports, with whatever is written beside it."""
    def make(engines=("hb",), listed=None, spoil=None, **keys):
        for e in engines:
            shutil.copytree(F / f"{e}_fit", tmp_path / e)
            info = clean(e)
            if e == spoil:
                info["health"]["max_r_hat"] = 1.2
            (tmp_path / e / "model_info.json").write_text(json.dumps(info), encoding="utf-8")
        made = json.loads((F / "report_2026-12-23.json").read_text(encoding="utf-8"))
        made.pop("grades")
        for key in ("weekly_data", "config"):
            made[key] = (F / made[key]).as_posix()
        made["models"] = {e: {"export": e, "engine": e} for e in engines}
        (tmp_path / "run.json").write_text(json.dumps(made | keys), encoding="utf-8")
        if listed is not None:
            (tmp_path / "models.json").write_text(json.dumps(listed), encoding="utf-8")
        return tmp_path / "run.json"
    return make


def slide(report, start):
    return next(s for s in report.slides if s.kicker.startswith(start))


def column(report, label=VS):
    d = slide(report, "A17").data
    i = [c["label"] for c in d["columns"]].index(label)
    assert all(len(r["cells"]) == len(d["columns"]) for r in d["rows"])
    assert sum(c["w"] for c in d["columns"]) == pytest.approx(1)
    return {r["cells"][0]["t"]: r["cells"][i]["t"] for r in d["rows"]}


@pytest.mark.parametrize("ratio, status, cell, said", [
    (2.0, "PASS", "Better", "predicts the weeks left out of the fit better than a forecast with no media"),
    (1.0, "REVIEW", "No better", "no better than a forecast with no media"),
    (0.5, "REVIEW", "Worse", "worse than a forecast with no media"),
])
def test_the_report_the_run_dashboard_and_the_tools_agree(run, tmp_path, ratio, status, cell, said):
    forecast(tmp_path / "arima", ratio)
    path = run(listed={"hb": "hb", "arima": "arima"})
    tools = ModelSet.from_env({"MMM_DATA_DIR": str(tmp_path)}).model_health("hb")
    page = dashboard.load_run(path).models.model_health("hb")
    inputs = rdata.load(path)
    assert tools["status"] == page["status"] == inputs.models["hb"].status == inputs.health["hb"]["status"] == status
    report = build_report(path)
    assert column(report) == {"Hierarchical Bayesian": cell}
    assert said in " ".join(slide(report, "A17").footnotes)
    lead = slide(report, "A17").headline
    assert ("passes" in lead) == (status == "PASS")
    warned = "doesn't predict the weeks left out of the fit better" in " ".join(slide(report, "CHANNEL RETURNS").footnotes)
    assert warned == (status == "REVIEW")


def test_a_run_file_can_name_the_forecast_itself(run, tmp_path):
    """It wins over the list beside the run file."""
    forecast(tmp_path / "good", 0.5)
    forecast(tmp_path / "poor", 2.0)
    path = run(listed={"hb": "hb", "poor": "poor"}, benchmark="good")
    assert list(rdata.load(path).benchmarks) == list(dashboard.load_run(path).models.benchmarks) == ["good"]
    assert rdata.load(path).models["hb"].status == "REVIEW"


@pytest.mark.parametrize("named, said", [
    (None, "is None"), ("", "is ''"), (["arima"], "is ['arima']"), ("nowhere", "has no model_info.json"),
    ("hb", "isn't a no-media forecast"), ("truth/arima", "never reads truth files")])
def test_a_benchmark_that_cant_be_read_stops_both(run, named, said):
    path = run(benchmark=named)
    for load in (rdata.load, dashboard.load_run):
        with pytest.raises(UserFacingError) as e:
            load(path)
        assert said in str(e.value)


@pytest.mark.parametrize("listed", ["[1, 2]", '{"hb": 3}', "{not json"])
def test_a_list_of_models_that_cant_be_read_is_explained(run, tmp_path, listed):
    path = run()
    (tmp_path / "models.json").write_text(listed, encoding="utf-8")
    with pytest.raises(UserFacingError, match="can't be read as a list of models"):
        rdata.load(path)


def test_the_list_beside_a_run_may_name_folders_that_are_gone(run):
    """Only a no-media forecast is taken from it; the rest isn't the run's."""
    inputs = rdata.load(run(listed={"hb": "hb", "old": "gone", "key": "truth/arima"}))
    assert inputs.benchmarks == {} and inputs.models["hb"].status == "PASS"


CLIENT = {"en": ("This model wasn't checked against a forecast that ignores media, so part of what it credits to media "
                 "may be trend or seasonality.", " That check needs the model refitted with the last weeks left out."),
          "fr": ("Ce modèle n'a pas été comparé à une prévision qui ignore les médias : une partie de ce qu'il attribue "
                 "aux médias peut donc relever de la tendance ou de la saisonnalité.",
                 " Pour cette vérification, le modèle doit être réajusté en excluant les dernières semaines.")}
COMMAND = "rapid-mmm-benchmark-arima --config fit_config.json --out arima"


def spaced(text):
    """French puts no-break spaces before its colons and semicolons."""
    return re.sub(r"\s", " ", text)


def fitted_on_every_week(path):
    info = path.parent / "hb" / "model_info.json"
    made = json.loads(info.read_text(encoding="utf-8"))
    del made["health"]["holdout_window"]
    info.write_text(json.dumps(made), encoding="utf-8")
    return path


@pytest.mark.parametrize("lang", ["en", "fr"])
@pytest.mark.parametrize("held_out", [True, False])
def test_without_a_forecast_the_slide_says_only_what_it_means(run, lang, held_out):
    path = run() if held_out else fitted_on_every_week(run())
    report = build_report(path, lang)
    a17 = slide(report, "A17")
    said, refit = CLIENT[lang]
    assert said + ("" if held_out else refit) in map(spaced, a17.footnotes) and len(a17.data["columns"]) == 6
    drawn = " ".join(texts(report.slides))
    assert "benchmark" not in drawn and "[arima]" not in drawn and "--" not in drawn


@pytest.mark.parametrize("lang", ["en", "fr"])
@pytest.mark.parametrize("held_out", [True, False])
def test_the_steps_are_printed_and_in_no_file_a_client_gets(run, capsys, lang, held_out):
    """The terminal is in English, as for every command."""
    pptx = pytest.importorskip("pptx")
    from rapid_mmm.cli import wrappers
    path = run() if held_out else fitted_on_every_week(run())
    out = path.parent / "out"
    assert wrappers.main_report([str(path), "--out", str(out), "--formats", "html,pptx", "--lang", lang]) == 0
    (printed,) = [x for x in capsys.readouterr().out.splitlines() if "no media" in x]
    assert printed.startswith("Note: the models weren't compared")
    assert f" {COMMAND} " in printed and '"benchmark": "arima"' in printed
    # Installing rapid-mmm[arima] by name would replace [standard] in a uv tool.
    assert "the [arima] extra, which rapid-mmm[standard] includes" in printed and "rapid-mmm[arima]" not in printed
    assert ('1. refit them with a "holdout"' in printed) == (not held_out)
    assert "benchmark" not in (out / "report.html").read_text(encoding="utf-8")
    deck = pptx.Presentation(str(out / "report.pptx"))
    assert not any(s.has_notes_slide for s in deck.slides)
    assert "benchmark" not in " ".join(sh.text_frame.text for s in deck.slides for sh in s.shapes if sh.has_text_frame)


def test_with_a_forecast_there_are_no_steps(run, tmp_path):
    forecast(tmp_path / "arima", 1.0)
    assert not [n for n in build_report(run(benchmark="arima")).notes if "no media" in n]


def test_the_command_in_the_steps_runs(run, monkeypatch):
    from rapid_mmm import arima_benchmark, commands
    path = run()
    name, *args = COMMAND.split()
    asked = {}
    monkeypatch.setattr("rapid_mmm.arima_benchmark.run", lambda config, *a: asked.update(config) or {
        "model_info": {"primary": None, "secondary": None, "notes": {}}})
    monkeypatch.setattr("rapid_mmm.arima_benchmark.write_benchmark", lambda export, out: asked.update(out=out) or out)
    config = json.loads((F / "configs" / "hb.json").read_text(encoding="utf-8")) | {"csv_path": str(F / "weekly.csv")}
    (path.parent / "fit_config.json").write_text(json.dumps(config), encoding="utf-8")
    monkeypatch.chdir(path.parent)
    assert commands.COMMANDS[name] == ("arima_benchmark", "main", "arima")
    arima_benchmark.main(args)
    assert asked == {**config, "out": "arima"}


def test_one_that_cant_be_compared_is_named_and_keeps_its_verdict(run, tmp_path):
    forecast(tmp_path / "arima", 0.5, data_fingerprint={"file": "other.csv", "sha256": "0" * 64})
    path = run(benchmark="arima")
    assert rdata.load(path).models["hb"].status == "PASS"
    report = build_report(path)
    assert column(report) == {"Hierarchical Bayesian": "Not compared"}
    said = " ".join(slide(report, "A17").footnotes)
    assert "couldn't be compared with a forecast with no media: it was fitted on other data" in said and "better" not in said


def test_a_failed_model_stays_out_of_the_comparison(run, tmp_path):
    forecast(tmp_path / "arima", 0.5)
    report = build_report(run(engines=("hb", "pymc"), spoil="pymc", benchmark="arima"))
    assert column(report) == {"Hierarchical Bayesian": "Worse", "PyMC-Marketing (another fit)": "–"}


def test_a_forecast_that_didnt_converge_is_said_to_be_rough(run, tmp_path):
    forecast(tmp_path / "arima", 2.0, converged=False)
    said = " ".join(slide(build_report(run(benchmark="arima")), "A17").footnotes)
    assert "The forecast's own fit didn't converge" in said


@pytest.mark.parametrize("lang, vs, cells, weak, both, returns", [
    ("en", VS, ("No better", "Better"), "Robyn predicts the weeks left out of the fit no better", "slightly favours "
     "Meridian and Robyn", "Robyn doesn't predict the weeks left out"),
    ("fr", "Vs sans médias", ("Pas meilleur", "Meilleur"), "Robyn ne prédit pas les semaines exclues", "avantage "
     "légèrement Meridian et Robyn", "Robyn ne prédit pas les semaines exclues"),
])
def test_sample_a_says_robyn_doesnt_beat_it(lang, vs, cells, weak, both, returns):
    report = build_report(DATA / "report.json", lang)
    same, better = cells
    assert column(report, vs) == {"PyMC-Marketing": better, "Meridian": better, "Robyn": same}
    said = " ".join(slide(report, "A17").footnotes)
    mape = [("9.0%", "8.7%"), ("9,0", "8,7")][lang == "fr"]
    assert weak in said and both in said and all(m in said for m in mape)
    assert returns in " ".join(next(s for s in report.slides if s.kind == "returns").footnotes)
    assert not [x for s in report.slides if s.section == "business" for x in texts(s) if re.search("MAPE|holdout", x)]


@pytest.mark.parametrize("fmt", ["html", "pptx"])
def test_every_format_draws_it(tmp_path, fmt):
    from rapid_mmm.report import render
    if fmt == "pptx":
        pptx = pytest.importorskip("pptx")
    files = render(build_report(DATA / "report.json"), tmp_path, formats=[fmt], stem="r")
    path = Path(files[fmt])
    if fmt == "html":
        said = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", path.read_text(encoding="utf-8")))
    else:
        said = " ".join(sh.text_frame.text for s in pptx.Presentation(str(path)).slides for sh in s.shapes
                        if sh.has_text_frame)
    assert "No better" in said and re.search("against no media", said, re.I)
    assert "than a forecast with no media" in re.sub(r"\s+", " ", said)


def test_the_french_says_it_too():
    for key in i18n.catalogue("en"):
        if key.startswith(("a17.media", "a17.vs", "note.no_media")):
            assert i18n.catalogue("fr")[key]["text"] != i18n.catalogue("en")[key]["text"]


def test_the_french_run_dashboard_keeps_its_summary_in_french():
    """The forecast adds a sentence to the comparison's summary; one with no
    French turned the whole paragraph into English."""
    made = dashboard.load_run(DATA / "report.json")
    with i18n.use("fr"):
        said = dashboard.build_payload(made.models, made.labels, made)["compare_summary"]
    assert "(en anglais)" not in said and "Autres éléments, hors verdicts" in said
    assert "Meridian et PyMC-Marketing prédisent mieux" in said and "Robyn ne fait pas mieux que" in said
