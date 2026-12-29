"""One name, one thing: a channel with several columns in Robyn, a channel
and a control with the same name, and an export that lists a channel twice."""

import csv
import json
import re
import shutil
from pathlib import Path

import pytest

from rapid_mmm import robyn_export as rx
from rapid_mmm import server
from rapid_mmm.cli import init
from rapid_mmm.errors import UserValueError
from rapid_mmm.export_common import write_export
from rapid_mmm.models import ModelSet
from rapid_mmm.results import MMMResults
from weekly_files import as_csv, config, meridian_config, regional

DATA = Path(__file__).resolve().parents[1] / "data"
FITTED = Path(__file__).resolve().parent / "fixtures" / "robyn_3_12_1"
REFIT = "What to do: give each column its own channel name in the fit config, then fit the model again."
SETTING = "the models setting (MMM_MODELS, or the dashboard's --models)"


def twice(export: str, channel: str = "tv", times: int = 2) -> str:
    return (f"What happened: channel '{channel}' appears {times} times in {export}'s results.\n"
            "Why: only one row per channel can be read, so part of its spend and return would be left out.\n" + REFIT)


def said(call, *args, **options) -> str:
    with pytest.raises(UserValueError) as e:
        call(*args, **options)
    return e.value.message


def rename_rows(folder: Path, old: str, new: str, geo: str | None = None) -> Path:
    """Give one channel's rows another's name, as Robyn's export of a split
    channel did up to 0.12.3."""
    for name in ("channel_summary.csv", "response_curves.csv", "response_curve_draws.csv"):
        with open(folder / name, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        for r in rows:
            if r["channel"] == old and geo in (None, r.get("geo")):
                r["channel"] = new
        (folder / name).write_text(as_csv(rows), encoding="utf-8")
    return folder


def split_export(folder: Path) -> Path:
    """Business F's hb export, by region, with online video's rows called tv."""
    return rename_rows(Path(shutil.copytree(DATA / "business_f" / "hb_fit", folder)), "olv", "tv")


# ----------------------------------------------- Robyn, before the fit

def split_config(folder: Path) -> Path:
    rows = [{**{k: v for k, v in r.items() if k != "tv_spend"}, "tv_brand": r["tv_spend"], "tv_retail": r["olv_spend"]}
            for r in regional()]
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "weekly.csv").write_text(as_csv(rows), encoding="utf-8")
    made = {**config(folder / "weekly.csv", True),
            "channel_columns": {"tv_brand": "tv", "search_spend": "search", "tv_retail": "tv"}}
    (folder / "robyn.json").write_text(json.dumps(made), encoding="utf-8")
    return folder / "robyn.json"


def test_robyn_refuses_a_channel_with_several_columns_before_the_fit(tmp_path, monkeypatch):
    monkeypatch.setattr(rx, "run_robyn", lambda *a, **k: pytest.fail("Robyn ran"))
    cfg, out = split_config(tmp_path), tmp_path / "out"
    refused = ("What happened: channel 'tv' has several channel columns (tv_brand, tv_retail).\n"
               "Why: Robyn models each column separately, and the results hold one spend and one return per channel.\n"
               "What to do: give each column its own channel name, or add them into one column in the file and use that one.")
    assert said(rx.fit, json.loads(cfg.read_text(encoding="utf-8")), out / "robyn_model") == refused
    assert not out.exists()                                     # nothing is left behind
    pytest.importorskip("pandas")
    assert said(rx.main_fit, ["--config", str(cfg), "--out", str(out)]) == refused
    assert not out.exists()


# ------------------------------------------- an export with a channel twice

def test_an_export_with_a_channel_twice_isnt_loaded(tmp_path):
    assert said(MMMResults.load, split_export(tmp_path / "robyn_fit")) == twice("robyn_fit")
    three = rename_rows(split_export(tmp_path / "three"), "search", "tv")
    assert said(MMMResults.load, three) == twice("three", times=3)


def test_a_channel_twice_in_one_region_only_isnt_loaded(tmp_path):
    region = next(r["geo"] for r in regional())
    folder = Path(shutil.copytree(DATA / "business_f" / "hb_fit", tmp_path / "hb_fit"))
    with open(folder / "channel_summary.csv", newline="", encoding="utf-8") as f:
        assert region in {r["geo"] for r in csv.DictReader(f)}
    assert said(MMMResults.load, rename_rows(folder, "olv", "search", geo=region)) == twice("hb_fit", "search")


def test_an_export_by_region_still_loads():
    """It names each channel once per region and once nationally."""
    whole = MMMResults.load(DATA / "business_f" / "hb_fit")
    with open(DATA / "business_f" / "hb_fit" / "channel_summary.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(whole.geos) > 1 and len(rows) == len(whole.channels) * (1 + len(whole.geos))
    for geo, model in [("", whole), *whole.geos.items()]:
        assert {n: c.spend for n, c in model.channels.items()} == {r["channel"]: float(r["spend"]) for r in rows if r["geo"] == geo}


def test_exporting_a_split_model_again_writes_nothing(tmp_path, capsys):
    """The files an export already has are kept, and models.json isn't given
    an export that can't be read."""
    model = Path(shutil.copytree(FITTED, tmp_path / "model"))
    args = ["--model", str(model), "--out", str(tmp_path / "robyn_fit"), "--currency", "USD"]
    rx.main_export(args)
    before = {p.name: p.read_bytes() for p in (tmp_path / "robyn_fit").iterdir()}
    extras = json.loads((model / "extras.json").read_text(encoding="utf-8"))
    extras["channel_names"]["social_spend"] = "tv"
    (model / "extras.json").write_text(json.dumps(extras), encoding="utf-8")
    assert said(rx.main_export, args) == twice("robyn_fit")
    assert {p.name: p.read_bytes() for p in (tmp_path / "robyn_fit").iterdir()} == before
    assert said(rx.main_export, [*args[:3], str(tmp_path / "new"), *args[4:]]) == twice("new")
    assert not (tmp_path / "new").exists()
    assert json.loads((tmp_path / "models.json").read_text(encoding="utf-8")) == {"robyn_fit": "robyn_fit"}


def test_an_export_named_by_a_relative_path_is_named_by_its_folder(tmp_path, monkeypatch):
    folder = split_export(tmp_path / "robyn_fit")
    monkeypatch.chdir(folder)
    assert said(MMMResults.load, ".") == twice("robyn_fit")
    raw, job, extras = rx.load_saved(FITTED)
    extras = {**extras, "channel_names": {**extras["channel_names"], "social_spend": "tv"}}
    assert said(write_export, rx.extract(raw, job, extras), ".") == twice("robyn_fit")


# --------------------------------------------- loading the others meanwhile

def folder_of_models(tmp_path, **more) -> Path:
    split_export(tmp_path / "robyn_fit")
    shutil.copytree(DATA / "business_f" / "pymc_fit", tmp_path / "pymc_fit")
    shutil.copytree(DATA / "business_f" / "hb_fit", tmp_path / "hb_fit")
    (tmp_path / "models.json").write_text(json.dumps({"hb": "hb_fit", "my robyn": "robyn_fit", "pymc": "pymc_fit", **more}),
                                          encoding="utf-8")
    return tmp_path


def test_taking_the_export_out_of_models_json_loads_the_others(tmp_path, monkeypatch):
    models = folder_of_models(tmp_path) / "models.json"
    monkeypatch.setenv("MMM_DATA_DIR", str(tmp_path))
    message = said(server.get_models)
    assert message == twice("robyn_fit") + " To load the other models meanwhile, take my robyn out of models.json."
    # Do what it says, with the app still running.
    name, file = re.search(r"take (.+) out of (\S+)\.$", message).groups()
    listed = json.loads((tmp_path / file).read_text(encoding="utf-8"))
    del listed[name]
    models.write_text(json.dumps(listed), encoding="utf-8")
    assert server.get_models().names == ["hb", "pymc"]


def test_the_file_is_named_as_it_is_called(tmp_path):
    path = folder_of_models(tmp_path) / "models.json"
    path.rename(tmp_path / "client a.json")
    assert said(ModelSet.from_env, {"MMM_MODELS": str(tmp_path / "client a.json")}).endswith(
        " To load the other models meanwhile, take my robyn out of client a.json.")


def test_taking_the_export_out_of_the_models_setting_loads_the_others(tmp_path):
    folder_of_models(tmp_path)
    pairs = {"hb": tmp_path / "hb_fit", "robyn": tmp_path / "robyn_fit", "pymc": tmp_path / "pymc_fit"}
    setting = lambda: ",".join(f"{k}={v}" for k, v in pairs.items())  # noqa: E731
    message = said(ModelSet.from_env, {"MMM_MODELS": setting()})
    assert message == twice("robyn_fit") + f" To load the other models meanwhile, take robyn out of {SETTING}."
    from rapid_mmm.dashboard import load_models
    assert said(load_models, setting()) == message
    del pairs["robyn"]
    assert ModelSet.from_env({"MMM_MODELS": setting()}).names == load_models(setting()).names == ["hb", "pymc"]


def test_only_the_refit_is_said_where_there_is_no_other_model_to_load(tmp_path):
    folder = folder_of_models(tmp_path)
    assert said(ModelSet.from_env, {"MMM_DATA_DIR": str(folder / "robyn_fit")}) == twice("robyn_fit")     # one export
    assert said(ModelSet.load, {"hb": folder / "hb_fit", "robyn": folder / "robyn_fit"}) == twice("robyn_fit")   # a run file
    only = {"robyn": "robyn_fit", "arima": str(DATA / "arima_sample"), "mta": str(DATA / "mta_sample")}
    for listed in ({"robyn": "robyn_fit"}, only):
        (folder / "models.json").write_text(json.dumps(listed), encoding="utf-8")
        assert said(ModelSet.from_env, {"MMM_DATA_DIR": str(folder)}) == twice("robyn_fit")
    # A second entry whose folder is gone is another problem, for later.
    (folder / "models.json").write_text(json.dumps({"robyn": "robyn_fit", "gone": "gone"}), encoding="utf-8")
    assert said(ModelSet.from_env, {"MMM_DATA_DIR": str(folder)}) == twice("robyn_fit")


def test_a_scheduled_refresh_doesnt_name_a_list_nobody_can_edit(tmp_path):
    """It loads the schedule's own fits through a models.json of its own, so
    taking the model out of the reader's wouldn't help."""
    from rapid_mmm.cli.refresh import build_dashboard
    folder = folder_of_models(tmp_path)
    (tmp_path / "build").mkdir()
    fits = {"hb": folder / "hb_fit", "robyn": folder / "robyn_fit"}
    assert said(build_dashboard, fits, None, tmp_path / "build" / "dashboard") == twice("robyn_fit")


# -------------------------------- a channel and a control with one name

SHARED = "Why: channels and controls share one table, so each needs its own name.\n"
TWO_ROLES = ("Why: each column plays one part in the model: date, outcome, region, population, a channel or a control.\n"
             "What to do: give each column one role.")
PROMO = ("What happened: 'promo' is both a channel (promo_spend) and a control.\n" + SHARED +
         "What to do: rename the channel in channel_columns, for example \"promo_spend\": \"promo_media\".")


def promo_file(folder: Path) -> Path:
    """Business F with online video's spend as promo_spend, and a promo flag."""
    folder.mkdir(parents=True, exist_ok=True)
    rows = [{**{k: v for k, v in r.items() if k != "olv_spend"}, "promo_spend": r["olv_spend"], "promo": str(i % 2)}
            for i, r in enumerate(regional())]
    (folder / "weekly.csv").write_text(as_csv(rows), encoding="utf-8")
    return folder / "weekly.csv"


def shared(path: Path, engine: str = "hb", channels: dict | None = None, **more) -> dict:
    channels = channels or {"tv_spend": "tv", "promo_spend": "promo"}
    if engine != "meridian":
        return {**config(path, True), "channel_columns": channels, "control_columns": ["price", "promo"], **more}
    made = meridian_config(path, True)
    made["coord_to_columns"].update(media=list(channels), media_spend=list(channels), controls=["price", "promo"])
    return {**made, "media_to_channel": channels, "media_spend_to_channel": channels, **more}


def check(folder: Path, made: dict):
    from rapid_mmm.diagnose import diagnose
    (folder / "config.json").write_text(json.dumps(made), encoding="utf-8")
    return diagnose(str(folder / "config.json"))


def test_the_data_check_names_a_channel_and_a_control_with_one_name(tmp_path):
    pytest.importorskip("pandas")
    path = promo_file(tmp_path)
    assert said(check, tmp_path, shared(path)) == PROMO
    assert said(check, tmp_path, shared(path, "meridian")) == PROMO.replace(
        "in channel_columns", "in media_to_channel and media_spend_to_channel")
    renamed = {"tv_spend": "tv", "promo_spend": "promo_media"}            # what it says to do
    assert check(tmp_path, shared(path, channels=renamed))["verdict"] != "not ready"
    assert check(tmp_path, shared(path, "meridian", renamed))["verdict"] != "not ready"


def test_every_fit_command_says_it_before_the_fit(tmp_path, monkeypatch):
    pytest.importorskip("pandas")
    from rapid_mmm import hb_export, meridian_export, pymc_export
    path = promo_file(tmp_path)
    for engine, module in {"hb": hb_export, "pymc": pymc_export, "robyn": rx, "meridian": meridian_export}.items():
        monkeypatch.setattr(module, "fit", lambda *a, **k: pytest.fail("a fit ran"))
        cfg = tmp_path / f"{engine}.json"
        cfg.write_text(json.dumps(shared(path, engine)), encoding="utf-8")
        message = said(module.main_fit, ["--config", str(cfg), "--out", str(tmp_path / "out"), "--skip-check", "a reason"])
        assert message.startswith("What happened: 'promo' is both a channel (promo_spend) and a control.\n"), engine


def test_pymc_says_it_when_called_from_python(tmp_path):
    pytest.importorskip("pandas")
    from rapid_mmm import pymc_export
    path = promo_file(tmp_path)
    assert said(pymc_export._read_frame, shared(path)) == PROMO
    frame, channels = pymc_export._read_frame(shared(path, channels={"tv_spend": "tv", "promo_spend": "promo_media"}))
    assert channels == ["tv", "promo_media"] and {"promo", "promo_media"} <= set(frame.columns)


@pytest.mark.parametrize("name", ["promo", "promo_media"])
def test_pymc_can_name_a_channel_like_a_column_the_config_doesnt_use(tmp_path, name):
    """The file can hold a promo flag that isn't a control, or a column with
    the name the message suggests: the fit stopped with a Python error."""
    pytest.importorskip("pandas")
    from rapid_mmm import pymc_export
    rows = [{"unused": "1", name: str(i % 2), **{k: v for k, v in r.items() if k != "olv_spend"}, "promo_spend": r["olv_spend"]}
            for i, r in enumerate(regional())]
    (tmp_path / "weekly.csv").write_text(as_csv(rows), encoding="utf-8")
    made = {**config(tmp_path / "weekly.csv", True), "channel_columns": {"tv_spend": "tv", "promo_spend": name}}
    frame, channels = pymc_export._read_frame(made)
    assert channels == ["tv", name] and frame.columns.is_unique
    assert frame[name].tolist() == [float(r["promo_spend"]) for r in rows]
    assert {"date", "geo", "revenue", "price", "unused", "tv"} <= set(frame.columns)
    # Two channels can swap names with columns, and nothing is left out.
    swapped, channels = pymc_export._read_frame({**made, "channel_columns": {"tv_spend": "promo_spend", "promo_spend": "tv_spend"}})
    assert channels == ["promo_spend", "tv_spend"] and len(swapped.columns) == len(rows[0])
    assert swapped["tv_spend"].tolist() == [float(r["promo_spend"]) for r in rows]


@pytest.mark.parametrize("name", ["date", "geo", "revenue"])
def test_pymc_never_drops_a_column_the_model_needs(tmp_path, name):
    """A channel named like the date, the region or the outcome still can't
    be fitted: both columns stay, and PyMC-Marketing stops on them."""
    pytest.importorskip("pandas")
    from rapid_mmm import pymc_export
    path = promo_file(tmp_path)
    frame, _ = pymc_export._read_frame({**config(path, True), "channel_columns": {"tv_spend": "tv", "promo_spend": name}})
    assert list(frame.columns).count(name) == 2


@pytest.mark.parametrize("made, what, step", [
    # Every column of the channel has to be renamed.
    ({"channel_columns": {"promo_a": "promo", "promo_b": "promo"}}, "a channel (promo_a, promo_b)",
     'channel_columns, for example "promo_a": "promo_media", "promo_b": "promo_media".'),
    # The name it suggests must be free.
    ({"channel_columns": {"promo_spend": "promo", "x": "promo_media"}}, "a channel (promo_spend)",
     'channel_columns, for example "promo_spend": "promo_media_2".'),
    ({"channel_columns": {"promo_spend": "promo"}, "control_columns": ["promo", "promo_media", "promo_media_2"]},
     "a channel (promo_spend)", 'channel_columns, for example "promo_spend": "promo_media_3".'),
    # hb's creatives name the channel first, then the creative.
    ({"channel_columns": {"tv_spend": "tv"}, "creatives": {"spend_columns": {"promo_a": ["promo", "A"]}}},
     "a channel (promo_a)", 'creatives.spend_columns, for example "promo_a": ["promo_media", "A"].'),
    ({"creatives": {"spend_columns": {"promo_a": "promo"}}}, "a channel (promo_a)",
     'creatives.spend_columns, for example "promo_a": "promo_media".'),
    # Accents are written as they are, not as codes.
    ({"channel_columns": {"dépense_promo": "promo"}}, "a channel (dépense_promo)",
     'channel_columns, for example "dépense_promo": "promo_media".'),
    # Meridian's reach and frequency channels have keys of their own.
    ({"coord_to_columns": {"controls": ["promo"], "reach": ["r"], "frequency": ["f"], "rf_spend": ["promo_spend"]},
      "reach_to_channel": {"r": "promo"}, "frequency_to_channel": {"f": "promo"}, "rf_spend_to_channel": {"promo_spend": "promo"}},
     "a channel (promo_spend)",
     'reach_to_channel, frequency_to_channel and rf_spend_to_channel, for example "promo_spend": "promo_media".')])
def test_the_step_fits_the_config(made, what, step):
    from rapid_mmm.data_file import check_names
    assert said(check_names, {"control_columns": ["promo"], **made}) == (
        f"What happened: 'promo' is both {what} and a control.\n{SHARED}What to do: rename the channel in {step}")


@pytest.mark.parametrize("made, roles", [
    ({"channel_columns": {"tv_spend": "tv", "promo": "promo"}, "control_columns": ["promo"]}, "channel_columns and control_columns"),
    ({"channel_columns": ["tv_spend", "promo"], "control_columns": ["promo"]}, "channel_columns and control_columns"),
    ({"channel_columns": {"promo_b": "promo", "promo": "promo"}, "control_columns": ["promo"]}, "channel_columns and control_columns"),
    ({"creatives": {"spend_columns": {"promo": ["promo", "A"]}}, "control_columns": ["promo"]}, "creatives.spend_columns and control_columns"),
    ({"coord_to_columns": {"media": ["promo"], "media_spend": ["promo"], "controls": ["promo"]}}, "media_spend and controls"),
    ({"coord_to_columns": {"rf_spend": ["promo"], "controls": ["promo"]}}, "rf_spend and controls")])
def test_one_column_as_a_channel_and_a_control_is_given_two_roles(made, roles):
    """A new name wouldn't help there."""
    from rapid_mmm.data_file import check_names
    assert said(check_names, made) == f"What happened: the column 'promo' is given two roles ({roles}).\n{TWO_ROLES}"


def test_names_that_dont_clash_pass():
    from rapid_mmm.data_file import check_names
    for made in ({}, {"channel_columns": {"promo_spend": "tv"}, "control_columns": ["promo"]},
                 {"channel_columns": {"promo_spend": "promo"}}, {"channel_columns": {"promo_spend": "promo"}, "control_columns": None},
                 {"channel_columns": {"tv_a": "tv", "tv_b": "tv"}, "control_columns": ["Tv", "tv_c"]},
                 {"coord_to_columns": {"media_spend": ["a"], "controls": ["promo"]}, "media_spend_to_channel": {"a": "tv"}}):
        check_names(made)


def test_init_says_it_before_it_writes_anything(tmp_path):
    path, out = promo_file(tmp_path), tmp_path / "models"
    given = {"date": "date", "outcome": "revenue", "geo": "geo", "controls": ["promo"]}
    refused = ("What happened: 'promo' is both a channel (promo_spend) and a control.\n" + SHARED +
               "What to do: rename the channel, e.g. --channels {}.")
    message = said(init.create, path, {**given, "channels": ["tv_spend", "promo_spend"]}, out)
    assert message == refused.format("promo_spend=promo_media") and not out.exists()
    taken = said(init.create, path, {**given, "channels": ["tv_spend=promo_media", "promo_spend"]}, out)
    assert taken == refused.format("promo_spend=promo_media_2")
    renamed = re.search(r"--channels (\S+)\.$", message).group(1)          # what it says to do
    made = init.create(path, {**given, "channels": ["tv_spend", renamed]}, out)
    assert made.roles["channels"] == {"tv_spend": "tv", "promo_spend": "promo_media"} and (out / "configs" / "hb.json").is_file()


def test_inits_suggestion_can_be_typed(monkeypatch):
    """A column of the file isn't suggested as a name, and a column with a
    space is quoted for the shell."""
    from rapid_mmm.cli import connect
    monkeypatch.setattr(connect, "this_platform", lambda: "win32")
    columns = ["date", "y", "promo", "promo spend", "promo_media"]
    roles = {"date": "date", "outcome": "y", "channels": ["promo spend=promo"], "controls": ["promo"]}
    assert said(init.check_roles, Path("weekly.csv"), columns, roles).endswith(
        'rename the channel, e.g. --channels "promo spend=promo_media_2".')
