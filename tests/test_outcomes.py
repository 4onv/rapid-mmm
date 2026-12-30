"""What an export says about its outcome, and whether that is a count: what a
name says, the label each engine's own commands write (issue 152), and the one
rule that the dashboard, the budget tools, a scheduled refresh and the client
report ask (issue 153)."""

import json
import re
import unicodedata

import pytest

pytest.importorskip("pandas")

from engine_commands import ENGINES, FITS, engine_free, info, model_of, project  # noqa: F401  (a fixture)
from rapid_mmm import calibrate, meridian_export, outcomes
from rapid_mmm.cli import init
from rapid_mmm.errors import UserValueError
from rapid_mmm.export_common import carry_forward
from rapid_mmm.outcomes import Recorded
from weekly_files import CONTROLS, SPEND, _Reached, as_csv, fake_meridian, meridian_config, regional

# Told their outcome by an option. Meridian's is in its config.
TOLD = [engine for engine in FITS if engine != "meridian"]


# ----------------------------------------------------------- what a name says

@pytest.mark.parametrize("says, names", [
    ("money", ["revenue", "Revenue (EUR)", "gmv", "order_value", "Sales value", "Chiffre d'affaires",
               "Chiffre d\u2019affaires", "chiffre_affaires", "CHIFFRE D'AFFAIRES HT", "CA", "CA HT", "ca_ttc",
               "Montant des commandes", "Montant des ventes", "Valeur panier"]),
    ("count", ["orders", "nb_orders", "orders_ca", "sign_ups", "sign-ups", "Sign Ups", "signups", "Commandes",
               "commande", "nb_commandes", "Réservations", unicodedata.normalize("NFD", "Réservations"), "Inscriptions"]),
    # Names for money with a count's word in them, read as counts before.
    ("money", ["order_amount", "Purchase amount", "orders_amount", "sales_amount", "customer_spend", "Commandes HT",
               "Ventes TTC", "Volume d'affaires", "gross_merchandise_volume", "total_payment_volume"]),
    ("count", ["total_orders", "orders_total", "order_total_count", "Total des commandes", "sales_volume",
               "transaction_volume", "full_price_orders", "unit_sales"]),
    (None, ["order_total", "purchase_total", "Total commande", "order_price", "Prix des commandes", "amount_of_orders",
            "amount of sales"]),
    (None, ["sales", "y", "kpi_value", "Ventes", "CA commandes", "CA net", "Total CA", "ca_2024", "montant", "", None])])
def test_a_name_says_money_a_count_or_nothing(says, names):
    assert {name: outcomes.kind(name) for name in names} == dict.fromkeys(names, says)


@pytest.mark.parametrize("test, model, want", [
    ("Commandes", "Chiffre d'affaires", "different"), ("Commandes", "revenue", "different"),
    ("orders", "Commandes", "unknown"), ("sign-ups", "Inscriptions", "unknown"), ("bookings", "Réservations", "unknown"),
    ("orders", "Inscriptions", "different"), ("CA HT", "revenue", "same"), ("Ventes", "revenue", "unknown")])
def test_a_french_name_is_compared_with_an_english_one(test, model, want):
    """A test on orders may be the one on Commandes, and never one on revenue."""
    assert outcomes.compare(test, model) == outcomes.compare(model, test) == want


# ----------------------------------------------------- the label of an export

SAID = {"orders": ("orders", None, "kpi", "name"), "Commandes": ("Commandes", None, "kpi", "name"),
        "revenue": ("revenue", None, "revenue", "name"), "CA": ("CA", None, "revenue", "name"),
        "y": ("y", None, "revenue", "default"), "sales": ("sales", None, "revenue", "default"),
        "an empty option": ("orders", "", "kpi", "name"),
        "orders, given as money": ("orders", "revenue", "revenue", "option"),
        "y, given as a count": ("y", "kpi", "kpi", "option"),
        "revenue, given another name": ("revenue", "orders", "orders", "option")}


@pytest.mark.parametrize("engine", TOLD)
@pytest.mark.parametrize("case", SAID)
def test_a_fit_reads_its_outcome_from_the_columns_name(tmp_path, engine_free, capsys, engine, case):  # noqa: F811
    column, given, outcome, comes_from = SAID[case]
    path, out = project(tmp_path, engine, column), tmp_path / "out"
    FITS[engine](["--config", str(path), "--out", str(out), *([] if given is None else ["--outcome", given])])
    got = info(out)
    assert (got["outcome"], got["outcome_column"], got["outcome_from"]) == (outcome, column, comes_from)
    if engine == "robyn":                                       # and Robyn is told the same
        job = json.loads((out / "robyn_model" / "job.json").read_text(encoding="utf-8"))
        assert job["dep_var_type"] == ("revenue" if outcome == "revenue" else "conversion")
    # Said only when neither the name nor an option says it.
    lines = [line for line in capsys.readouterr().out.splitlines() if "doesn't say whether" in line]
    what, again = (("forecast", "run this again with --outcome kpi.") if engine == "arima" else
                   ("model", "export it again with --outcome kpi. No new fit is needed."))
    assert lines == ([f"The name {column} doesn't say whether it is money or a count, so this {what} is exported as "
                      f"money (revenue). If it is a count, {again}"] if comes_from == "default" else [])


SAYS_REVENUE = "fit.json says the outcome is revenue, but its column, {}, looks like a count."
SAYS_NOTHING = 'fit.json has no "kpi_type", so Meridian takes the outcome as revenue, but its column, {}, looks like a count.'
A_COUNT = 'If it is a count, set "kpi_type" to "non_revenue" there and fit the model again.'
RENAME = ("If it is money, rename the column in the data file, then run rapid-mmm init and the fit again: no client report is "
          "built until then.")
IN_ITS_CONFIG = {
    "a count": ("orders", "non_revenue", "kpi", "config", "label", None),
    "a count, as init wrote it": ("orders", "non-revenue", "kpi", "config", "label", None),
    "money": ("orders", "revenue", "revenue", "config", None, f"{SAYS_REVENUE} {A_COUNT}"),
    "not said": ("orders", None, "revenue", "default", "column",
                 f'{SAYS_NOTHING} {A_COUNT} If it is money, set "kpi_type" to "revenue" and export the model again with '
                 "--config: no client report is built until then."),
    # init couldn't read these before 0.12.4 and wrote revenue by itself, so that isn't somebody's choice.
    **{column: (column, "revenue", "revenue", "default", "column", f"{SAYS_REVENUE} {A_COUNT} {RENAME}")
       for column in ("sign_ups", "Commandes", "Inscriptions", "Réservations")},
    "sign_ups, not said": ("sign_ups", None, "revenue", "default", "column", f"{SAYS_NOTHING} {A_COUNT} {RENAME}"),
    "sign_ups, a count": ("sign_ups", "non_revenue", "kpi", "config", "label", None)}


@pytest.mark.parametrize("case", IN_ITS_CONFIG)
def test_a_meridian_export_says_whether_its_config_settles_the_outcome(tmp_path, engine_free, capsys, case):  # noqa: F811
    column, kpi_type, outcome, comes_from, says, before = IN_ITS_CONFIG[case]
    path, out = project(tmp_path, "meridian", column, **({"kpi_type": kpi_type} if kpi_type else {})), tmp_path / "out"
    meridian_export.main_fit(["--config", str(path), "--out", str(out)])
    got = info(out)
    assert (got["outcome"], got["outcome_column"], got["outcome_from"]) == (outcome, column, comes_from)
    assert outcomes.says_count(Recorded.of({**got, "engine": "Google Meridian 2.2.2"})) == says
    # Meridian takes it as revenue without a word, so the command says it before the fit.
    lines = [line for line in capsys.readouterr().out.splitlines() if "looks like a count" in line]
    assert lines == ([before.format(column)] if before else [])


@pytest.mark.parametrize("read, names", [
    (False, ["sign_ups", "sign-ups", "Sign Ups", "Commandes", "commande", "nb_commandes", "Inscriptions", "Réservations",
             "reservation"]),
    (True, ["orders", "signups", "Bookings", "orders_ca", "revenue", "sales", "Chiffre d'affaires", "Montant des commandes",
            "", None])])
def test_which_names_init_took_for_money_by_itself(read, names):
    """Until 0.12.4 it read no French and no sign_ups. A name it did read has
    the kpi_type its name says, or the one somebody gave."""
    assert {name: outcomes.misread(name) for name in names} == dict.fromkeys(names, not read)


@pytest.mark.parametrize("fitted, now, outcome, says", [("revenue", "non_revenue", "revenue", "column"),
                                                        ("non_revenue", "revenue", "kpi", "label")])
def test_a_kpi_type_changed_since_the_fit_doesnt_say_what_the_model_is(tmp_path, engine_free, fitted, now,  # noqa: F811
                                                                       outcome, says):
    """Setting it to a count and only exporting again would record the old
    label as somebody's choice, and orders would have a currency."""
    path, out = project(tmp_path, "meridian", "orders", kpi_type=fitted), tmp_path / "out"
    meridian_export.main_fit(["--config", str(path), "--out", str(out)])
    assert info(out)["outcome_from"] == "config"
    path.write_text(path.read_text(encoding="utf-8").replace(f'"{fitted}"', f'"{now}"'), encoding="utf-8")
    meridian_export.main_export(["--model", str(model_of("meridian", out)), "--out", str(out), "--config", str(path)])
    got = Recorded.of({**info(out), "engine": "Google Meridian 2.2.2"})
    assert (got.outcome, got.outcome_from) == (outcome, "default") and outcomes.says_count(got) == says


@pytest.mark.parametrize("column", ["orders", "sign_ups"])
def test_a_count_with_a_price_is_money_in_meridian(tmp_path, engine_free, capsys, column):  # noqa: F811
    """With a column for what one is worth, Meridian's results are in revenue."""
    path, out = project(tmp_path, "meridian", column, kpi_type="non_revenue"), tmp_path / "out"
    made = json.loads(path.read_text(encoding="utf-8"))
    made["coord_to_columns"]["revenue_per_kpi"] = "price"
    path.write_text(json.dumps(made), encoding="utf-8")
    meridian_export.main_fit(["--config", str(path), "--out", str(out)])
    got = Recorded.of({**info(out), "engine": "Google Meridian 2.2.2"})
    assert (got.outcome, got.outcome_from) == ("revenue", "config") and outcomes.says_count(got) is None
    assert "looks like a count" not in capsys.readouterr().out


@pytest.mark.parametrize("kpi_type, given", [("non-revenue", "non_revenue"), ("non_revenue", "non_revenue"),
                                             ("revenue", "revenue"), (None, "revenue")])
def test_meridian_gets_a_kpi_type_it_accepts(tmp_path, kpi_type, given):
    """It takes "revenue" and "non_revenue" and stops on anything else, and
    init wrote "non-revenue" from 0.12.0 to 0.12.3."""
    (tmp_path / "weekly.csv").write_text(as_csv(regional()), encoding="utf-8")
    config = {**meridian_config(tmp_path / "weekly.csv", True), **({"kpi_type": kpi_type} if kpi_type else {})}
    with fake_meridian() as seen, pytest.raises(_Reached):
        meridian_export.build_model(config)
    assert seen["kpi_type"] == given
    test = {"channel": "tv", "roi": 1.2, "standard_error": 0.3, "start_date": "2025-01-06", "end_date": "2025-03-03",
            "total_spend": 1000, **({"kpi_type": kpi_type} if kpi_type else {})}
    assert meridian_export.parse_calibration([test])[0]["kpi_type"] == given
    assert calibrate.model_measures("meridian", config)["outcome_kind"] == (
        None if kpi_type is None else "money" if kpi_type == "revenue" else "count")


def test_a_kpi_type_that_isnt_one_is_refused():
    with pytest.raises(UserValueError, match="must be 'revenue' or 'non_revenue', got 'orders'"):
        meridian_export.parse_calibration([{
            "channel": "tv", "roi": 1.2, "standard_error": 0.3, "start_date": "2025-01-06", "end_date": "2025-03-03",
            "total_spend": 1000, "kpi_type": "orders"}])


@pytest.mark.parametrize("column, answer, given, outcome", [
    ("orders", None, "", "kpi"), ("revenue", None, "", "revenue"), ("sales", None, "", "revenue"),
    ("sales", "non-revenue", "kpi", "kpi"), ("sales", "revenue", "revenue", "revenue"),
    ("bookings", "revenue", "revenue", "revenue"), ("revenue", "revenue", "", "revenue")])
def test_inits_fit_commands_give_every_engine_one_outcome(tmp_path, engine_free, capsys, column, answer, given,  # noqa: F811
                                                          outcome):
    """Run as printed: --outcome is there only when the fit would read
    something else from the name, or ask again about an answered question."""
    project(tmp_path, "hb", column)
    roles = {"date": "date", "geo": "geo", "outcome": column, "controls": CONTROLS, "channels": list(SPEND)}
    made = init.create(tmp_path / "weekly.csv", roles, tmp_path / "models", kpi_type=answer)
    assert made.outcome == given
    capsys.readouterr()
    for line in init.fit_lines(made.out, made.outcome):
        engine = line.split(":")[0].strip()
        args = [part for flag, quoted, plain in re.findall(r'(--[a-z]+) (?:"([^"]+)"|(\S+))', line)
                for part in (flag, quoted or plain)]
        FITS[engine](args)
        assert info(made.out / engine)["outcome"] == outcome, engine
        assert ("--outcome" in args) is (bool(given) and engine != "meridian")
        asked = "doesn't say whether" in capsys.readouterr().out
        assert asked is (column == "sales" and answer is None and engine != "meridian"), engine


# ---------------------------------------------------- the export of a saved fit

@pytest.mark.parametrize("engine", [e for e in ENGINES if e != "meridian"])
def test_exporting_the_same_fit_again_keeps_what_someone_gave(tmp_path, engine_free, capsys, engine):  # noqa: F811
    path, out, module = project(tmp_path, engine, "y"), tmp_path / "out", ENGINES[engine]
    module.main_fit(["--config", str(path), "--out", str(out), "--outcome", "orders", "--model-name", "Shop"])
    fitted = info(out)
    again = ["--model", str(model_of(engine, out)), "--out", str(out)]
    capsys.readouterr()
    module.main_export(again)
    assert info(out) == fitted and fitted["outcome_from"] == "option"
    said = capsys.readouterr().out
    assert re.search(r"Kept from the previous export \(the same fit\): .*outcome, model_name\.", said)
    assert "doesn't say whether" not in said
    module.main_export([*again, "--outcome", "revenue", "--model-name", "Other"])         # what is given wins
    assert {k: info(out)[k] for k in ("outcome", "outcome_from", "model_name")} == {
        "outcome": "revenue", "outcome_from": "option", "model_name": "Other"}
    module.main_export(["--model", str(model_of(engine, out)), "--out", str(tmp_path / "new")])
    assert info(tmp_path / "new")["outcome_from"] == "default"                            # nothing there to keep
    assert info(tmp_path / "new")["model_name"] == f"{engine}-mmm"
    assert "The name y doesn't say whether it is money or a count" in capsys.readouterr().out


def test_meridian_keeps_its_column_and_name_without_the_config(tmp_path, engine_free):  # noqa: F811
    path, out = project(tmp_path, "meridian", "orders", kpi_type="non_revenue"), tmp_path / "out"
    meridian_export.main_fit(["--config", str(path), "--out", str(out), "--model-name", "Shop"])
    fitted = info(out)
    meridian_export.main_export(["--model", str(model_of("meridian", out)), "--out", str(out)])
    assert info(out) == fitted
    meridian_export.main_export(["--model", str(model_of("meridian", out)), "--out", str(tmp_path / "new")])
    assert not {"outcome_column", "outcome_from"} & set(info(tmp_path / "new"))


def test_an_older_meridian_export_of_a_count_isnt_one_told_by_an_option(tmp_path, engine_free):  # noqa: F811
    """Its label comes from the model, and its command has no --outcome."""
    path, out = project(tmp_path, "meridian", "orders", kpi_type="non_revenue"), tmp_path / "out"
    meridian_export.main_fit(["--config", str(path), "--out", str(out)])
    old = {k: v for k, v in info(out).items() if k not in ("outcome_column", "outcome_from")}
    (out / "model_info.json").write_text(json.dumps({**old, "engine": "Google Meridian 2.2.2"}), encoding="utf-8")
    meridian_export.main_export(["--model", str(model_of("meridian", out)), "--out", str(out), "--config", str(path)])
    assert info(out) == {**old, "outcome_column": "orders", "outcome_from": "config"}


OLD = {"revenue, the default then": ({"outcome": "revenue"}, "kpi", "name"),
       "a count someone gave": ({"outcome": "orders"}, "orders", "option"),
       "money someone gave to 0.12.4": ({"outcome": "revenue", "outcome_from": "option"}, "revenue", "option"),
       "read from its name": ({"outcome": "kpi", "outcome_from": "name"}, "kpi", "name")}


@pytest.mark.parametrize("engine", [e for e in ENGINES if e != "meridian"])
@pytest.mark.parametrize("case", OLD)
def test_an_older_export_of_orders_becomes_a_count_without_a_new_fit(tmp_path, engine_free, engine, case):  # noqa: F811
    """0.12.3 fitted orders and wrote revenue. Nobody chose that, so
    exporting the same fit again corrects it; what someone gave stays."""
    was, outcome, comes_from = OLD[case]
    path, out, module = project(tmp_path, engine, "orders"), tmp_path / "out", ENGINES[engine]
    module.main_fit(["--config", str(path), "--out", str(out)])
    old = {k: v for k, v in info(out).items() if k not in ("outcome_column", "outcome_from")}
    (out / "model_info.json").write_text(json.dumps({**old, **was}), encoding="utf-8")
    module.main_export(["--model", str(model_of(engine, out)), "--out", str(out)])
    assert info(out) == {**old, "outcome": outcome, "outcome_column": "orders", "outcome_from": comes_from}


@pytest.mark.parametrize("was, now, said", [
    ({"outcome": "orders"}, {"outcome": "revenue", "outcome_from": "default"},
     ' That export\'s outcome was given as "orders", and this one says "revenue". If "orders" is right, export again '
     'with --outcome "orders".'),
    ({"outcome": "kpi", "outcome_from": "option"}, {"outcome": "KPI", "outcome_from": "name"}, ""),
    ({"outcome": "kpi", "outcome_from": "name"}, {"outcome": "revenue", "outcome_from": "default"}, ""),
    ({"outcome": "orders"}, {"outcome": "revenue", "outcome_from": "option"}, "")])
def test_an_outcome_isnt_kept_from_another_fit_and_that_is_said(tmp_path, was, now, said):
    (tmp_path / "model_info.json").write_text(json.dumps(now), encoding="utf-8")
    kept, note = carry_forward(tmp_path, {"model_name": "Shop", **was}, tmp_path / "model", named=False)
    assert kept == [] and info(tmp_path) == now
    assert note.startswith("Not kept from the previous export") and note.endswith(f"weren't carried over.{said}")


# ------------------------------------------- the one rule: is this a count?

def said_by(outcome, column="", comes_from="", engine="rapid-mmm hb (PyMC 6.4.0)") -> Recorded:
    return Recorded(outcome, column, comes_from, engine)


HB, MERIDIAN = {"target_column": "orders"}, {"coord_to_columns": {"kpi": "orders"}}
IN_MERIDIAN = said_by("revenue", engine="Google Meridian 2.2.2")                 # made before 0.12.4


def fitted_on(column: str, kpi_type: str, **coords) -> dict:
    return {"coord_to_columns": {"kpi": column, **coords}, "kpi_type": kpi_type}


@pytest.mark.parametrize("model, config, says", [
    *((said_by(label), None, "label") for label in ("kpi", "KPI", "orders", "Conversions", "non_revenue", "Commandes")),
    *((said_by(label), None, None) for label in ("revenue", "order_value", "sales", "y", "")),
    # Made before 0.12.4, when every fit said revenue: the fit config has the column.
    (said_by("revenue"), HB, "column"), (said_by("Revenue"), HB, "column"),
    (said_by("revenue"), {"target_column": "y"}, None), (said_by("revenue"), {}, None), (said_by("sales"), HB, None),
    (IN_MERIDIAN, MERIDIAN, "column"),
    # A kpi_type is someone's choice for Meridian, and for no other engine.
    (IN_MERIDIAN, fitted_on("orders", "revenue"), None), (IN_MERIDIAN, fitted_on("bookings", "revenue"), None),
    (said_by("revenue"), fitted_on("orders", "revenue"), "column"),
    # Orders can have been worth revenue to Meridian (revenue_per_kpi), and only its own config shows that.
    (said_by("revenue", "orders", "", "Google Meridian 2.2.2"), None, None), (IN_MERIDIAN, HB, None),
    # 0.3.0 named the engine only as the source of its health figures.
    (Recorded.of({"outcome": "revenue", "outcome_column": "orders", "health": {"source": "Google Meridian"}}), None, None),
    # init wrote it by itself for a name it couldn't read before 0.12.4, so nobody chose that.
    *((IN_MERIDIAN, fitted_on(name, "revenue"), "column") for name in ("sign_ups", "Commandes", "Réservations")),
    # A count that has a price per unit gives revenue. Without one, the config was changed after the fit.
    (IN_MERIDIAN, fitted_on("orders", "non_revenue", revenue_per_kpi="price"), None),
    (IN_MERIDIAN, fitted_on("orders", "non_revenue"), "column"), (IN_MERIDIAN, fitted_on("orders", "non-revenue"), "column"),
    # From 0.12.4 an export records its column, and who said what it is.
    (said_by("revenue", "bookings", "option"), None, None), (said_by("revenue", "bookings", "config"), None, None),
    (said_by("revenue", "sign_ups", "config", "Google Meridian 2.2.2"), None, None),
    (said_by("revenue", "orders", "default", "Google Meridian 2.2.2"), None, "column"),
    (said_by("revenue", "y", "default"), HB, None)])
def test_what_says_that_an_outcome_is_a_count(model, config, says):
    assert outcomes.says_count(model, config) == says
    assert outcomes.counts({"m": model}, {"m": config, "other": MERIDIAN}) == ({"m": says} if says else {})


@pytest.mark.parametrize("model, config, label", [
    (said_by("revenue"), HB, "kpi"), (said_by("revenue"), None, "revenue"), (said_by("Orders"), None, "Orders"),
    (IN_MERIDIAN, MERIDIAN, "orders fitted as revenue"), (IN_MERIDIAN, fitted_on("orders", "revenue"), "revenue"),
    (IN_MERIDIAN, fitted_on("Commandes", "revenue"), "Commandes fitted as revenue"),
    (said_by("kpi", "orders", "config", "Google Meridian 2.2.2"), None, "kpi")])
def test_the_label_that_models_are_compared_by(model, config, label):
    """Two with the same label must agree on whether spend comes off, because
    one answer is written for both. Meridian fitted those orders as money, so
    neither ``kpi`` nor ``revenue`` would do for it."""
    assert outcomes.label_of(model, config) == label


def test_each_model_goes_by_its_own_config_before_the_run_files(tmp_path):
    """A run file names one config for all its models, often another engine's."""
    def write(name: str, config) -> None:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(config if isinstance(config, str) else json.dumps(config), encoding="utf-8")
    money, shared = fitted_on("bookings", "revenue"), {"target_column": "bookings"}
    write("models/configs/meridian.json", money)
    write("models/configs/damaged.json", "{")
    write("models/configs/empty.json", {})
    write("shared.json", shared)
    names = ("meridian", "hb", "damaged", "empty")
    run = {"models": {name: {"export": f"models/{name}"} for name in names}}

    def read(path):
        return json.loads(path.read_text(encoding="utf-8"))
    configs = outcomes.run_configs({**run, "config": "shared.json"}, tmp_path, read)
    assert configs == {"meridian": money, "hb": shared, "damaged": shared, "empty": shared}
    assert outcomes.run_configs(run, tmp_path, read) == {"meridian": money}
    models = {"meridian": IN_MERIDIAN, "hb": said_by("revenue")}
    assert outcomes.counts(models, configs) == {"hb": "column"}


def test_only_the_models_of_a_count_are_named():
    models = {"hb": said_by("kpi", "orders", "name"), "pymc": said_by("revenue", "revenue", "name"),
              "robyn": said_by("revenue", "bookings", "option"), "meridian": said_by("sales")}
    assert outcomes.counts(models) == {"hb": "label"}


@pytest.mark.parametrize("model, config, name", [
    (said_by("kpi", "orders", "name"), None, "orders"), (said_by("kpi"), HB, "orders"), (said_by("kpi"), None, ""),
    (said_by("Sign-ups", "y", "option"), None, "Sign-ups"), (said_by("revenue"), HB, "orders")])
def test_a_count_is_called_by_its_own_name(model, config, name):
    assert outcomes.name_of(model, config) == name
