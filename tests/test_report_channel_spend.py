"""The report's weekly spend includes each creative in its channel (issue 142)."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

pd = pytest.importorskip("pandas")

from rapid_mmm.report import appendix, business, fmt, next_test, scenarios
from rapid_mmm.report.data import load

ROOT = Path(__file__).resolve().parents[1]
SPEND = {
    "search": ["search_spend"],
    "social": ["social_video_15s_spend", "social_video_6s_spend",
               "social_static_a_spend", "social_static_b_spend"],
    "tv": ["tv_brand_30s_spend", "tv_brand_15s_spend", "tv_promo_30s_spend"],
}


@pytest.fixture(params=["creatives", "channel_columns"])
def facts(tmp_path, request):
    source = ROOT / "data" / "hb"
    shutil.copytree(source / "hb_sample", tmp_path / "hb_sample")
    shutil.copy(source / "weekly.csv", tmp_path / "weekly.csv")
    cfg = json.loads((source / "hb_config.json").read_text())
    if request.param == "channel_columns":
        cfg["channel_columns"] = {col: c for c, cols in SPEND.items() for col in cols}
        cfg.pop("creatives")
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    run = {"client": "Synthetic business B", "models": {"hb": {"export": "hb_sample", "engine": "hb"}},
           "date_column": "week", "weekly_data": "weekly.csv", "config": "config.json"}
    path = tmp_path / "report.json"
    path.write_text(json.dumps(run))
    return business.Facts(load(path))


def _totals(f):
    w = f.inp.weekly
    return pd.DataFrame({c: w[cols].sum(axis=1) for c, cols in SPEND.items()}, index=w.index)


def test_investment_and_context_count_every_creative(facts):
    f = facts
    _, _, years, order = business._years(f)
    expected = _totals(f).groupby(years).sum()
    rows = business.investment(f).data["rows"]
    actual = {r["channel"]: r for r in rows if not r.get("total")}
    for c in f.channels:
        assert actual[f.lab(c)]["values"] == [fmt.compact(expected.loc[y, c]) for y in order]
    assert rows[-1]["values"] == [fmt.compact(expected.loc[y].sum()) for y in order]
    panel = business.context(f).data["panels"][1]
    assert panel["values"] == pytest.approx([expected.loc[y].sum() for y in order])


def test_calendar_and_deep_dives_count_all_weeks_on_air(facts):
    f = facts
    w = f.inp.weekly
    totals = _totals(f)
    weekly = totals.groupby(w["week"]).sum().sort_index()
    calendar = appendix.calendar(f).data["cells"]
    for c, cells in zip(f.channels, calendar):
        expected = weekly[c]
        assert [cell["fill"] for cell in cells] == [
            appendix._blend(v / expected.max()) for v in expected
        ]
    dives = appendix.deep_dives(f)
    order = sorted(f.channels, key=lambda c: -f.spend[c])
    for c, slide in zip(order, dives):
        v = weekly[c]
        assert slide.data["kpis"][3][1] == f"{int((v > 0).sum())} / {len(v)}"
        # The example has eight regions, so the deep dive draws the national total.
        (series,) = slide.data["weekly"]["series"]
        assert series["y"] == pytest.approx(v.tolist())


def test_regional_shares_count_every_creative_in_period(facts):
    f = facts
    w = f.inp.weekly
    period = f.inp.period_dates()
    d = w["week"].astype(str)
    mask = (d >= period[0]) & (d <= period[1])
    expected = _totals(f)[mask].groupby(w["region"]).sum()
    actual = scenarios.region_shares(w, f.inp.config, f.channels, period)
    for c in f.channels:
        assert actual[c] == pytest.approx((expected[c] / expected[c].sum()).to_dict())


def test_correlation_uses_channel_totals(facts):
    f = facts
    w = f.inp.weekly.copy()
    # Two channels move together in total even though their last creatives
    # move in opposite directions. Search spends a constant amount.
    w["search_spend"] = 1
    n = pd.Series(range(1, len(w) + 1), index=w.index)
    for c in ("social", "tv"):
        w[SPEND[c]] = 0.0
        w[SPEND[c][0]] = n if c == "social" else 3 * n
        w[SPEND[c][-1]] = n if c == "social" else len(w) - n
    f.inp.weekly = w
    assert set(business._correlated_group(f) or []) == {"social", "tv"}


def test_the_recommended_test_is_sized_on_every_creative(facts):
    data, why = next_test.panel(facts.inp, facts.channels)
    assert why == ""
    w = facts.inp.weekly.sort_values("week")
    totals = _totals(facts)
    for c in facts.channels:
        for region in data.geos:
            rows = w.index[w["region"] == region]
            assert data.spend[c][region] == pytest.approx(totals.loc[rows, c].tolist())
