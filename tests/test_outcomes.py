"""What each engine is told about its outcome: Meridian's word for a count
(issue 169)."""

import pytest

pytest.importorskip("pandas")

from rapid_mmm import calibrate, meridian_export
from rapid_mmm.errors import UserValueError
from weekly_files import _Reached, as_csv, fake_meridian, meridian_config, regional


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
