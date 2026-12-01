from datetime import date
from pathlib import Path

from sofr_curve.csv_market_data import HistoricalMarketData
from sofr_curve.sofr_futures import decompose_sofr_future


def test_uploaded_histories_build_may_1_snapshot():
    data_dir = Path(__file__).resolve().parents[2] / "data"
    history = HistoricalMarketData.from_directory(data_dir)
    snapshot = history.snapshot(date(2026, 5, 1))

    assert snapshot.overnight_sofr == 0.0364
    assert snapshot.overnight_effr == 0.0364
    assert len(snapshot.sofr_swaps) == 12
    active = [f for f in snapshot.sofr_futures if f.reference_start < snapshot.valuation_date < f.reference_end]
    assert [f.contract_code for f in active] == ["SFRH26"]

    split = decompose_sofr_future(
        active[0], snapshot.valuation_date, history.calendar, dict(snapshot.realized_sofr)
    )
    assert split.realized_days > 0
    assert split.remaining_days > 0
