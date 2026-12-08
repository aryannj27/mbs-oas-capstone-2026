from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Iterable

from dateutil.relativedelta import relativedelta

from .calendars import BusinessCalendar
from .instruments import FedFundsFuture, SofrFuture, make_sofr_swap
from .market_data import MarketSnapshot


MONTH_CODES = {
    "F": 1, "G": 2, "H": 3, "J": 4, "K": 5, "M": 6,
    "N": 7, "Q": 8, "U": 9, "V": 10, "X": 11, "Z": 12,
}

# Policy-rate effective dates are the business day after the scheduled
# meeting decision.  The source calendar is documented in README.md.
DEFAULT_FOMC_EFFECTIVE_DATES = (
    date(2026, 1, 29), date(2026, 3, 19), date(2026, 4, 30),
    date(2026, 6, 18), date(2026, 7, 30), date(2026, 9, 17),
    date(2026, 10, 29), date(2026, 12, 10),
    date(2027, 1, 28), date(2027, 3, 18), date(2027, 4, 29),
    date(2027, 6, 10), date(2027, 7, 29), date(2027, 9, 16),
    date(2027, 10, 28), date(2027, 12, 9),
    date(2028, 1, 27),
)


def _parse_date(text: str) -> date:
    return datetime.strptime(text.strip(), "%m/%d/%Y").date()


def _read_wide_history(path: Path) -> tuple[list[str], dict[date, dict[str, float | None]]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or len(reader.fieldnames) < 2:
            raise ValueError(f"{path.name}: expected a date column and at least one data column")
        date_column = reader.fieldnames[0]
        value_columns = [x.strip() for x in reader.fieldnames[1:]]
        rows: dict[date, dict[str, float | None]] = {}
        for raw in reader:
            d = _parse_date(raw[date_column])
            values: dict[str, float | None] = {}
            for original, cleaned in zip(reader.fieldnames[1:], value_columns):
                text = (raw.get(original) or "").strip()
                values[cleaned] = None if text == "" else float(text)
            rows[d] = values
    return value_columns, rows


def _contract_year(text: str) -> int:
    value = int(text)
    return 2020 + value if len(text) == 1 else 2000 + value


def _parse_contract(header: str, prefix: str) -> tuple[int, int, str]:
    ticker = header.split()[0].upper()
    match = re.fullmatch(rf"{re.escape(prefix)}([FGHJKMNQUVXZ])(\d{{1,2}})", ticker)
    if not match:
        raise ValueError(f"Unrecognized {prefix} contract header: {header}")
    month = MONTH_CODES[match.group(1)]
    year = _contract_year(match.group(2))
    return year, month, ticker


def _third_wednesday(year: int, month: int) -> date:
    first = date(year, month, 1)
    return first + timedelta(days=(2 - first.weekday()) % 7 + 14)


def _weekday_gaps(dates: Iterable[date]) -> frozenset[date]:
    ordered = sorted(set(dates))
    if not ordered:
        return frozenset()
    observed = set(ordered)
    missing = set()
    d = ordered[0]
    while d <= ordered[-1]:
        if d.weekday() < 5 and d not in observed:
            missing.add(d)
        d += timedelta(days=1)
    return frozenset(missing)


@dataclass(frozen=True)
class HistoricalCsvPaths:
    fed_funds_futures: Path
    overnight_rates: Path
    sofr_futures: Path
    sofr_swaps: Path

    @classmethod
    def from_directory(cls, directory: str | Path) -> "HistoricalCsvPaths":
        root = Path(directory)
        overnight = root / "OvernightRates202602to08.csv"
        if not overnight.exists():
            overnight = root / "OvernightRates202602to08(1).csv"
        swaps = root / "SOFRSwapdataCSV.csv"
        if not swaps.exists():
            swaps = root / "SOFRSwapdataCSV(1).csv"
        return cls(
            fed_funds_futures=root / "FedFundsFuturesData.csv",
            overnight_rates=overnight,
            sofr_futures=root / "SOFRFuturesData.csv",
            sofr_swaps=swaps,
        )


class HistoricalMarketData:
    """Load the four Bloomberg-style wide CSV histories used by the package."""

    def __init__(self, paths: HistoricalCsvPaths):
        self.paths = paths
        self.ff_columns, self.ff_rows = _read_wide_history(paths.fed_funds_futures)
        self.overnight_columns, self.overnight_rows = _read_wide_history(paths.overnight_rates)
        self.sr3_columns, self.sr3_rows = _read_wide_history(paths.sofr_futures)
        self.swap_columns, self.swap_rows = _read_wide_history(paths.sofr_swaps)
        self.calendar = BusinessCalendar.from_holidays(_weekday_gaps(self.overnight_rows))

    @classmethod
    def from_directory(cls, directory: str | Path) -> "HistoricalMarketData":
        return cls(HistoricalCsvPaths.from_directory(directory))

    @property
    def available_dates(self) -> tuple[date, ...]:
        common = set(self.ff_rows) & set(self.overnight_rows) & set(self.sr3_rows) & set(self.swap_rows)
        return tuple(sorted(common))

    @staticmethod
    def _require_row(rows: dict[date, dict[str, float | None]], valuation_date: date, label: str):
        try:
            return rows[valuation_date]
        except KeyError as exc:
            raise KeyError(f"No {label} row for {valuation_date.isoformat()}") from exc

    def snapshot(
        self,
        valuation_date: date,
        fomc_effective_dates: Iterable[date] = DEFAULT_FOMC_EFFECTIVE_DATES,
    ) -> MarketSnapshot:
        ff_row = self._require_row(self.ff_rows, valuation_date, "Fed Funds futures")
        sr3_row = self._require_row(self.sr3_rows, valuation_date, "SOFR futures")
        swap_row = self._require_row(self.swap_rows, valuation_date, "SOFR swap")
        overnight_row = self._require_row(self.overnight_rows, valuation_date, "overnight-rate")

        fed_funds = []
        for header in self.ff_columns:
            price = ff_row.get(header)
            if price is None:
                continue
            year, month, ticker = _parse_contract(header, "FF")
            start = date(year, month, 1)
            end = start + relativedelta(months=1)
            if end > valuation_date:
                fed_funds.append(FedFundsFuture(start, end, price, contract_code=ticker))

        sofr_futures = []
        for header in self.sr3_columns:
            price = sr3_row.get(header)
            if price is None:
                continue
            year, month, ticker = _parse_contract(header, "SFR")
            start = _third_wednesday(year, month)
            end_seed = date(year, month, 1) + relativedelta(months=3)
            end = _third_wednesday(end_seed.year, end_seed.month)
            if end > valuation_date:
                sofr_futures.append(SofrFuture(start, end, price, contract_code=ticker))

        sofr_swaps = []
        for header in self.swap_columns:
            rate_percent = swap_row.get(header)
            if rate_percent is None:
                continue
            match = re.match(r"USOSFR(\d+)", header.upper())
            if not match:
                raise ValueError(f"Unrecognized SOFR swap header: {header}")
            years = int(match.group(1))
            maturity = valuation_date + relativedelta(years=years)
            sofr_swaps.append(make_sofr_swap(
                valuation_date,
                maturity,
                rate_percent / 100.0,
                self.calendar,
                name=f"{years}Y",
            ))

        realized_effr = {
            d: values["FEDL01 INDEX"] / 100.0
            for d, values in self.overnight_rows.items()
            if d <= valuation_date and values.get("FEDL01 INDEX") is not None
        }
        realized_sofr = {
            d: values["SOFRRATE INDEX"] / 100.0
            for d, values in self.overnight_rows.items()
            if d <= valuation_date and values.get("SOFRRATE INDEX") is not None
        }

        return MarketSnapshot(
            valuation_date=valuation_date,
            fed_funds_futures=tuple(fed_funds),
            sofr_futures=tuple(sofr_futures),
            sofr_swaps=tuple(sofr_swaps),
            realized_effr=realized_effr,
            realized_sofr=realized_sofr,
            overnight_effr=overnight_row["FEDL01 INDEX"] / 100.0,
            overnight_sofr=overnight_row["SOFRRATE INDEX"] / 100.0,
            fomc_effective_dates=tuple(sorted(set(fomc_effective_dates))),
        )
