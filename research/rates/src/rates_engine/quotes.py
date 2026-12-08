"""ATM vol surface and swaption contract construction."""
from dataclasses import dataclass
from datetime import datetime, timedelta
import posixpath
import re
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import numpy as np
from scipy.special import erf, erfinv

from .config import TERMINAL
from .curve import fixed_schedule

XML_NS = {"s": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
SQRT_2PI = np.sqrt(2 * np.pi)


def read_cached_sheet(path):
    """Read cached XLSX values with the standard library; do not refresh Bloomberg."""
    with ZipFile(path) as archive:
        strings = []
        if "xl/sharedStrings.xml" in archive.namelist():
            strings = ["".join(t.text or "" for t in item.iterfind(".//s:t", XML_NS))
                       for item in ET.fromstring(archive.read("xl/sharedStrings.xml")).findall("s:si", XML_NS)]
        workbook = ET.fromstring(archive.read("xl/workbook.xml"))
        properties = workbook.find("s:workbookPr", XML_NS)
        epoch = datetime(1904, 1, 1) if properties is not None and properties.get("date1904") in ("1", "true") else datetime(1899, 12, 30)
        sheets = workbook.find("s:sheets", XML_NS)
        sheet = next((sheet for sheet in sheets if sheet.get("name") == "Sheet1"), None)
        if sheet is None:
            raise ValueError("Expected options worksheet Sheet1.")
        relationships = {item.get("Id"): item.get("Target") for item in ET.fromstring(archive.read("xl/_rels/workbook.xml.rels"))}
        relationship = sheet.get("{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id")
        target = relationships[relationship]
        target = target.lstrip("/") if target.startswith("/") else posixpath.normpath("xl/"+target)
        root = ET.fromstring(archive.read(target))
        cells = {}
        for cell in root.findall(".//s:sheetData/s:row/s:c", XML_NS):
            text = cell.find("s:v", XML_NS)
            value = text.text if text is not None else None
            kind = cell.get("t")
            if kind == "s" and value is not None:
                value = strings[int(value)]
            elif kind == "inlineStr":
                value = "".join(t.text or "" for t in cell.iterfind(".//s:t", XML_NS))
            elif kind not in ("e", "str") and value is not None:
                value = float(value)
            cells[cell.get("r")] = value
        return cells, epoch


def column_number(letters):
    number = 0
    for letter in letters:
        number = 26*number + ord(letter)-64
    return number


def column_letters(number):
    letters = ""
    while number:
        number, remainder = divmod(number-1, 26)
        letters = chr(65+remainder)+letters
    return letters


@dataclass(frozen=True)
class Quote:
    label: str
    expiry: float
    tenor: float
    normal_vol: float


@dataclass(frozen=True)
class Swaption:
    quote: Quote
    dates: np.ndarray
    accruals: np.ndarray
    strike: float
    annuity: float
    black_vol: float

    @property
    def expiry(self):
        return self.quote.expiry

    @property
    def end(self):
        return self.expiry + self.quote.tenor


def load_quotes(path, valuation_date):
    cells, epoch = read_cached_sheet(path)
    if cells.get("BD2") != "STATIC":
        raise ValueError("Expected the STATIC Bloomberg panel at BD2")
    rows = [address[2:] for address, value in cells.items()
            if re.fullmatch(r"BD\d+", address) and isinstance(value, float)
            and np.isfinite(value) and (epoch + timedelta(days=value)).date() == valuation_date]
    if len(rows) != 1:
        raise ValueError(f"Expected one static swaption row for {valuation_date}")
    quotes = []
    for number in range(column_number("BE"), column_number("CJ") + 1):
        column = column_letters(number)
        label = cells[f"{column}4"]
        match = re.fullmatch(r"(\d+(?:\.\d+)?)([my])(\d+(?:\.\d+)?)([my])", label)
        if match is None:
            raise ValueError(f"Invalid swaption label {label}")
        normal = cells.get(column + rows[0])
        if isinstance(normal, float) and np.isfinite(normal) and normal > 0:
            expiry = float(match[1]) / (12 if match[2] == "m" else 1)
            tenor = float(match[3]) / (12 if match[4] == "m" else 1)
            quotes.append(Quote(label, expiry, tenor, normal / 10_000))
    return quotes


def instruments(quotes, curve, expiry_grid):
    result, excluded = [], {}
    for quote in quotes:
        expiry, end = quote.expiry, quote.expiry + quote.tenor
        if not np.isfinite(expiry + end + quote.normal_vol) or min(expiry, quote.tenor, quote.normal_vol) <= 0:
            raise ValueError(f"{quote.label}: expiry, tenor and volatility must be finite and positive")
        if end > TERMINAL:
            excluded[quote.label] = "Underlying maturity exceeds 50Y"
            continue
        if not np.any(np.isclose(expiry_grid, expiry, rtol=0, atol=1e-10)):
            excluded[quote.label] = "Expiry is outside the model reset grid"
            continue
        dates, accruals = fixed_schedule(expiry, end)
        annuity = curve(dates) @ accruals
        strike = (curve(expiry) - curve(end)) / annuity
        if strike <= 0:
            raise ValueError(f"{quote.label}: positive initial par rate required")
        argument = quote.normal_vol * np.sqrt(expiry) / (strike * SQRT_2PI)
        if not 0 < argument < 1:
            raise ValueError(f"{quote.label}: ATM normal premium is outside Black premium bounds")
        black = 2 * np.sqrt(2) * erfinv(argument) / np.sqrt(expiry)
        result.append(Swaption(quote, dates, accruals, float(strike), float(annuity), float(black)))
    if not result:
        raise ValueError("No eligible swaption quotes")
    return tuple(result), excluded


def normal_from_black(black, expiries, strikes):
    root = np.sqrt(expiries)
    return strikes * erf(black * root / (2 * np.sqrt(2))) * SQRT_2PI / root
