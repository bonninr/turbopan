"""Dates from columns of text and back in one pass over the rows.

The kernel reads texts of one format that name an existing time. Columns with
any other text go to pandas, which knows what to raise. Every function returns
NotImplemented to leave the call to pandas.
"""
from __future__ import annotations

import functools
from _strptime import LocaleTime

import numpy as np
import pandas as pd
from pandas._libs import lib
from pandas._libs.tslibs import offsets
from pandas._libs.tslibs.dtypes import Resolution
from pandas._libs.tslibs.parsing import guess_datetime_format
from pandas._libs.tslibs.strptime import format_is_iso
from pandas._libs.tslibs.vectorized import get_resolution
from pandas.core import resample

from ._core import kernels
from .arrays import NAT, objects

#: Columns with fewer rows than this go to pandas.
LEAST = 32

_LEFT = NAT + 1
_TICKS = {"s": 1, "ms": 1000, "us": 10**6, "ns": 10**9}


# Months in a step, and whether its dates are the last days of months.
_MONTHS = {
    offsets.MonthEnd: (1, True),
    offsets.MonthBegin: (1, False),
    offsets.QuarterEnd: (3, True),
    offsets.QuarterBegin: (3, False),
    offsets.YearEnd: (12, True),
    offsets.YearBegin: (12, False),
}


class _Stamp:
    """The part of a Timestamp that date_range reads."""

    __slots__ = ("_value",)

    def __init__(self, value):
        self._value = value


def _steps(start, end, periods, offset, unit):
    """The dates of date_range for steps of weeks, months, quarters or years,
    as numbers in `unit`: worked out from the first and the last one, all at
    once. NotImplemented for other steps."""
    kind = type(offset)
    if kind not in _MONTHS and kind is not offsets.Week or not 0 < offset.n < 10**5 or offset.normalize:
        return NotImplemented
    if any(x is not None and (type(x) is not pd.Timestamp or x.tzinfo is not None or x.unit != unit) for x in (start, end)):
        return NotImplemented
    if end is not None and periods is not None:
        end = offset.rollback(end)
    if start is not None:
        start = offset.rollforward(start)
    if end is None or start is None:
        if periods is None or periods < 1 or (end is None) == (start is None):
            return NotImplemented
        # pandas says which dates lie out of bounds
        if end is None:
            end = start if periods == 1 else start + (periods - 1) * offset
        else:
            start = end if periods == 1 else end - (periods - 1) * offset
    day = 86400 * _TICKS[unit]
    if kind is offsets.Week:
        # np.arange works out its length in floating point
        step = 7 * offset.n * day
        values = np.arange(max((end._value - start._value) // step + 1, 0)) * step + start._value
    else:
        months, last = _MONTHS[kind]
        first = (start.year - 1970) * 12 + start.month - 1
        stop = (end.year - 1970) * 12 + end.month
        steps = np.arange(first + last, stop + last, months * offset.n).astype("M8[M]").astype("M8[D]").astype(np.int64) - last
        if len(steps):
            values = (steps - steps[0]) * day + start._value
            values = values[: np.searchsorted(values, end._value, "right")]
        else:
            values = steps
    if len(values) and values[-1] != end._value:
        # pandas goes on to the date after the last one, which may lie out of bounds
        years = offset.n * (7 / 365 if kind is offsets.Week else _MONTHS[kind][0] / 12)
        if end.year + years + 1 > (2261 if unit == "ns" else 9998):
            return NotImplemented
    return values


def generate_range(start, end, periods, offset, *, unit):
    values = _steps(start, end, periods, offset, unit)
    return values if values is NotImplemented else [_Stamp(x) for x in values.tolist()]


def time_bins(self, ax):
    """TimeGrouper._get_time_bins for such steps: the dates between the groups,
    where the rows are cut and the names of the groups."""
    freq, closed, kind = self.freq, self.closed, type(self.freq)
    if type(ax) is not pd.DatetimeIndex or (kind not in _MONTHS and kind is not offsets.Week) or not len(ax) or ax.tz is not None or ax.hasnans:
        return NotImplemented
    unit, rows = ax.unit, ax.asi8
    first, last = resample._get_timestamp_range_edges(
        ax.min(), ax.max(), freq, unit=unit, closed=closed, origin=self.origin, offset=self.offset
    )
    values = _steps(first, last, None, freq, unit)
    if values is NotImplemented or len(values) < 2:
        return NotImplemented

    def index(x):
        result = pd.DatetimeIndex._simple_new(pd.arrays.DatetimeArray._simple_new(x.view(ax.dtype), ax.dtype), name=ax.name)
        result._freq = freq
        return result

    cuts = between = values
    if kind is offsets.Week or _MONTHS[kind][1]:  # the last day belongs to the group
        if closed == "right":
            cuts = values + 86400 * _TICKS[unit] - 1
        if cuts[-2] > rows.max():
            cuts, between = cuts[:-1], values[:-1]
    bins = lib.generate_bins_dt64(rows, cuts, closed, hasnans=False)
    names = between if closed == "right" else values
    if self.label == "right":
        names = names[1:]
    return index(between), bins, index(names[: len(bins)])


def _english() -> bool:
    """Whether the names of months and days are the English ones."""
    names = LocaleTime()
    months = ["", "jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]
    return (
        names.a_month == months
        and [x[:3] for x in names.f_month] == months
        and names.a_weekday == ["mon", "tue", "wed", "thu", "fri", "sat", "sun"]
        and [x.lower() for x in names.am_pm] == ["am", "pm"]
    )


@functools.lru_cache(maxsize=64)
def _parts(format):
    """The format for text_dates, or None if it has other fields than those."""
    fields = format.split("%")[1:]
    letters = [x[:1] for x in fields]
    if "%%" in format or not format.isascii() or len(set(letters)) < len(letters) or not set(letters) <= set("YymdHIMSfbBp"):
        return None
    if ("Y" in letters) == ("y" in letters) or ("I" in letters) != ("p" in letters) or ("I" in letters and "H" in letters):
        return None
    if ("b" in letters) + ("B" in letters) + ("m" in letters) > 1 or set(format) & set("\t\n\r\f\v\x1c\x1d\x1e\x1f"):
        return None
    if set(letters) & set("bBp") and not _english():
        return None
    iso = format_is_iso(format)
    parts = [("", c) for c in format.split("%")[0]]
    for k, field in enumerate(fields):
        # One digit will do before a character or a name; the parser of ISO dates is stricter.
        alone = len(field) > 1 or k + 1 == len(fields) or letters[k + 1] in "bBp"
        if len(field) > 1 and field[1].isdigit():
            return None
        parts.append((field[0], "" if iso or not alone else "1"))
        parts += [("", c) for c in field[1:]]
    return parts


def _read(values, format):
    """The microseconds of a column of texts, or None."""
    parts = _parts(format)
    if parts is None:
        return None
    found = kernels.text_dates(values, parts)
    if found is None or (found == _LEFT).any() or (found == NAT).all():
        return None
    return found


def array_strptime(values, fmt, exact=True, errors="raise", utc=False, creso=None):
    """Texts of one format as datetime64[us]."""
    if exact not in (True, lib.no_default) or creso is not None or type(fmt) is not str or type(values) is not np.ndarray or values.ndim != 1:
        return NotImplemented
    if values.dtype != object or not values.flags.c_contiguous:
        return NotImplemented
    found = _read(values, fmt)
    return NotImplemented if found is None else (found.view("M8[us]"), None)


def maybe_cache(arg, format, cache, convert_listlike, unit=None):
    """No cache for texts that the kernel reads: it is quicker than looking
    them up."""
    if not cache or unit is not None or type(convert_listlike) is not functools.partial:
        return NotImplemented
    values = arg._values if isinstance(arg, (pd.Series, pd.Index)) else arg
    values = objects(values, LEAST)
    options = convert_listlike.keywords
    if values is None or options.get("exact") not in (True, lib.no_default):
        return NotImplemented
    if format is None:
        first = next((x for x in values[:1000] if type(x) is str), None)
        # The format of the first text that is not missing is that of all.
        if first is None or first in ("", "NaT", "nat", "NAT", "nan", "NaN", "NAN"):
            return NotImplemented
        format = guess_datetime_format(first, dayfirst=options.get("dayfirst"))
    if type(format) is not str or _read(values, format) is None:
        return NotImplemented
    return pd.Series(dtype=object)


# ---------------------------------------------------------------------------
# Texts from dates
# ---------------------------------------------------------------------------
@functools.lru_cache(maxsize=64)
def _written_parts(format):
    """The format for date_texts, or None if it has other fields than those."""
    if not format.isascii():
        return None
    parts, k = [], 0
    while k < len(format):
        if format[k] != "%":
            parts.append(("", format[k]))
            k += 1
            continue
        field = format[k + 1 : k + 2]
        if field == "%":
            parts.append(("", "%"))
        elif field and field in "YymdHIMSfjpBbAa":
            parts.append((field, ""))
        else:
            return None
        k += 2
    if any(field and field in "pBbAa" for field, _ in parts) and not _english():
        return None
    return parts


def format_dates(self, *, na_rep="NaT", date_format=None, **kwargs):
    """DatetimeArray._format_native_types, which strftime and astype(str) use."""
    if kwargs or self.tz is not None or self.ndim != 1 or self.size < LEAST:
        return NotImplemented
    if date_format is None:
        resolution = get_resolution(self.asi8, reso=self._creso)
        if resolution == Resolution.RESO_NS or resolution == Resolution.RESO_MS:
            return NotImplemented
        day = "%Y-%m-%d"
        date_format = day if self._is_dates_only else f"{day} %H:%M:%S.%f" if resolution == Resolution.RESO_US else f"{day} %H:%M:%S"
    if type(date_format) is not str:
        return NotImplemented
    parts = _written_parts(date_format)
    if parts is None:
        return NotImplemented
    found = kernels.date_texts(np.ascontiguousarray(self.asi8), _TICKS[self.unit], parts, na_rep)
    return NotImplemented if found is None else found
