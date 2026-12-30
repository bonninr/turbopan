"""Dates from columns of text and back in one pass over the rows.

The kernel reads texts of one format that name an existing time. Columns with
any other text go to pandas, which knows what to raise. Every function returns
NotImplemented to leave the call to pandas.
"""
from __future__ import annotations

import functools
import re
import sys
import threading
from _strptime import LocaleTime

import numpy as np
import pandas as pd
from pandas._libs import lib
from pandas._libs.tslibs import fields, offsets
from pandas._libs.tslibs.dtypes import Resolution
from pandas._libs.tslibs.parsing import guess_datetime_format
from pandas._libs.tslibs.strptime import format_is_iso
from pandas._libs.tslibs.vectorized import get_resolution
from pandas.core import resample
from pandas.core.groupby.ops import BinGrouper

from ._core import kernels
from .arrays import NAT, objects

#: Columns with fewer rows than this go to pandas.
LEAST = 32

_LEFT = NAT + 1
_TICKS = {"s": 1, "ms": 1000, "us": 10**6, "ns": 10**9}
_TICKS_OF_CODE = {7: 1, 8: 1000, 9: 10**6, 10: 10**9}  # by numpy's number of the unit
_names_of_pandas = fields.get_date_name_field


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


_CLOCK = {offsets.Day: 86400, offsets.Hour: 3600, offsets.Minute: 60, offsets.Second: 1}


def _clock_steps(freq, rows, ordered, unit, closed):
    """The edges of bins of days, hours, minutes or seconds, which count from
    the midnight before the first row; None if that is not simple."""
    step, day = freq.n * _CLOCK[type(freq)] * _TICKS[unit], 86400 * _TICKS[unit]
    first, last = (int(rows[0]), int(rows[-1])) if ordered else (int(rows.min()), int(rows.max()))
    if freq.n <= 0 or freq.normalize or first < NAT + 2 * (step + day) or last > -(NAT + 2 * (step + day)):
        return None
    midnight = first - first % day
    before, after = (first - midnight) % step, (last - midnight) % step
    first -= before or (step if closed == "right" else 0)
    last += step - after if after else 0 if closed == "right" else step
    count = (last - first) // step + 1
    return np.arange(count) * step + first if count <= max(10**6, 20 * len(rows)) else None


def _time_edges(self, ax):
    """For a TimeGrouper with such steps: the dates between the groups, where to
    cut the rows, and the names of the groups; None for pandas to find them."""
    freq, closed, kind = self.freq, self.closed, type(self.freq)
    clock = kind in _CLOCK
    if type(ax) is not pd.DatetimeIndex or not (clock or kind in _MONTHS or kind is offsets.Week) or not len(ax) or ax.tz is not None or ax.hasnans:
        return None
    unit, rows = ax.unit, ax.asi8
    if clock:
        if self.offset is not None or type(self.origin) is not str or self.origin != "start_day":
            return None
        values = _clock_steps(freq, rows, ax.is_monotonic_increasing, unit, closed)
    else:
        first, last = resample._get_timestamp_range_edges(
            ax.min(), ax.max(), freq, unit=unit, closed=closed, origin=self.origin, offset=self.offset
        )
        values = _steps(first, last, None, freq, unit)
    if values is None or values is NotImplemented or len(values) < 2:
        return None

    def index(x):
        result = pd.DatetimeIndex._simple_new(pd.arrays.DatetimeArray._simple_new(x.view(ax.dtype), ax.dtype), name=ax.name)
        result._freq = freq
        return result

    cuts = between = values
    if not clock and (kind is offsets.Week or _MONTHS[kind][1]):  # the last day belongs to the group
        if closed == "right":
            cuts = values + 86400 * _TICKS[unit] - 1
        if cuts[-2] > rows.max():
            cuts, between = cuts[:-1], values[:-1]
    names = between if closed == "right" else values
    if self.label == "right":
        names = names[1:]
    return index(between), cuts, index(names[: len(cuts) - 1])


def time_bins(self, ax):
    """TimeGrouper._get_time_bins."""
    edges = _time_edges(self, ax)
    if edges is None:
        return NotImplemented
    between, cuts, names = edges
    return between, lib.generate_bins_dt64(ax.asi8, cuts, self.closed, hasnans=False), names


class _Known(pd.Grouper):
    """Stands for a TimeGrouper whose groups are known."""

    def __init__(self, groups):
        self.groups = groups

    def _get_grouper(self, obj, validate=True, observed=True):
        return self.groups, obj


def known_groups(self, obj):
    """The groups of a TimeGrouper that is one of several keys, without sorting
    the rows of the frame by date; None for pandas to find them."""
    if self.level is not None or (self.key is not None and self.key not in obj.columns):
        return None
    ax = obj.index if self.key is None else pd.Index(obj[self.key], name=self.key)
    edges = _time_edges(self, ax)
    if edges is None:
        return None
    _, cuts, names = edges
    rows = ax.asi8
    ids = kernels.place_among(rows, np.ascontiguousarray(cuts[1:]), self.closed != "right")
    counts = np.bincount(ids, minlength=len(names))
    if len(counts) != len(names) or rows.min() < cuts[0]:
        return None
    groups = BinGrouper(np.cumsum(counts), names)
    groups._cache = {"codes_info": ids}
    return _Known(groups)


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
    if "%%" in format or not format.isascii() or len(set(letters)) < len(letters) or not set(letters) <= set("YymdHIMSfbBpz"):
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
        if len(field) > 1 and (field[1].isdigit() or (field[0] == "z" and field[1] in ":.")):
            return None
        if field[0] == "z" and k + 1 < len(fields) and len(field) == 1:
            return None
        parts.append((field[0], "" if iso or not alone or field[0] == "z" else "1"))
        parts += [("", c) for c in field[1:]]
    return parts


_NAT_TEXTS = ("", "NaT", "nat", "NAT", "nan", "NaN", "NAN")
_OFFSET = re.compile(r"(?:Z|([+-])([0-9]{2}):?([0-9]{2}))(?=[^0-9:]*$)")


def _first(values):
    """The first text that is a date, or None."""
    return next((x for x in values[:1000] if type(x) is str and x not in _NAT_TEXTS), None)


_YEAR_FIRST = re.compile(r"[0-9]{4}[-/. ]?([0-9]{2})")
_WHOLE_DATE = re.compile(r"[0-9]{4}[-/.](?:0[1-9]|1[0-2])[-/.][0-9]{2}(?![0-9])")
_NUMBERS = re.compile(r"([0-9]{1,2})[-/. ]([0-9]{1,2})[-/. ][0-9]")
_MONTH = re.compile(r"\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)", re.IGNORECASE)


def _as_told(text, dayfirst) -> bool:
    """Whether the day and the month surely stand in the order that `dayfirst`
    says: pandas warns otherwise, and names the line of the program."""
    if found := _YEAR_FIRST.match(text):
        return not dayfirst and int(found[1]) <= 12
    if _MONTH.search(text):
        return True
    found = _NUMBERS.match(text)
    return found is not None and int(found[2 if dayfirst else 1]) <= 12


def parts_of(format):
    """The format for text_dates, or None where that takes no dates of it or a zone."""
    parts = _parts(format)
    return None if parts is None or ("z", "") in parts else parts


@functools.lru_cache(maxsize=256)
def _guess_shape(shape):
    return guess_datetime_format(shape)


def _guess(text, dayfirst):
    """guess_datetime_format, once for all texts that begin with the year and
    the month and look the same: which digits follow makes no difference."""
    if not dayfirst and _WHOLE_DATE.match(text):
        shape = re.sub("[0-9]", "1", text)
        return _guess_shape(f"20{shape[2:]}")
    return guess_datetime_format(text, dayfirst=dayfirst)


def format_of(values, dayfirst=False):
    """The format of a column of texts that pandas would guess without a
    warning, or None."""
    first = next((x for x in values[:1000] if type(x) is str), None)
    # The format of the first text that is not missing is that of all.
    if first is None or first in _NAT_TEXTS or not _as_told(first, dayfirst):
        return None
    return _guess(first, dayfirst)


def _read(values, format, errors="raise", utc=False):
    """The microseconds of a column of texts and their zone, or None. pandas
    reads the rows of another form, and the whole column where that raises."""
    parts = _parts(format)
    if parts is None:
        return None
    zone = None
    if ("z", "") in parts:
        first = _first(values)
        shown = first and _OFFSET.search(first)
        if not shown:
            return None
        if not utc:  # one offset for all
            offset = "Z" if shown[0] == "Z" else str((-1 if shown[1] == "-" else 1) * (int(shown[2]) * 60 + int(shown[3])))
            parts = [(field, offset if field == "z" else other) for field, other in parts]
        one = np.empty(1, dtype=object)
        one[0] = first
        try:
            zone = original["array_strptime"](one, format, exact=True, errors="raise", utc=utc)[1]
        except (ValueError, TypeError):
            return None
        if zone is None:
            return None
    found = kernels.text_dates(values, parts)
    if found is None or (found == NAT).all():
        return None
    left = np.flatnonzero(found == _LEFT)
    if len(left):
        if zone is not None or len(left) * 4 > len(values):
            return None
        try:
            others, other_zone = original["array_strptime"](values[left], format, exact=True, errors=errors, utc=utc)
        except (ValueError, TypeError):
            return None  # the message names the row
        if other_zone is not None or others.dtype.kind != "M":
            return None
        if not np.isnat(others).all():
            if others.dtype != "M8[us]":
                return None
            found[left] = others.view(np.int64)
        else:
            found[left] = NAT
    return found, zone


#: The functions of pandas that `_read` calls.
original: dict = {}
# A column read by maybe_cache for the conversion that follows: (values, format, errors, utc, result).
_ready = threading.local()


def _read_once(values, format, errors, utc):
    ready = getattr(_ready, "column", None)
    _ready.column = None
    if ready is not None and ready[0] is values and ready[1:4] == (format, errors, utc):
        return ready[4]
    return _read(values, format, errors, utc)


def array_strptime(values, fmt, exact=True, errors="raise", utc=False, creso=None):
    """Texts of one format as datetime64[us]."""
    if exact not in (True, lib.no_default) or creso is not None or type(fmt) is not str or type(values) is not np.ndarray or values.ndim != 1:
        return NotImplemented
    if values.dtype != object or not values.flags.c_contiguous or len(values) < LEAST:
        return NotImplemented
    found = _read_once(values, fmt, errors, utc)
    return NotImplemented if found is None else (found[0].view("M8[us]"), found[1])


def convert_listlike(arg, format, name=None, utc=False, unit=None, errors="raise", dayfirst=None, yearfirst=None, exact=True):
    """_convert_listlike_datetimes of a column of texts, without a copy of it."""
    if unit is not None or exact not in (True, lib.no_default) or type(utc) is not bool:
        return NotImplemented
    values = objects(arg._values if isinstance(arg, pd.Index) else arg, LEAST)
    if values is None:
        return NotImplemented
    if format is None:
        format = format_of(values, dayfirst)
    if type(format) is not str:
        return NotImplemented
    found = _read_once(values, format, errors, utc)
    if found is None:
        return NotImplemented
    values, zone = found
    dtype = values.view("M8[us]").dtype
    if zone is not None or utc:
        dtype = pd.DatetimeTZDtype("us", "UTC" if utc else zone)
    made = pd.arrays.DatetimeArray._simple_new(values.view("M8[us]"), dtype=dtype)
    return pd.DatetimeIndex._simple_new(made, name=name)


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
        format = format_of(values, options.get("dayfirst"))
    if type(format) is not str:
        return NotImplemented
    errors, utc = options.get("errors", "raise"), options.get("utc", False)
    _ready.column = None
    found = _read(values, format, errors, utc)
    if found is None:
        return NotImplemented
    _ready.column = values, format, errors, utc, found
    return pd.Series(dtype=object)


# ---------------------------------------------------------------------------
# Texts from dates
# ---------------------------------------------------------------------------
_1900 = -2_208_988_800  # the seconds from 1970 to 1900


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
    values, ticks = np.ascontiguousarray(self.asi8), _TICKS[self.unit]
    if sys.platform == "win32" and any(field == "y" for field, _ in parts) and ((values < _1900 * ticks) & (values != NAT)).any():
        return NotImplemented  # Python refuses these there, and pandas writes the whole moment
    found = kernels.date_texts(values, ticks, parts, na_rep)
    return NotImplemented if found is None else found


# ---------------------------------------------------------------------------
# Periods, differences, date objects, names of days
# ---------------------------------------------------------------------------
_PERIOD_FIELDS = {"year": 0, "month": 1, "day": 2, "weekday": 6, "day_of_week": 6, "quarter": 8}


def period_field(field, arr, freq):
    """For periods of a month or a day."""
    code = _PERIOD_FIELDS.get(field)
    if code is None or freq not in (3000, 6000) or type(arr) is not np.ndarray or arr.dtype != np.int64 or arr.ndim != 1:
        return NotImplemented
    found = kernels.period_field(np.ascontiguousarray(arr), code, freq == 3000)
    return NotImplemented if found is None else found


def timedelta_days(values, reso=10):
    ticks = _TICKS_OF_CODE.get(int(reso))
    if ticks is None or type(values) is not np.ndarray or values.dtype != np.int64 or values.ndim != 1:
        return NotImplemented
    return kernels.whole_units(np.ascontiguousarray(values), 86400 * ticks)


def total_seconds(self):
    ticks = _TICKS_OF_CODE.get(int(self._creso))
    if ticks is None or self.ndim != 1:
        return NotImplemented
    found = kernels.total_seconds(np.ascontiguousarray(self.asi8), ticks)
    return NotImplemented if found is None else found


def difference(self, other):
    """Datetimes less datetimes of the same dtype."""
    if type(self) is not pd.arrays.DatetimeArray:
        return NotImplemented
    a = self._ndarray
    if type(other) is pd.Timestamp:
        if other.unit != self.unit or other.tz is not None or self.tz is not None:
            return NotImplemented
        b = np.array([other._value]).view(a.dtype)
    elif type(other) is not pd.arrays.DatetimeArray or self.dtype != other.dtype or other._ndarray.shape != a.shape:
        return NotImplemented
    else:
        b = other._ndarray
    if a.ndim != 1 or a.dtype != b.dtype or not a.dtype.isnative or len(a) < 2:
        return NotImplemented
    found = kernels.date_differences(np.ascontiguousarray(a).view(np.int64), np.ascontiguousarray(b).view(np.int64))
    if found is None:
        return NotImplemented
    found = found.view(f"m8[{self.unit}]")
    return pd.arrays.TimedeltaArray._simple_new(found, dtype=found.dtype)


def date_objects(self):
    values, ticks = self._local_timestamps(), _TICKS_OF_CODE.get(int(self._creso))
    if ticks is None or values.ndim != 1:
        return NotImplemented
    found = kernels.date_objects(np.ascontiguousarray(values), 86400 * ticks, pd.NaT)
    return NotImplemented if found is None else found


_NAMED = {"day_name": (6, 7), "month_name": (1, 13)}


def names_of_dates(dtindex, field, locale=None, reso=10):
    code, ticks = _NAMED.get(field), _TICKS_OF_CODE.get(int(reso))
    if code is None or ticks is None or type(dtindex) is not np.ndarray or dtindex.dtype != np.int64 or dtindex.ndim != 1:
        return NotImplemented
    code, count = code
    numbers = kernels.date_field(np.ascontiguousarray(dtindex), code, ticks).astype(np.int64)
    # the names of a date of each kind, and of none
    some = np.array([4 + k for k in range(7)] if count == 7 else [0, *(31 * k for k in range(12))]) * 86400 * ticks
    names = _names_of_pandas(np.append(some, NAT), field, locale, reso)
    numbers[numbers < 0] = count
    status, found = kernels.take_objects(np.ascontiguousarray(names), numbers)
    return NotImplemented if status == 2 else found


def patch(to):
    from pandas.core.tools import datetimes

    original["array_strptime"] = datetimes.array_strptime
    to.function("text_dates", datetimes, "_maybe_cache", maybe_cache, (0,), LEAST)
    to.function("text_dates", datetimes, "_convert_listlike_datetimes", convert_listlike, (0,), LEAST)
    to.function("text_dates", datetimes, "array_strptime", array_strptime, (0,), LEAST)
