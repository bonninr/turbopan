"""Dates read from texts of many forms, with and without acceleration
(parity.py): zones, columns with rows of another form, and what comes out."""
import itertools
import warnings

import numpy as np
import pandas as pd

from parity import attempts, case, main

N = 600
times = pd.date_range("2015-02-27 22:58:59", periods=N, freq="100003s")
fine = times + pd.to_timedelta(np.arange(N) * 1237, unit="us")
OFFSETS = ["+0000", "+01:00", "-0330", "+2359", "Z", "-00:00"]
FORMATS = {
    "%Y-%m-%d": [], "%m/%d/%Y": [], "%d.%m.%y": [], "%B %d, %Y": [], "%d %b %Y": [], "%b %d %Y %I:%M %p": [], "%Y-%m-%d %H:%M:%S": [], "%Y-%m-%dT%H:%M:%S.%f": [], "%Y%m%d": [], "%H:%M:%S %d/%m/%Y": [],
    "%Y-%m-%dT%H:%M:%S%z": OFFSETS, "%Y-%m-%d %H:%M:%S.%f%z": OFFSETS, "[%d/%b/%Y:%H:%M:%S %z]": OFFSETS, "%d/%b/%Y:%H:%M:%S %z": OFFSETS, "%z %Y-%m-%d": OFFSETS, "%d/%m/%Y %H:%M%z": OFFSETS,
}  # fmt: skip
ODD = ["", "NaT", "nan", "2020-13-01", "today", "now", "soon", "2016-02-30", "31/12/2016", "2016-01-01 10:00:00+05:00", "2016-01-01T10:00:00+0100", "2016-01-01T10:00:00", "2016-01-01T10:00:00.123456789", "2016-01-01T10:00:00+01", "2016-01-01T10:00:00+24:00", "0001-01-01T00:00:00+0100", " 2016-01-01", "\u0662016-01-01", "01/Jan/2016:10:00:00 +0530", "2016-1-1"]


def written(format, offset):
    texts = fine.strftime(format.replace("%z", "@")).to_series(index=range(N)).astype("str")
    return texts.str.replace("@", offset, regex=False)


def outcomes(texts, format):
    calls = []
    formats = [format, None, "ISO8601", "mixed"] if format.startswith("%Y-") else [format, None]
    for f, errors, utc, cache in itertools.product(formats, ("raise", "coerce"), (False, True), (True, False)):
        if f == "mixed" and cache:
            continue
        calls.append((f"{f} {errors} utc={utc} cache={cache}", lambda f=f, e=errors, u=utc, c=cache: described(pd.to_datetime(texts, format=f, errors=e, utc=u, cache=c))))
    return calls


def described(dates):
    dt = getattr(dates, "dt", dates)
    tz = getattr(dt, "tz", None)
    return dates, str(dates.dtype), type(tz).__name__, repr(tz), getattr(dates, "freq", None) is None


for format, offsets in FORMATS.items():
    for offset in offsets or [""]:
        texts = written(format, offset)
        gaps = texts.where(np.arange(N) % 7 != 0)
        name = f"{format} {offset}".strip()
        case(f"dates {name}", lambda t=texts, f=format: attempts(outcomes(t, f)), *(() if format.startswith("%z") else ("text_dates",)))
        case(f"dates with gaps {name}", lambda t=gaps, f=format: attempts(outcomes(t, f)))
        case(f"dates twice {name}", lambda t=texts, f=format: attempts(outcomes(t.iloc[np.repeat(np.arange(20), 30)], f)))
        case(f"dates from an index {name}", lambda t=texts, f=format: attempts([("index", lambda: described(pd.to_datetime(pd.Index(t, name="x"), format=f))), ("list", lambda: described(pd.to_datetime(t.tolist(), format=f))), ("array", lambda: described(pd.to_datetime(t.to_numpy(), format=f))), ("objects", lambda: described(pd.to_datetime(t.astype(object), format=f))), ("few", lambda: described(pd.to_datetime(t[:3], format=f)))]))
for format, offset in (("%Y-%m-%d", ""), ("%Y-%m-%dT%H:%M:%S%z", "+0100"), ("%Y-%m-%dT%H:%M:%S", ""), ("%d/%b/%Y:%H:%M:%S %z", "+0530")):
    for odd in ODD:
        for places in ([5], [0], range(0, N, 5), range(0, N, 2)):
            texts = written(format, offset)
            texts.iloc[list(places)] = odd
            calls = [(o, f) for o, f in outcomes(texts, format) if "ISO8601" not in o and "mixed" not in o and (odd not in ("today", "now") or "None" not in o)]
            if odd in ("today", "now"):
                calls = [(o, lambda f=f: str(f()[1:])) for o, f in calls]
            case(f"dates of {format} with {odd!r} at {len(places)} from {places[0]}", lambda calls=calls: attempts(calls))
summer = written("%Y-%m-%dT%H:%M:%S%z", "+0200").where(np.arange(N) % 2 == 0, written("%Y-%m-%dT%H:%M:%S%z", "+0100"))
case("two offsets", lambda: attempts(outcomes(summer, "%Y-%m-%dT%H:%M:%S%z")))
case("Z and zero", lambda: attempts(outcomes(written("%Y-%m-%dT%H:%M:%S%z", "Z").where(np.arange(N) % 2 == 0, written("%Y-%m-%dT%H:%M:%S%z", "+0000")), "%Y-%m-%dT%H:%M:%S%z")))
case("shifted", lambda: attempts(outcomes(written("%Y-%m-%dT%H:%M:%S%z", "+0100"), "%Y-%m-%dT%H:%M:%S%z")[:2] + [("after", lambda: pd.to_datetime(written("%Y-%m-%d", "")).dt.strftime("%B %d, %Y"))]))
case("options", lambda: attempts([(str(o), lambda o=o: described(pd.to_datetime(written("%d/%m/%Y", ""), **o))) for o in ({"dayfirst": True}, {"dayfirst": False}, {"yearfirst": True}, {"format": "%d/%m/%Y", "exact": False}, {"format": "%d/%m/%Y", "unit": "s"}, {"format": "%m/%d/%Y"}, {"format": 5}, {"errors": "ignore"}, {"origin": "2000-01-01"}, {"format": "%d/%m/%Y%z"})]))
case("one column after another", lambda: attempts([(k, lambda k=k: described(pd.to_datetime(written(f, ""), format=f))) for k, f in enumerate(["%Y-%m-%d", "%d/%m/%Y"] * 3)]))


def warned(*texts, **options):
    """The warnings of to_datetime, and whether they name this file."""
    with warnings.catch_warnings(record=True) as found:
        warnings.simplefilter("always")
        result = attempts([("dates", lambda: described(pd.to_datetime(pd.Series(texts * 40, dtype="str"), **options)))])
    return result, str([(w.category.__name__, str(w.message), w.filename == __file__) for w in found])


FIRST = ["27/02/2015", "02/27/2015", "02/03/2015", "2015-02-27", "2015-27-02", "2015/02/27 10:00", "20150227", "27.02.2015", "10:00 27/02/2015", "27 Feb 2015", "February 27, 2015", "Fri 27/02/2015", "27-02-15", "2015-02-27T10:00:00Z", "13/13/2015", "2015-02", "Feb 2015", "1.5", "150227"]
for text in FIRST:
    for other in (text, "nonsense"):
        case(f"warnings of {text} and {other}", lambda t=text, o=other: attempts([(str(x), lambda x=x: warned(t, o, **x)) for x in ({}, {"dayfirst": True}, {"dayfirst": False}, {"yearfirst": True}, {"cache": False}, {"errors": "coerce"}, {"utc": True, "dayfirst": True})]))
frame = pd.DataFrame({"year": times.year, "month": times.month, "day": times.day})
case("from a frame", lambda: pd.to_datetime(frame))

if __name__ == "__main__":
    main(frame)
