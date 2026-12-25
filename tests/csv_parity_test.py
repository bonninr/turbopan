"""Small text files of every make read with and without acceleration
(parity.py): the odd ones by hand, many more at random."""
import itertools
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from parity import attempts, case, main

folder = tempfile.TemporaryDirectory()
number = itertools.count()
BY_HAND = [
    b"", b"\n", b"a", b"a\n", b"a,b", b"a,b\n", b"a,b\n\n", b"a,b\n1", b"a,b\n1,2", b"a,b\n1,2\n", b"a,b\r\n1,2\r\n", b"a,b\r1,2\r", b"a,b\n1,2\n\n3,4\n", b"\n\na,b\n1,2\n",
    b"a,b\n1\n", b"a,b\n1,2,3\n", b"a,b\n1,2\n3,4,5\n", b"a,b\n1,2,\n3,4,\n", b"a,b,\n1,2,\n", b",a\n0,1\n1,2\n", b"a,a\n1,2\n", b"a,a.1,a\n1,2,3\n", b"a,b\n1,2,3\n4,5,6\n", b"a,b\n,\n", b"a,b\n,\n,\n",
    b"\xef\xbb\xbfa,b\n1,2\n", b"a,b\n\xff,2\n", b"\xc3\xa9,b\n\xc3\xa9,2\n", b"a,b\n1,\x002\n", b"a b, c\n1, 2\n 3,4 \n", b"a\tb\n1\t2\n", b"a;b\n1;2\n", b"a,b\n1,2\x1a", b'"a","b"\n"1","2"\n', b'"a,b",c\n"1,5",2\n',
    b'a,b\n"x\ny",2\n', b'a,b\n"x""y",2\n', b'a,b\nx"y,2\n', b'a,b\n"xy,2\n', b'a,b\n"x"y,2\n', b"a,b\n'x',2\n", b'a\n""\n""\n', b'a,b\n"",1\n', b'"",b\n1,2\n', b"a,b\n1,2\n   \n", b"a\n1\n \n2\n", b"a\n\n1\n\n",
    b"# x\na,b\n1,2\n", b"1,2\n3,4\n", b"a,b\n1,x\n2,3\n", b"a,b\nTrue,False\nTRUE,false\n", b"a\nTrue\n\n1\n", b"a,b\nTrue,1\n,2\n", b"a\nyes\nno\n",
]
VALUES = {
    "int": ["0", "1", "-1", "+7", "007", "12345678901234567890", "9223372036854775807", "9223372036854775808", "-9223372036854775808", " 5", "5 ", "1_000", "1,5"],
    "float": ["0.5", "-0.0", ".5", "5.", "1e5", "1E-5", "1e400", "1e-400", "inf", "-inf", "Infinity", "nan", "-nan", "+1.5", "1.7976931348623157e308", "4.9e-324", "0.1234567890123456789012345", "1e", "1.2.3", "0x10", " 0.5", "1.5 ", "1d5", "--1"],
    "missing": ["", "NA", "NaN", "nan", "null", "None", "n/a", "N/A", "#N/A", "<NA>", "-NaN", "NULL", "none", "na", "-", "?", " NA", "NA "],
    "flag": ["True", "False", "TRUE", "false", "true", "tRue", "1", ""],
    "date": ["2020-01-01", "2020-01-01 10:00:00", "01/02/2020", "2020-13-01", "10:30"],
    "text": ["x", "Mr. Owen", "a b", "\u00e9", "\u65e5\u672c", " x", "x ", "'", "#", "\\", "\\n", "\U0001f600", "0", "abc" * 30],
}
OPTIONS = [{}, {"sep": ";"}, {"index_col": 0}, {"usecols": [0]}, {"header": None}, {"nrows": 2}, {"skiprows": 1}, {"dtype": str}, {"na_values": "x"}, {"keep_default_na": False}, {"parse_dates": [0]}, {"names": ["p", "q"]}, {"comment": "#"}, {"skipinitialspace": True}, {"quotechar": "'"}, {"thousands": ","}, {"encoding": "latin-1"}, {"low_memory": False}, {"engine": "python"}]


def write(data):
    path = Path(folder.name) / f"{next(number)}.csv"
    path.write_bytes(data)
    return str(path)


def made(r):
    """A file with columns of random kinds, now and then broken."""
    columns, rows = int(r.integers(1, 6)), int(r.choice([0, 1, 2, 3, 8, 40]))
    end, delimiter = r.choice(["\n", "\n", "\r\n"]), ","
    kinds = [list(VALUES)[k] for k in r.integers(0, len(VALUES), columns)]
    odd = r.random() * 0.5 if r.random() < 0.6 else 0  # how often a value is of another kind
    lines = [delimiter.join(r.choice(["a", "b", "c", "a b", "", "1", "x"]) if r.random() < 0.2 else f"c{k}" for k in range(columns))]
    for _ in range(rows):
        cells = []
        for kind in kinds:
            if r.random() < odd:
                kind = r.choice(list(VALUES))
            pool = VALUES[kind] if r.random() < 0.3 else VALUES[kind][:3]
            cell = str(r.choice(pool))
            if delimiter in cell or r.random() < 0.05:
                cell = '"' + cell.replace('"', '""') + '"'
            cells.append(cell)
        if r.random() < 0.01:
            cells = cells[:-1] if r.random() < 0.5 else [*cells, "1"]
        lines.append(delimiter.join(cells))
        if r.random() < 0.02:
            lines.append("")
    return (end.join(lines) + (end if r.random() < 0.9 else "")).encode()


def said(frame):
    return frame, [type(x).__name__ for x in frame.dtypes], type(frame.index).__name__, type(frame.columns).__name__, frame.columns.dtype


calls = [(repr(data[:60]), lambda path=write(data): said(pd.read_csv(path))) for data in BY_HAND]
calls += [(f"{data[:60]!r} {kw}", lambda path=write(data), kw=kw: pd.read_csv(path, **kw)) for data in BY_HAND[::3] for kw in OPTIONS]
for k in range(0, len(calls), 100):
    case(f"by hand {k}", lambda calls=calls[k : k + 100]: attempts(calls))
r = np.random.default_rng(11)
for k in range(30):
    files = [made(r) for _ in range(100)]
    case(f"at random {k}", lambda calls=[(repr(x), lambda path=write(x): said(pd.read_csv(path))) for x in files]: attempts(calls))
simple = write(b"a,b,c\n1,2.5,x\n2,,\n")
case("simple", lambda: said(pd.read_csv(simple)), "read_csv", "read_csv_small")
case("simple path", lambda: said(pd.read_csv(Path(simple))), "read_csv")
case("simple sep", lambda: said(pd.read_csv(simple, sep=",")), "read_csv")


def changed():
    frame = pd.read_csv(simple)
    frame.loc[0, "a"] = 9
    frame["b"] *= 2
    frame.columns.name = "n"
    return frame, pd.read_csv(simple)


case("changed", changed)

if __name__ == "__main__":
    sys.exit(main())
