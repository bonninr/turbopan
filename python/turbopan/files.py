"""CSV files: which calls of read_csv the scanner takes, what becomes of its
columns, and the writer behind to_csv.

Every function returns NotImplemented to leave the call to pandas.
"""
from __future__ import annotations

import csv
import functools
import io
import os
import threading

import numpy as np
import pandas as pd
from pandas._config import using_string_dtype
from pandas._libs.lib import no_default
from pandas.core.indexes.api import ensure_index_from_sequences
from pandas.core.internals.managers import BlockManager

from . import build, dates
from ._core import kernels
from .arrays import NAT, factorize_objects
from .fast_strings import FastStringArray

# ---------------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------------

# The options with one value that the scanner implements.
_DEFAULTS = {
    "converters": None,
    "true_values": None,
    "false_values": None,
    "skipinitialspace": False,
    "skipfooter": 0,
    "nrows": None,
    "keep_default_na": True,
    "na_filter": True,
    "skip_blank_lines": True,
    "thousands": None,
    "decimal": ".",
    "lineterminator": None,
    "quotechar": '"',
    "quoting": 0,
    "doublequote": True,
    "escapechar": None,
    "comment": None,
    "encoding_errors": "strict",
    "dialect": None,
    "float_precision": None,
    "storage_options": None,
    "dtype_backend": no_default,
}
# Options that _wishes looks at, and those without an effect on the result of a
# whole-file read.
_LOOKED_AT = frozenset("header names index_col usecols dtype skiprows na_values parse_dates date_format dayfirst encoding".split())
_IGNORED = frozenset("delimiter engine engine_specified cache_dates iterator chunksize compression low_memory memory_map on_bad_lines".split())
_UTF8 = (None, "utf-8", "utf8", "UTF-8")
_LIKE_ASCII = ("latin-1", "latin1", "iso-8859-1", "ISO-8859-1", "cp1252", "windows-1252", "ascii")
_NUMBERS = {
    int: np.dtype(np.int64), float: np.dtype(np.float64), "int": np.dtype(np.int64), "float": np.dtype(np.float64),
    **{kind.__name__: np.dtype(kind) for kind in (np.int8, np.int16, np.int32, np.int64, np.float32, np.float64)},
    **{kind: np.dtype(kind) for kind in (np.int8, np.int16, np.int32, np.int64, np.float32, np.float64)},
}  # fmt: skip


class _Wishes:
    """The options of a call beyond a file with a header and nothing else."""

    __slots__ = ("header", "names", "index", "usecols", "dtype", "skip", "missing", "dates", "format", "dayfirst", "ascii")


def _is_number_like(x) -> bool:
    return x.strip()[:1] in set("0123456789.+-") or x[:1].isspace() or x[-1:].isspace() or x.lower().strip("+-") in ("nan", "inf", "infinity")


def wishes(kwds):
    """The options as _Wishes, or None where the scanner does not know one."""
    for name, value in kwds.items():
        if name in _DEFAULTS:
            default = _DEFAULTS[name]
            if value is not default and (type(value) is not type(default) or value != default):
                return None
        elif name not in _IGNORED and name not in _LOOKED_AT:
            return None
    delimiter = kwds.get("delimiter", ",")
    if type(delimiter) is not str or len(delimiter) != 1 or not delimiter.isascii():
        return None
    w = _Wishes()
    names, header = kwds.get("names"), kwds.get("header", "infer")
    if names is not None:
        if type(names) not in (list, tuple) or not all(type(x) in (str, int) for x in names) or not names:
            return None
        names = list(names)
    if header == "infer" and type(header) is str:
        header = 0 if names is None else None
    if header is not None and (type(header) is not int or header != 0):
        return None
    w.header, w.names = header is not None, names
    w.skip = kwds.get("skiprows") or 0
    if type(w.skip) is not int or w.skip < 0:
        return None
    w.index = kwds.get("index_col")
    if w.index is False:  # also stops pandas from taking columns without a name as the index
        w.index = None
    if w.index is not None and (type(w.index) not in (str, int) or w.index == -1):
        return None
    w.usecols = kwds.get("usecols")
    if w.usecols is not None:
        if type(w.usecols) not in (list, tuple, set) or not w.usecols:
            return None
        if len({type(x) for x in w.usecols}) != 1 or type(next(iter(w.usecols))) not in (str, int):
            return None
    w.dtype = kwds.get("dtype")
    if w.dtype is not None and type(w.dtype) is not dict:
        if not _known_dtype(w.dtype):
            return None
    elif w.dtype is not None and not all(_known_dtype(x) for x in w.dtype.values()):
        return None
    missing = kwds.get("na_values")
    if missing is None:
        w.missing = []
    else:
        w.missing = [missing] if type(missing) is str else list(missing) if type(missing) in (list, tuple, set) else None
        if w.missing is None or not all(type(x) is str for x in w.missing):
            return None
        if any(x != "-" and (not x.isascii() or _is_number_like(x) or '"' in x) for x in w.missing if x):
            return None
        w.missing = [x for x in w.missing if x]
    w.format = kwds.get("date_format")
    if w.format is not None and type(w.format) is not str:
        return None
    parse, w.dayfirst = kwds.get("parse_dates"), kwds.get("dayfirst", False)
    if type(w.dayfirst) is not bool:
        return None
    if parse is None:
        parse = w.format is not None
    if type(parse) is list:
        if not all(type(x) in (str, int) for x in parse):
            return None
    elif type(parse) is not bool:
        return None
    w.dates = parse
    encoding = kwds.get("encoding")
    w.ascii = encoding in _LIKE_ASCII
    if encoding not in _UTF8 and not w.ascii:
        return None
    return w


def _known_dtype(x) -> bool:
    return x is str or x == "str" or x == "category" or (type(x) in (type, str) and x in _NUMBERS)


def _places(chosen, names, among):
    """The places of columns given by name or by number, or None."""
    found = []
    for x in chosen:
        if type(x) is int:
            if not 0 <= x < len(among):
                return None
            found.append(among[x])
        elif names.count(x) == 1:
            found.append(names.index(x))
        else:
            return None
    return found


def _dated(w, names, kept):
    """The places of the index and of the columns with dates, or None."""
    index = None
    if w.index is not None:
        index = _places([w.index], names, kept)
        if index is None or index[0] not in kept:
            return None
        index = index[0]
    if type(w.dates) is not list:
        return index, [index] if w.dates and index is not None else []
    if any(type(x) is int for x in w.dates) and (index is not None or w.usecols is not None or type(names[0]) is int):
        return None
    dated = _places(w.dates, names, kept)
    if dated is None or not set(dated) <= set(kept) or len(set(dated)) < len(dated):
        return None
    return index, dated


def frame(filepath, w, kwds, flat):
    """The file as pandas reads it, or None when the scanner does not take it.
    w: the wishes(kwds)."""
    if not using_string_dtype():
        return None
    text_dtype = pd.StringDtype(na_value=np.nan)  # what pandas infers for text
    if text_dtype.storage != "python":
        return None
    delimiter = kwds.get("delimiter", ",")
    ways, kept, kinds, formats = [], None, {}, []
    if w.usecols is not None or w.dtype is not None or w.dates:
        head = kernels.csv_head(filepath, delimiter, w.skip)
        if head is None or (w.names is not None and len(w.names) != len(head[0])):
            return None
        raw, values = head if w.header else (head[0], head[0])
        names = w.names or (_header(raw) if w.header else list(range(len(raw))))
        if names is None:
            return None
        kept = list(range(len(names)))
        if w.usecols is not None:
            kept = _places(w.usecols, names, kept)
            if kept is None:
                return None
            kept = sorted(set(kept))
        if w.dtype is not None:
            wanted = w.dtype if type(w.dtype) is dict else {names[k]: w.dtype for k in kept}
            for name, kind in wanted.items():
                if type(name) is not type(names[0]) or names.count(name) != 1:
                    return None
                kinds[names.index(name)] = kind
        chosen = set(kept)
        ways = [1 if k not in chosen else 2 if kinds.get(k) in (str, "str") else 0 for k in range(len(names))]
        if w.dates:
            found = _dated(w, names, kept)
            if found is None or not kinds.keys().isdisjoint(found[1]):
                return None
            formats = [[]] * len(names)
            for k in found[1]:
                # Dates are read from the file where the first of them tells the format.
                format = w.format or (dates.format_of(values[k : k + 1], w.dayfirst) if len(values) == len(names) else None)
                parts = format and dates.parts_of(format)
                ways[k] = 3 if parts else 2
                formats[k] = parts or []
    simple = w.index is None and not w.dates and w.dtype is None
    found = kernels.scan_csv(filepath, delimiter, flat and simple, w.header, w.skip, w.missing, ways, formats)
    if isinstance(found, str):
        return None  # the reason
    raw, columns, ascii = found
    if (w.ascii and not ascii) or not columns or (w.names is not None and len(w.names) != len(columns)):
        return None
    names = w.names or (_header(raw) if w.header else list(range(len(raw))))
    if names is None:
        return None
    kept = list(range(len(names))) if kept is None else kept
    array_type = text_dtype.construct_array_type()

    found = _dated(w, names, kept)
    if found is None or found[0] in kinds:
        return None
    index, dated = found
    for k in dated:
        if ways[k] == 3:
            if (columns[k] == NAT).all():
                return None  # of another unit
            columns[k] = columns[k].view("M8[us]")
            continue
        format = w.format or dates.format_of(columns[k], w.dayfirst)
        made = None if format is None else dates._read(columns[k], format)
        if made is None or made[1] is not None:
            return None
        columns[k] = made[0].view("M8[us]")
    for k, kind in kinds.items():
        if k in kept:
            columns[k] = _as_kind(columns[k], kind, text_dtype)
            if columns[k] is None:
                return None

    def text(c):
        if isinstance(c, tuple):
            return FastStringArray(*c, text_dtype)
        return array_type._simple_new(c, text_dtype) if type(c) is np.ndarray and c.dtype == object else c

    rows = pd.RangeIndex(len(columns[kept[0]][-1] if type(columns[kept[0]]) is tuple else columns[kept[0]]))
    if index is not None:
        values = text(columns[index])
        if values.dtype == bool:
            return None
        name = names[index]
        if w.header and w.names is None and raw[index] == "":
            name = None
        rows = ensure_index_from_sequences([pd.arrays.DatetimeArray._simple_new(values, dtype=values.dtype) if values.dtype.kind == "M" else values], [name])
        kept = [k for k in kept if k != index]
        if not kept:
            return None
    labels = [names[k] for k in kept]
    arrays = [text(columns[k]) for k in kept]
    arrays = [pd.arrays.DatetimeArray._simple_new(x[np.newaxis], dtype=x.dtype) if x.dtype.kind == "M" else x for x in arrays]
    if all(type(label) is str for label in labels):  # as pd.Index(labels) makes it, without the look for a type
        header = pd.Index._simple_new(array_type._simple_new(np.array(labels, dtype=object), text_dtype))
    else:
        header = pd.Index(labels)
    return build.frame_of_arrays(arrays, rows, header)


def _header(raw):
    """The names of the columns, or None where some are the same."""
    names = [name or f"Unnamed: {i}" for i, name in enumerate(raw)]
    return names if len(set(names)) == len(names) else None


def _as_kind(values, kind, text_dtype):
    """A column as the type that the call asks for, or None."""
    if type(values) is tuple:
        return None
    if kind is str or kind == "str":
        return values
    if kind == "category":
        if values.dtype != object:
            return None  # categories that are numbers
        found = factorize_objects(values, True)
        if found is None:
            return None
        codes, uniques = found
        categories = pd.Index(text_dtype.construct_array_type()._simple_new(uniques, text_dtype))
        return pd.Categorical.from_codes(codes, categories=categories)
    kind = _NUMBERS[kind]
    if values.dtype == kind:
        return values
    if values.dtype == np.float64 and kind.kind == "f":
        return values.astype(kind)
    if values.dtype != np.int64:
        return None
    if kind.kind == "i":
        bounds = np.iinfo(kind)
        if len(values) and (values.min() < bounds.min or values.max() > bounds.max):
            return None
    return values.astype(kind)


# A file read by small(), for the call of read() that follows: (kwds, frame).
_ready = threading.local()


def read(filepath, kwds, flat=False):
    """readers._read_csv_parallel."""
    ready = getattr(_ready, "frame", None)
    _ready.frame = None
    if ready is not None and ready[0] is kwds:
        return NotImplemented if ready[1] is None else ready[1]
    w = wishes(kwds)
    made = None if w is None else frame(filepath, w, kwds, flat)
    return NotImplemented if made is None else made


#: The functions of pandas that the ones below call.
original: dict = {}


@functools.lru_cache(maxsize=4)
def _workers(pid):
    return original["workers"]()


def workers():
    """readers._default_n_workers: how many processors there are is asked once
    in each process, not for each file."""
    return _workers(os.getpid()) if pd.get_option("mode.max_threads") is None else NotImplemented


def can_read(filepath_or_buffer, kwds, flat=False):
    """readers._can_parallelize_csv: pandas reads small files, and those with
    options such as parse_dates, one thread at a time. A file that the scanner
    takes is read here, after the checks that pandas makes for a parallel read;
    pandas then asks read() for the frame."""
    from pandas.io.parsers import readers

    _ready.frame = None
    if readers.is_file_like(filepath_or_buffer):
        return NotImplemented
    filepath = readers.stringify_path(filepath_or_buffer)
    if type(filepath) is not str or "://" in filepath:
        return NotImplemented
    w = wishes(kwds)
    if w is None:
        return NotImplemented
    compression = kwds.get("compression", "infer")
    if type(compression) is not str and compression is not None:
        return NotImplemented
    try:
        if compression is not None and readers.infer_compression(filepath, compression) is not None:
            return NotImplemented
        if not os.path.isfile(filepath):
            return NotImplemented
    except (OSError, ValueError):
        return NotImplemented
    if kwds.get("engine") not in ("c", None) or kwds.get("iterator") or kwds.get("chunksize") is not None or not kwds.get("low_memory", True):
        return NotImplemented
    made = frame(filepath, w, kwds, flat)
    _ready.frame = (kwds, made)
    return NotImplemented if made is None else True


# ---------------------------------------------------------------------------
# Writing
# ---------------------------------------------------------------------------
_DELIMITERS = frozenset(",;\t|~^#&!@")
_TICKS = {"s": 1, "ms": 10**3, "us": 10**6, "ns": 10**9}
_CELLS = 4_000_000  # written at a time


def _column(values):
    """A column for write_csv, or None."""
    kind = type(values)
    if kind is np.ndarray:
        if values.ndim != 1 or not values.dtype.isnative:
            return None
        values, dtype = np.ascontiguousarray(values), values.dtype
        if dtype == np.float64:
            return "f", values
        if dtype == np.float32:
            return "e", values
        if dtype.kind == "i":
            return "i", values.astype(np.int64, copy=False)
        if dtype.kind == "u":
            return "u", values.astype(np.uint64, copy=False)
        if dtype.kind == "b":
            return "b", values
        return ("O", values) if dtype == object else None
    if kind is pd.arrays.StringArray or kind is FastStringArray:
        return "O", np.ascontiguousarray(values._ndarray if kind is pd.arrays.StringArray else np.asarray(values, dtype=object))
    if kind is pd.arrays.DatetimeArray and values.tz is None and values.unit in _TICKS:
        return "M", np.ascontiguousarray(values.asi8), _TICKS[values.unit]
    if kind is pd.Categorical and type(values.categories.array) is pd.arrays.StringArray:
        return "c", values.codes.astype(np.int64), np.ascontiguousarray(values.categories.array._ndarray)
    return None


def _writes(self):
    """The columns for write_csv and the head as text, or None."""
    obj = self.obj
    if type(obj) is not pd.DataFrame or type(obj._mgr) is not BlockManager or self.has_mi_columns or self.nlevels > 1 or not len(self.cols):
        return None
    if self.float_format is not None or self.decimal != "." or self.date_format is not None or self.quoting != 0:
        return None
    if self.quotechar != '"' or self.doublequote is not True or self.escapechar is not None or self.errors != "strict":
        return None
    if self.sep not in _DELIMITERS or self.lineterminator not in ("\n", "\r\n") or self.chunksize < 1:
        return None
    missing = self.na_rep
    if type(missing) is not str or not missing.isascii() or len(missing) > 24 or not set(missing).isdisjoint(self.sep + '"\r\n'):
        return None
    if self.encoding not in _UTF8 or self.storage_options is not None:
        return None
    columns = [obj._mgr.iget_values(k) for k in range(len(obj.columns))]
    if self.nlevels:
        index = self.data_index
        if type(index) not in (pd.Index, pd.RangeIndex, pd.DatetimeIndex):
            return None
        columns.insert(0, index._values)
    columns = [_column(x) for x in columns]
    if any(x is None for x in columns):
        return None
    head = io.StringIO()
    if self._need_to_save_header:
        csv.writer(head, lineterminator=self.lineterminator, delimiter=self.sep, quoting=0).writerow(self.encoded_labels)
    return columns, head.getvalue()


def _target(self):
    """The path that the text goes to, a StringIO, or None."""
    from pandas.io.common import infer_compression, stringify_path

    target = self.filepath_or_buffer
    if type(target) is io.StringIO:
        return target if self.compression in ("infer", None) else None
    target = stringify_path(target)
    if type(target) is not str or "://" in target or self.mode not in ("w", "a"):
        return None
    method = self.compression.get("method") if isinstance(self.compression, dict) else self.compression
    try:
        return target if infer_compression(target, method) is None else None
    except ValueError:
        return None


def save(self):
    """CSVFormatter.save."""
    from pandas.io.common import get_handle

    target = _target(self)
    if target is None:
        return NotImplemented
    wanted = _writes(self)
    if wanted is None:
        return NotImplemented
    columns, head = wanted
    n = len(self.data_index)
    step = self.chunksize * max(1, _CELLS // (self.chunksize * len(columns)))

    def blocks(at):
        part = [(kind, values[at : at + step], *more) for kind, values, *more in columns] if n > step else columns
        return kernels.write_csv(part, min(step, n - at), self.sep, self.lineterminator, self.na_rep, self.chunksize)

    first = blocks(0) if n else []
    if first is None:
        return NotImplemented
    if type(target) is io.StringIO or self.mode == "a":  # nothing is written before all is there
        made = [first, *(blocks(at) for at in range(step, n, step))]
        if any(x is None for x in made):
            return NotImplemented
    else:
        made = _one_by_one(first, blocks, range(step, n, step))
    try:
        with get_handle(self.filepath_or_buffer, self.mode, encoding=self.encoding, errors=self.errors, compression=self.compression) as handles:
            handle = handles.handle
            handle.write(head)
            if type(target) is io.StringIO:
                for part in made:
                    for block in part:
                        handle.write(str(memoryview(block), "utf-8"))
            else:
                handle.flush()
                for part in made:
                    for block in part:
                        handle.buffer.write(memoryview(block))
    except _Unwritable:
        return NotImplemented  # pandas starts the file again
    return None


class _Unwritable(Exception):
    pass


def _one_by_one(first, blocks, places):
    yield first
    for at in places:
        made = blocks(at)
        if made is None:
            raise _Unwritable
        yield made


def patch(to):
    from pandas.io.formats.csvs import CSVFormatter
    from pandas.io.parsers import readers

    original["workers"] = readers._default_n_workers
    _workers.cache_clear()
    to.function("read_csv_small", readers, "_default_n_workers", workers)
    to.method("to_csv", CSVFormatter, "save", save)
