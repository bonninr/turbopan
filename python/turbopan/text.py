"""String methods of text columns in one pass over the rows, regular
expressions among them.

The kernels take the rows of ASCII text. The original method answers for the
others, and for the whole column where the kernels do not know an option.
Every function returns NotImplemented to leave the call to pandas.
"""
from __future__ import annotations

import functools
import re
from re import _constants as sre
from re import _parser

import numpy as np
import pandas as pd
from pandas.api.extensions import no_default

from ._core import kernels
from .arrays import MIN_ELEMENTS, factorize_objects, objects

#: Columns with fewer rows than this go to pandas.
LEAST = 32

_ALL = 2**62
_LEFT = np.iinfo(np.int64).min + 1

# What install() calls instead: the methods of pandas by name.
original: dict = {}


def _texts(array):
    """The objects of a string array that marks missing values with NaN, or None."""
    if type(array) is not pd.arrays.StringArray or array.dtype.na_value is not np.nan:
        return None
    return objects(array, LEAST)


def _ascii(*texts) -> bool:
    return all(type(x) is str and x.isascii() for x in texts)


# ---------------------------------------------------------------------------
# Regular expressions
# ---------------------------------------------------------------------------
class _Unsupported(Exception):
    pass


_ACCEPT, _ONE, _MANY, _MARK, _LOOP, _LOOP_END, _FORK, _PLACE, _LOOK = range(9)
_WAYS = {sre.MIN_REPEAT: 0, sre.MAX_REPEAT: 1, sre.POSSESSIVE_REPEAT: 2}
_KINDS = {
    sre.CATEGORY_DIGIT: str.isdigit,
    sre.CATEGORY_SPACE: str.isspace,
    sre.CATEGORY_WORD: lambda c: c.isalnum() or c == "_",
}
_NOT_KINDS = {sre.CATEGORY_NOT_DIGIT: sre.CATEGORY_DIGIT, sre.CATEGORY_NOT_SPACE: sre.CATEGORY_SPACE, sre.CATEGORY_NOT_WORD: sre.CATEGORY_WORD}
_CHARACTERS = [chr(k) for k in range(128)]
_SET_WARNINGS = ("[[", "--", "&&", "||", "~~")  # inside [ ] the parser warns about these


class _Program:
    """The nodes of kernels.Regex, made from the last one to the first."""

    def __init__(self, tree):
        self.flags = tree.state.flags
        if self.flags & ~(re.IGNORECASE | re.MULTILINE | re.DOTALL | re.VERBOSE | re.UNICODE | re.ASCII):
            raise _Unsupported
        self.nodes, self.loops = [], 0
        self.first = self.chain(tree, self.add(_ACCEPT, -1))

    def add(self, op, following, child=-1, way=1, a=0, b=0, c=0, low=0, high=0) -> int:
        if len(self.nodes) > 2000:
            raise _Unsupported
        self.nodes.append((op, following, child, way, a, b, c, low, high))
        return len(self.nodes) - 1

    def chain(self, items, following) -> int:
        for op, value in reversed(list(items)):
            following = self.item(op, value, following)
        return following

    def lower(self, characters) -> set:
        return {c.lower() for c in characters} if self.flags & re.IGNORECASE else set(characters)

    def members(self, op, value) -> set | None:
        """The ASCII characters that an item takes, or None if it takes another
        number of them than one."""
        negate = op is sre.NOT_LITERAL
        if op is sre.LITERAL or negate:
            found = self.range(value, value)
        elif op is sre.ANY:
            return set(_CHARACTERS) if self.flags & re.DOTALL else set(_CHARACTERS) - {"\n"}
        elif op is sre.IN:
            found = set()
            for kind, x in value:
                if kind is sre.NEGATE:
                    negate = True
                elif kind is sre.LITERAL:
                    found |= self.range(x, x)
                elif kind is sre.RANGE:
                    found |= self.range(*x)
                elif kind is sre.CATEGORY:
                    found |= self.category(x)
                else:
                    raise _Unsupported
        else:
            return None
        found = self.lower(found)
        folds = self.flags & re.IGNORECASE
        return {c for c in _CHARACTERS if ((c.lower() if folds else c) in found) != negate}

    def range(self, low, high) -> set:
        if high > 127 and self.flags & re.IGNORECASE:
            raise _Unsupported  # some of them are ASCII letters in the other case
        return set(_CHARACTERS[low : high + 1])

    def category(self, kind) -> set:
        if kind in _NOT_KINDS:
            return set(_CHARACTERS) - self.category(_NOT_KINDS[kind])
        if kind not in _KINDS:
            raise _Unsupported
        if kind is sre.CATEGORY_SPACE and self.flags & re.ASCII:
            return set(" \t\n\r\f\v")
        return {c for c in _CHARACTERS if _KINDS[kind](c)}

    def one(self, op, following, characters, **more) -> int:
        halves = [sum(1 << ord(c) % 64 for c in characters if ord(c) // 64 == half) for half in (0, 1)]
        low, high = (x - 2**64 if x >= 2**63 else x for x in halves)
        return self.add(op, following, low=low, high=high, **more)

    def item(self, op, value, following) -> int:
        characters = self.members(op, value)
        if characters is not None:
            return self.one(_ONE, following, characters)
        if op in _WAYS:
            return self.repeat(op, *value, following)
        if op is sre.SUBPATTERN:
            group, added, removed, body = value
            if added or removed:
                raise _Unsupported
            if group is None:
                return self.chain(body, following)
            end = self.add(_MARK, following, a=2 * group - 1)
            return self.add(_MARK, self.chain(body, end), a=2 * group - 2)
        if op is sre.BRANCH:
            first, *others = reversed([self.chain(way, following) for way in value[1]])
            for way in others:
                first = self.add(_FORK, -1, child=way, a=first)
            return first
        if op is sre.AT:
            lines = bool(self.flags & re.MULTILINE)
            place = {
                sre.AT_BEGINNING: 1 if lines else 0,
                sre.AT_BEGINNING_STRING: 0,
                sre.AT_END: 4 if lines else 3,
                sre.AT_END_STRING: 2,
                sre.AT_BOUNDARY: 5,
            }.get(value)
            if place is None:
                raise _Unsupported
            return self.add(_PLACE, following, a=place)
        if op is sre.ASSERT or op is sre.ASSERT_NOT:
            way, body = value
            low, high = body.getwidth()
            if _captures(body) or (way < 0 and low != high):
                raise _Unsupported
            child = self.chain(body, self.add(_ACCEPT, -1))
            return self.add(_LOOK, following, child=child, a=int(op is sre.ASSERT), b=low if way < 0 else 0)
        raise _Unsupported

    def repeat(self, op, low, high, body, following) -> int:
        most = -1 if high is sre.MAXREPEAT else int(high)
        items = list(body)
        while len(items) == 1 and items[0][0] is sre.SUBPATTERN and items[0][1][:3] == (None, 0, 0):
            items = list(items[0][1][3])
        characters = self.members(*items[0]) if len(items) == 1 else None
        if characters is not None:
            return self.one(_MANY, following, characters, way=_WAYS[op], a=int(low), b=most)
        if op is sre.POSSESSIVE_REPEAT or (_captures(body) and most != 1):
            raise _Unsupported
        loop = self.add(_LOOP, following)
        number, self.loops = self.loops, self.loops + 1
        child = self.chain(items, self.add(_LOOP_END, -1, child=loop))
        self.nodes[loop] = (_LOOP, following, child, _WAYS[op], int(low), most, number, 0, 0)
        return loop


def _captures(body) -> bool:
    for op, value in body:
        if op is sre.SUBPATTERN and (value[0] is not None or _captures(value[3])):
            return True
        if op in _WAYS and _captures(value[2]):
            return True
        if op is sre.BRANCH and any(_captures(way) for way in value[1]):
            return True
        if op in (sre.ASSERT, sre.ASSERT_NOT) and _captures(value[1]):
            return True
        if op in (sre.ATOMIC_GROUP, sre.GROUPREF_EXISTS):
            return True
    return False


@functools.lru_cache(maxsize=512)
def _compiled(pattern, flags):
    if any(x in pattern for x in _SET_WARNINGS):
        return None
    try:
        tree = _parser.parse(pattern, flags)
        program = _Program(tree)
        nodes = np.array(program.nodes, dtype=np.int64)
        return kernels.Regex(nodes, program.first, tree.state.groups - 1, program.loops)
    except (_Unsupported, re.error, ValueError, OverflowError, RecursionError):
        return None


def regex(pattern, flags=0):
    """kernels.Regex for a pattern whose matches in ASCII text are those of
    `re`, or None."""
    if type(pattern) is re.Pattern:
        if flags:
            return None
        pattern, flags = pattern.pattern, pattern.flags
    if type(pattern) is not str or type(flags) not in (int, re.RegexFlag):
        return None
    return _compiled(pattern, int(flags))


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------
def _made(array, found, rest):
    """The string array of a kernel's result; rest(array) answers for the rows
    left over, or raises what the original raises."""
    if found is None:
        return NotImplemented
    (texts,), left = found
    if left is not None:
        texts[left] = rest(array[left])._ndarray
    return array._from_backing_data(texts)


def _numbers(array, found, rest, dtype, missing):
    """The numbers of a kernel's result as the original gives them."""
    if found is None:
        return NotImplemented
    odd = found < 0
    if not odd.any():
        return found.astype(dtype, copy=False)
    left = np.flatnonzero(found == _LEFT)
    absent = odd
    if len(left):
        absent = odd.copy()
        absent[left] = False
    if dtype == np.int64 and absent.any():
        found = found.astype(np.float64)
        found[absent] = np.nan
    else:
        found[absent] = missing
    if len(left):
        found[left] = rest(array[left])
    return found if found.dtype == np.float64 else found.astype(dtype, copy=False)


def _once_each(native, array, texts, args, kwargs):
    """The result of a native for each distinct text, handed to its rows, or
    None where few texts repeat."""
    if len(texts) < MIN_ELEMENTS or kernels.repeated_share(texts) < 0.5:
        return None
    found = factorize_objects(np.ascontiguousarray(texts), False)
    if found is None:
        return None
    codes, distinct = found
    missing = codes < 0
    if missing.any():
        codes[missing] = len(distinct)
        distinct = np.append(distinct, np.array([np.nan], dtype=object))
    made = native(array._from_backing_data(distinct), *args, **kwargs)
    if made is NotImplemented:
        return NotImplemented
    return array._from_backing_data(kernels.take_objects(made._ndarray, codes)[1])


def _simple(name, kernel):
    """A native for a method that maps texts to texts: kernel(texts, *args) is
    None, or NotImplemented for options it does not know."""

    def native(self, *args, **kwargs):
        texts = _texts(self)
        if texts is None:
            return NotImplemented
        made = _once_each(native, self, texts, args, kwargs)
        if made is not None:
            return made
        found = kernel(texts, *args, **kwargs)
        if found is NotImplemented:
            return NotImplemented
        return _made(self, found, lambda rows: original[name](rows, *args, **kwargs))

    return native


def _slice(texts, start=None, stop=None, step=None):
    if step not in (None, 1) or any(x is not None and type(x) is not int for x in (start, stop)):
        return NotImplemented
    if any(x is not None and abs(x) > _ALL for x in (start, stop)):
        return NotImplemented
    return kernels.text_slice(texts, start or 0, _ALL if stop is None else stop, np.nan)


def _get(texts, i):
    return kernels.text_pick(texts, i, np.nan) if type(i) is int and abs(i) < _ALL else NotImplemented


def _strip(left, right):
    def kernel(texts, to_strip=None):
        if to_strip is None:
            to_strip = " \t\n\r\v\f\x1c\x1d\x1e\x1f"
        elif type(to_strip) is not str:
            return NotImplemented
        return kernels.text_strip(texts, "".join(filter(str.isascii, to_strip)), left, right, np.nan)

    return kernel


def _case(to):
    return lambda texts: kernels.text_case(texts, to, np.nan)


def _replace(texts, pat, repl, n=-1, case=True, flags=0, regex=True):
    if type(repl) is not str or type(n) is not int or not repl.isascii() or type(flags) not in (int, re.RegexFlag):
        return NotImplemented
    if case is False:
        flags |= re.IGNORECASE
    if not regex and not flags:
        if not _ascii(pat) or not pat:
            return NotImplemented
        return kernels.text_replace(texts, pat, repl, _ALL if n < 0 else n, np.nan)
    if not regex and type(pat) is str:
        pat = re.escape(pat)
    compiled = globals()["regex"](pat, flags)
    if compiled is None:
        return NotImplemented
    between, groups = [""], []
    try:
        parts = _parser.parse_template(repl, pat if type(pat) is re.Pattern else re.compile(pat, flags))
        if type(parts) is tuple:  # before Python 3.12: the groups with their places, and the texts with gaps there
            groups_at = dict(parts[0])
            parts = [groups_at.get(k, text) for k, text in enumerate(parts[1])]
        for part in parts:
            if type(part) is int:
                groups.append(part)
                between.append("")
            else:
                between[-1] += part
    except (re.error, IndexError):
        return NotImplemented
    if not _ascii(*between):
        return NotImplemented
    return kernels.text_sub(texts, compiled, between, groups, n if n > 0 else _ALL, np.nan)


natives = {
    "_str_slice": _simple("_str_slice", _slice),
    "_str_get": _simple("_str_get", _get),
    "_str_strip": _simple("_str_strip", _strip(True, True)),
    "_str_lstrip": _simple("_str_lstrip", _strip(True, False)),
    "_str_rstrip": _simple("_str_rstrip", _strip(False, True)),
    "_str_lower": _simple("_str_lower", _case(0)),
    "_str_casefold": _simple("_str_casefold", _case(0)),
    "_str_upper": _simple("_str_upper", _case(1)),
    "_str_title": _simple("_str_title", _case(2)),
    "_str_capitalize": _simple("_str_capitalize", _case(3)),
    "_str_swapcase": _simple("_str_swapcase", _case(4)),
    "_str_replace": _simple("_str_replace", _replace),
}


def _native(function):
    natives[function.__name__] = function
    return function


@_native
def _str_count(self, pat, flags=0):
    texts, compiled = _texts(self), regex(pat, flags)
    if texts is None or compiled is None:
        return NotImplemented
    found = kernels.text_count(texts, compiled)
    return _numbers(self, found, lambda rows: original["_str_count"](rows, pat, flags), np.dtype(np.int64), 0)


def _predicate(self, name, compiled, na, anchored, whole, args):
    texts = _texts(self)
    if texts is None or compiled is None or not (na is no_default or type(na) is bool):
        return NotImplemented
    found = kernels.text_match(texts, compiled, anchored, whole)
    return _numbers(self, found, lambda rows: original[name](rows, *args), np.dtype(bool), int(na is True))


def match(self, pat, case=True, flags=0, na=no_default):
    if type(case) is not bool or (type(pat) is re.Pattern and (flags or not case)):
        return NotImplemented
    compiled = regex(pat, flags if case else flags | re.IGNORECASE)
    return _predicate(self, "_str_match", compiled, na, True, False, (pat, case, flags, na))


def fullmatch(self, pat, case=True, flags=0, na=no_default):
    if type(case) is not bool or type(pat) is not str:
        return NotImplemented
    compiled = regex(pat, flags if case else flags | re.IGNORECASE)
    return _predicate(self, "_str_fullmatch", compiled, na, True, True, (pat, case, flags, na))


natives["_str_match"], natives["_str_fullmatch"] = match, fullmatch


def contains(self, pat, case=True, flags=0, na=no_default, regex=True):
    if type(case) is not bool or type(pat) not in (str, re.Pattern):
        return NotImplemented
    if not regex:
        if case or not _ascii(pat):
            return NotImplemented
        compiled = globals()["regex"](re.escape(pat), re.IGNORECASE)
    else:
        if type(pat) is re.Pattern and (flags or not case):
            return NotImplemented
        compiled = globals()["regex"](pat, flags if case else flags | re.IGNORECASE)
    return _predicate(self, "_str_contains", compiled, na, False, False, (pat, case, flags, na, regex))


@_native
def _str_extract(self, pat, flags=0, expand=True):
    if expand is not False:
        return NotImplemented
    texts, compiled = _texts(self), regex(pat, flags)
    if texts is None or compiled is None or not compiled.groups:
        return NotImplemented
    made = _once_each(_str_extract, self, texts, (pat, flags, expand), {})
    if made is not None:
        return made
    # pandas has None, not NaN, where a match leaves the group out: those rows
    # are left to it.
    found = kernels.text_extract(texts, compiled, np.nan, True)
    if found is not None:
        found = found[0][:1], found[1]
    return _made(self, found, lambda rows: original["_str_extract"](rows, pat, flags, False))


# ---------------------------------------------------------------------------
# Results of several columns
# ---------------------------------------------------------------------------
def _frame(orig, columns, labels, left=None, rest=None):
    """A frame of `columns` of texts; rest(rows) is the original's frame for the
    rows left over."""
    if left is not None:
        others = rest(orig.iloc[left])
        for k, texts in enumerate(columns):
            texts[left] = np.asarray(others.iloc[:, k], dtype=object) if k < others.shape[1] else np.nan
    arrays = [orig.array._from_backing_data(texts) for texts in columns]
    made = pd.DataFrame._from_arrays(arrays, columns=pd.Index(labels), index=orig.index, verify_integrity=False)
    return made.__finalize__(orig, method="str")


def extract(self, pat, flags=0, expand=True):
    """Series.str.extract into a frame."""
    orig = self._orig
    if type(orig) is not pd.Series or type(expand) is not bool:
        return NotImplemented
    texts, compiled = _texts(orig.array), regex(pat, flags)
    if texts is None or compiled is None or not compiled.groups or (not expand and compiled.groups == 1):
        return NotImplemented
    found = kernels.text_extract(texts, compiled, np.nan, False)
    if found is None:
        return NotImplemented
    from pandas.core.strings.accessor import get_group_names

    labels = get_group_names(re.compile(pat, flags=flags))
    return _frame(orig, *found[:1], labels, found[1], lambda rows: original["extract"](rows.str, pat, flags, True))


_SPECIAL = frozenset(".^$*+?{}[]\\|()")


def literal(pat, regex):
    """Whether str.split takes `pat` as it stands."""
    if type(pat) is not str or not pat or not pat.isascii():
        return False
    if regex is False or (regex is None and len(pat) == 1):
        return True
    return _SPECIAL.isdisjoint(pat)


def split(self, pat=None, *, n=-1, expand=False, regex=None):
    """Series.str.split into a frame, at a text or at whitespace."""
    orig = self._orig
    if type(orig) is not pd.Series or expand is not True or type(n) is not int or n < -1 or regex not in (None, False, True):
        return NotImplemented
    if regex is True if pat is None else not literal(pat, regex):
        return NotImplemented
    texts = _texts(orig.array)
    if texts is None:
        return NotImplemented
    counts = kernels.text_pieces(texts, pat or "", n)
    if counts is None:
        return NotImplemented
    left = np.flatnonzero(counts == _LEFT)
    others = [x.split(pat, n or -1) for x in texts[left]]
    width = max(int(counts.max()), max(map(len, others), default=0), int((counts < 0).any()))
    if not 0 < width <= 256:
        return NotImplemented
    found = kernels.text_split(texts, pat or "", n, width, np.nan)
    if found is None:
        return NotImplemented
    for i, pieces in zip(left.tolist(), others):
        for k in range(width):
            found[0][k][i] = pieces[k] if k < len(pieces) else np.nan
    return _frame(orig, found[0], range(width))
