"""String methods on text columns, each with and without acceleration
(parity.py), or with the argument "patterns" the regular expressions of the
kernels against `re`."""
import random
import re
import sys
import warnings

import numpy as np
import pandas as pd

from parity import case, main
from turbopan import text
from turbopan._core import kernels

N = 5_000
rng = np.random.default_rng(5)
warnings.filterwarnings("ignore", "This pattern is interpreted as a regular expression")


# ---------------------------------------------------------------------------
# Patterns
# ---------------------------------------------------------------------------
KNOWN = [
    r",\s*([^.]+)\.", r"(\d+)", r"([a-z]+)(\d*)", r"^\s+|\s+$", r"(?i)MR|mrs", r"\bab\b", r"(a|ab)(c|bcd)(d*)", r"(?P<x>a)?(?P<y>b)?",
    r"(?:ab)*c", r"(?:ab)*?c", r"(?:a|b){2,3}?c", r"a{2}", r"a{,2}b", r"(?=a)\w", r"(?<=a)b", r"(?<!a)b", r"(?!ab)a", r"[^\W\d_]+", r"\S+@\S+\.\w+",
    r"a*", r"a*?", r"(?:a*)*", r"(?:a*?)*b", r"(?:a|)*b", r"(?:|a)+", r"$", r"^", r"\Z", r"\A", r"a|", r"|a", r"(a)|b", r"(a)|(b)|c", r"(?:(a)|b)c", r"((a)b)?c", r"(a?)(b?)",
    r"a++b", r"a?+a", r"[ab]*+c", r".", r"(?s).", r"(?m)^a", r"(?m)a$", r"a$", r"\n", r"[\s\S]", r"[^a]", r"(?i)[a-c]+", r"(?i)[^a-c]+", r"\x41", r"[\]\-]", r"(?a:a)", r"\w+?\b",
    r"(?:a{1,2}){2}", r"(?:(?:ab?)+c?)*d", r"(a+)+b", r"\d{4}-\d{2}-\d{2}", r"(\d{1,3})(?=(?:\d{3})+$)", r"\.", r"\$", r"(?x) a  b # c", r"é", r"[é-ü]", r"(?i)é", r"(?i)ſ", r"(\w)\1",
]
ALPHABET = ["a", "b", "ab", "c", "A", "B", "1", "23", " ", "\n", "\t", ".", "_", "-", "\x1c", "\0"]


def random_pattern(r, depth=3) -> str:
    def atom(depth):
        kind = r.randrange(12)
        if kind < 5 or depth == 0:
            return r.choice(["a", "b", "c", "1", " ", ".", r"\d", r"\w", r"\s", r"\S", "[ab]", "[^a]", "[a-c1]", r"[\s\d]", r"\n"])
        if kind < 7:
            return "(" + alternatives(depth - 1) + ")"
        if kind < 9:
            return "(?:" + alternatives(depth - 1) + ")"
        if kind == 9:
            return r.choice(["^", "$", r"\b", r"\A", r"\Z"])
        return r.choice(["(?=", "(?!"]) + alternatives(0) + ")"

    def item(depth):
        made = atom(depth)
        if made[0] in "^$" or made[:2] in (r"\b", r"\A", r"\Z", "(?") and made[:3] != "(?:":
            return made
        return made + r.choice(["", "", "", "", "*", "+", "?", "*?", "+?", "??", "{2}", "{1,2}", "{,2}?", "{1,}"])

    def alternatives(depth):
        return "|".join("".join(item(depth) for _ in range(r.randrange(1, 4))) for _ in range(r.choice([1, 1, 1, 2, 3])))

    return r.choice(["", "", "", "(?i)", "(?m)", "(?s)"]) + alternatives(depth)


def patterns():
    r = random.Random(3)
    checked = 0
    for pattern in [*KNOWN, *(random_pattern(r) for _ in range(2500))]:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                expected = re.compile(pattern)
        except re.error:
            continue
        made = text.regex(pattern)
        if made is None:
            continue
        checked += 1
        rows = ["", *("".join(r.choice(ALPHABET) for _ in range(r.randrange(1, 9))) for _ in range(40))]
        column = np.array(rows, dtype=object)

        def numbers(found, right):
            for row, a, b in zip(rows, found.tolist(), right):
                assert a == text._LEFT or a == b, (pattern, row, a, b)

        numbers(kernels.text_match(column, made, False, False), [expected.search(x) is not None for x in rows])
        numbers(kernels.text_match(column, made, True, False), [expected.match(x) is not None for x in rows])
        numbers(kernels.text_match(column, made, True, True), [expected.fullmatch(x) is not None for x in rows])
        numbers(kernels.text_count(column, made), [sum(1 for _ in expected.finditer(x)) for x in rows])
        between = ["<", *("|" for _ in range(expected.groups + 1))]
        found, left = kernels.text_sub(column, made, between, list(range(expected.groups + 1)), 2, np.nan)
        skip = set() if left is None else set(left.tolist())
        for k, row in enumerate(rows):
            right = expected.sub(lambda m: "<" + "".join((g or "") + "|" for g in (m[0], *m.groups())), row, count=2)
            assert k in skip or found[0][k] == right, (pattern, row, found[0][k], right)
        if expected.groups:
            found, left = kernels.text_extract(column, made, None, False)
            skip = set() if left is None else set(left.tolist())
            for k, row in enumerate(rows):
                m = expected.search(row)
                right = m.groups() if m else (None,) * expected.groups
                assert k in skip or tuple(c[k] for c in found) == right, (pattern, row, [c[k] for c in found], right)
    print(f"{checked} patterns match")
    assert checked > 1200


# ---------------------------------------------------------------------------
# Columns
# ---------------------------------------------------------------------------
def texts(pool, missing=0.05):
    values = np.array(pool, dtype=object)[rng.integers(0, len(pool), N)]
    values[rng.random(N) < missing] = np.nan
    return pd.Series(values, dtype="str", name="text")


names = [f"{a}, {t}. {b}" for a, t, b in zip(rng.permutation(5000).astype(str), rng.choice(["Mr", "Mrs", "Dr"], 5000), rng.permutation(5000).astype(str))]
odd = ["", " ", "a", "Ab c", "\t x\n", "a,b,,c", ",", "two  words here", "it's o'clock", "\u00e9t\u00e9 bleu", "\u0141\u00f3d\u017a, x", "\U0001f600", "STRASSE stra\u00dfe", "a.b.c", "2013-04-05", "A1b2", "\x1cz\x85"]
odd = odd * 40 + ["x" * 3000]
columns = {
    "names": texts(names, 0),
    "many": pd.concat([texts(names)] * 12, ignore_index=True),
    "odd": texts(odd),
    "ascii": texts([x for x in odd if x.isascii()]),
    "long": texts([x * k for x in names[:50] for k in (1, 9)], 0.5),
    "none": texts(names[:3], 1),
    "short": texts(odd)[:100],
    "labelled": texts(odd).set_axis(rng.permutation(N)),
}
for name, s in columns.items():
    if name == "many":
        continue

    def add(label, fn, *native, s=s, name=name):
        case(f"{name} {label}", lambda: fn(s), *native)

    for method in ("lower", "upper", "title", "capitalize", "swapcase", "casefold", "strip", "lstrip", "rstrip"):
        add(method, lambda s, method=method: getattr(s.str, method)(), f"str_{method}")
    for method in ("isalpha", "isdigit", "isspace", "isupper", "len"):
        add(method, lambda s, method=method: getattr(s.str, method)())
    for chars in ("a", " x", "", "\u00e9a", ".,"):
        add(f"strip {chars!a}", lambda s, chars=chars: s.str.strip(chars), "str_strip")
        add(f"rstrip {chars!a}", lambda s, chars=chars: s.str.rstrip(chars), "str_rstrip")
    for bounds in ((None, None), (1, None), (None, 3), (-2, None), (1, -1), (2, 1), (0, 0), (-100, 100)):
        add(f"slice {bounds}", lambda s, bounds=bounds: s.str.slice(*bounds), "str_slice")
    add("slice step", lambda s: s.str[::2])
    for k in (0, 2, -1, -40):
        add(f"get {k}", lambda s, k=k: s.str[k], "str_get")
    for args in ((".", ""), ("a", "bb"), (",", "\u00e9"), ("wo", "WO"), ("x", ""), ("", "-"), ("\u00e9", "e")):
        for n in (-1, 0, 1, 2):
            add(f"replace {args!a} {n}", lambda s, args=args, n=n: s.str.replace(*args, n=n, regex=False))
    add("replace native", lambda s: s.str.replace("a", "b", regex=False), "str_replace")
    add("replace case", lambda s: s.str.replace("A", "-", case=False, regex=False), "str_replace")
    for pat, repl in ((r"\s+", " "), (r"(\w+), (\w+)", r"\2 \1"), (r"a*", "-"), (r"(a)|(b)", r"[\1\2]"), (r"\d", r"\g<0>\g<0>"), (r"x", r"\n"), (r"(?P<k>\d+)", r"<\g<k>>")):
        add(f"sub {pat}", lambda s, pat=pat, repl=repl: s.str.replace(pat, repl, regex=True), "str_replace")
        add(f"sub {pat} twice", lambda s, pat=pat, repl=repl: s.str.replace(re.compile(pat), repl, n=2, regex=True), "str_replace")
    add("sub call", lambda s: s.str.replace(r"\d", lambda m: m[0] * 2, regex=True))
    add("sub bad group", lambda s: s.str.replace(r"\d", r"\1", regex=True))
    add("sub bad pattern", lambda s: s.str.replace("(", "", regex=True))
    for pat in (r"\d+", r"^[A-Z]", r"a|b", r"(?i)mr", r"\.$", r"\u00e9", r"(\w)\1"):
        for method in ("contains", "match", "fullmatch"):
            native = () if pat in (r"\u00e9", r"(\w)\1") else (f"str_{method}",)
            add(f"{method} {pat}", lambda s, method=method, pat=pat: getattr(s.str, method)(pat), *native)
            add(f"{method} {pat} na", lambda s, method=method, pat=pat: getattr(s.str, method)(pat, na=True), *native)
            add(f"{method} {pat} case", lambda s, method=method, pat=pat: getattr(s.str, method)(pat, case=False))
        add(f"count {pat}", lambda s, pat=pat: s.str.count(pat))
    add("contains text", lambda s: s.str.contains("mr.", case=False, regex=False), "str_contains")
    add("contains compiled", lambda s: s.str.contains(re.compile("mr", re.I)), "str_contains")
    add("contains flags", lambda s: s.str.contains("mr", flags=re.I), "str_contains")
    add("contains bad", lambda s: s.str.contains("["))
    for pat in (r",\s*([^.]+)\.", r"([a-z])([0-9])?", r"(?P<one>\w+)\W+(?P<two>\w+)?", r"(\d+)-(?P<m>\d+)", r"(a*)", r"(b)|c"):
        for expand in (True, False) if pat != "(b)|c" else (True,):
            add(f"extract {pat} {expand}", lambda s, pat=pat, expand=expand: s.str.extract(pat, expand=expand), "str_extract")
    add("extract absent", lambda s: list(map(str, s.str.extract("(b)|c", expand=False))), "str_extract")
    add("extract no group", lambda s: s.str.extract("a"))
    add("extract flags", lambda s: s.str.extract("(A)", flags=re.I), "str_extract")
    for args in ((), (" ",), (",",), (".",), ("wo",), ("",), (r"\s",)):
        for n in (-1, 0, 1, 2):
            add(f"split {args} {n}", lambda s, args=args, n=n: s.str.split(*args, n=n, expand=True))
            add(f"split lists {args} {n}", lambda s, args=args, n=n: s.str.split(*args, n=n))
    add("split native", lambda s: s.str.split(",", expand=True), "str_split")
    add("split literal", lambda s: s.str.split("o w", expand=True, regex=False), "str_split")
    add("rsplit", lambda s: s.str.rsplit(",", n=1, expand=True))
    add("partition", lambda s: s.str.partition(","))
    add("findall", lambda s: s.str.findall(r"\d"))
    add("attrs", lambda s: s.set_flags(allows_duplicate_labels=False).str.lower().flags.allows_duplicate_labels if s.index.is_unique else None)
    add("index", lambda s: pd.Index(s).str.lower())
    add("index split", lambda s: pd.Index(s).str.split(",", expand=True).nlevels)
    add("object", lambda s: s.astype(object).str.upper())
    add("string", lambda s: s.astype("string").str.strip())
    add("category", lambda s: s.astype("category").str.lower())
many = columns["many"]
case("many lower", lambda: many.str.lower(), "str_lower")
case("many extract", lambda: many.str.extract(r"(\d+), (\w+)"), "str_extract")
case("many count", lambda: many.str.count(r"\d"), "str_count")
case("many split", lambda: many.str.split(expand=True), "str_split")
pool = ["Mr. Ab", "é Ü", "  a b\t", "", "ß", "ab-12", None, "\x1c", "ŉ", "aé1"]
for name, kinds in {"few": pool, "some": pool + [f" Word {k}, x{k % 7} " for k in range(400)], "plain": [f"Key {k}" for k in range(90)]}.items():
    again = pd.Series(pd.Series(kinds, dtype="str").array.take(rng.integers(0, len(kinds), 70_000)), index=np.arange(70_000) * 2, name="t")
    columns[name + " again"] = again
    for how in ("lower", "upper", "title", "capitalize", "swapcase", "casefold", "strip", "lstrip", "rstrip"):
        case(f"{name} again {how}", lambda again=again, how=how: getattr(again.str, how)())
    case(f"{name} again slice", lambda again=again: (again.str[1:3], again.str[0], again.str.slice(-2)))
    case(f"{name} again replace", lambda again=again: (again.str.replace("a", "bb"), again.str.replace(r"(\w)\d", r"\1", regex=True)))
    case(f"{name} again extract", lambda again=again: again.str.extract(r"(\d+)", expand=False))
    case(f"{name} again extract absent", lambda again=again: list(map(str, again.str.extract(r"(\d)|a", expand=False))))
    case(f"{name} again wrong", lambda again=again: again.str.strip(3))
mixed = pd.Series([1, "a", None, "B"] * 100, dtype=object)
case("mixed objects", lambda: mixed.str.lower())


if __name__ == "__main__":
    if sys.argv[1:] == ["patterns"]:
        patterns()
    else:
        sys.exit(main(*(pd.DataFrame(s) for s in columns.values())))
