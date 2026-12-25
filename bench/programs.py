"""The programs with which people learn pandas, on made-up tables of the shape
and size of the real ones."""
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from harness import main, program

FOLDER = Path(tempfile.mkdtemp())


def names(r, count, length=6):
    letters = r.integers(97, 123, (count, length)).astype(np.uint8)
    return np.array([bytes(row).decode().title() for row in letters], dtype=object)


def passengers(n=891):
    r = np.random.default_rng(0)
    man = r.random(n) < 0.65
    title = np.where(man, r.choice(["Mr", "Master", "Dr"], n, p=[0.9, 0.08, 0.02]), r.choice(["Mrs", "Miss"], n))
    table = pd.DataFrame({
        "PassengerId": np.arange(1, n + 1),
        "Survived": (r.random(n) < np.where(man, 0.19, 0.74)).astype(int),
        "Pclass": r.choice([1, 2, 3], n, p=[0.24, 0.21, 0.55]),
        "Name": [f"{a}, {t}. {b}" for a, t, b in zip(names(r, n), title, names(r, n))],
        "Sex": np.where(man, "male", "female"),
        "Age": np.where(r.random(n) < 0.2, np.nan, r.normal(30, 14, n).clip(0.4, 80).round(1)),
        "SibSp": r.poisson(0.5, n),
        "Parch": r.poisson(0.4, n),
        "Fare": r.lognormal(3, 1, n).round(4),
        "Cabin": np.where(r.random(n) < 0.77, None, r.choice(list("ABCDEF"), n)),
        "Embarked": r.choice(["S", "C", "Q"], n, p=[0.72, 0.19, 0.09]),
    })
    path = FOLDER / f"titanic{n}.csv"
    table.to_csv(path, index=False)
    return (path,)


@program(passengers)
def titanic(path):
    t = pd.read_csv(path)
    missing = t.isna().sum()
    t["Age"] = t["Age"].fillna(t["Age"].median())
    t["Title"] = t["Name"].str.extract(r",\s*([^.]+)\.", expand=False)
    t["Family"] = t["SibSp"] + t["Parch"] + 1
    t["AgeBand"] = pd.cut(t["Age"], [0, 12, 18, 35, 60, 90], labels=["child", "teen", "young", "middle", "old"])
    return {
        "missing": missing,
        "described": t.describe(),
        "by sex": t.groupby("Sex")["Survived"].mean(),
        "by class": t.pivot_table("Survived", "Sex", "Pclass"),
        "by age": t.groupby("AgeBand", observed=True)["Survived"].agg(["mean", "size"]),
        "titles": t["Title"].value_counts().sort_index(),
        "table": pd.crosstab(t["Title"], t["Sex"]),
        "dummies": pd.get_dummies(t[["Pclass", "Sex", "Embarked"]], columns=["Pclass", "Sex", "Embarked"]),
    }


@program(lambda: passengers(200_000))
def titanic_large(path):
    return titanic(path)


def films():
    r = np.random.default_rng(1)
    users = pd.DataFrame({"user": np.arange(6040), "gender": r.choice(["F", "M"], 6040, p=[0.28, 0.72]), "age": r.choice([1, 18, 25, 35, 45, 50, 56], 6040)})
    movies = pd.DataFrame({"movie": np.arange(3883), "title": np.char.add(names(r, 3883, 12).astype(str), " (1999)").astype(object), "genre": r.choice(["Drama", "Comedy", "Action", "Horror"], 3883)})
    n = 1_000_209
    ratings = pd.DataFrame({"user": r.integers(0, 6040, n), "movie": (3883 * r.random(n) ** 2).astype(int), "rating": r.integers(1, 6, n), "time": r.integers(956703932, 1046454590, n)})
    return users, movies, ratings


@program(films)
def movielens(users, movies, ratings):
    data = pd.merge(pd.merge(ratings, users), movies)
    means = data.pivot_table("rating", index="title", columns="gender", aggfunc="mean")
    counts = data.groupby("title").size()
    active = counts.index[counts >= 250]
    means = means.loc[active]
    means["diff"] = means["M"] - means["F"]
    spread = data.groupby("title")["rating"].std().loc[active]
    return {"women": means.sort_values(["F", "M"], ascending=False).head(20), "divided": means.sort_values(["diff", "F"]).head(20), "spread": spread.sort_index(), "ages": data.groupby(["age", "gender"])["rating"].mean()}


def births():
    r = np.random.default_rng(2)
    people, parts = names(r, 30_000), []
    for year in range(1880, 2011):
        n = 2_000 + 230 * (year - 1880)
        who = r.choice(30_000, min(n, 30_000), replace=False)
        parts.append(pd.DataFrame({"name": people[who], "sex": np.where(who % 2, "F", "M"), "births": (5 / r.random(len(who)) ** 1.2).astype(int), "year": year}))
    return (pd.concat(parts, ignore_index=True),)


@program(births)
def baby_names(table):
    total = table.pivot_table("births", index="year", columns="sex", aggfunc="sum")
    t = table.assign(prop=table["births"] / table.groupby(["year", "sex"])["births"].transform("sum"))
    top = t.sort_values(["year", "sex", "births", "name"], ascending=[True, True, False, True]).groupby(["year", "sex"]).head(1000)
    share = top.groupby(["year", "sex"])["prop"].sum().unstack()
    last = t[t["year"] == 2010].copy()
    last["letter"] = last["name"].str[-1]
    chosen = top[top["name"].isin(table["name"].iloc[:20])]
    return {"total": total, "share": share, "letters": last.pivot_table("births", index="letter", columns="sex", aggfunc="sum"), "chosen": chosen.pivot_table("births", index="year", columns="name", aggfunc="sum"), "names": t.groupby("year")["name"].nunique()}


def flights_2013():
    r, n = np.random.default_rng(3), 336_776
    carriers = np.array(["UA", "AA", "B6", "DL", "EV", "MQ", "US", "9E", "WN", "VX", "FL", "AS", "F9", "YV", "HA", "OO"], dtype=object)
    airports = np.array([a.upper() for a in names(r, 105, 3)], dtype=object)
    late = r.exponential(20, n).round() - 8
    late[r.random(n) < 0.025] = np.nan
    table = pd.DataFrame({
        "date": np.datetime64("2013-01-01") + np.sort(r.integers(0, 365, n)).astype("timedelta64[D]"),
        "hour": r.integers(5, 24, n), "carrier": carriers[(16 * r.random(n) ** 2).astype(int)],
        "origin": r.choice(["EWR", "JFK", "LGA"], n), "dest": airports[(105 * r.random(n) ** 1.5).astype(int)],
        "distance": r.integers(17, 4983, n), "dep_delay": late, "arr_delay": late + r.normal(-5, 15, n).round(),
    })
    table["date"] = table["date"].dt.strftime("%Y-%m-%d")
    path = FOLDER / "flights.csv"
    table.to_csv(path, index=False)
    return path, pd.DataFrame({"carrier": carriers, "airline": [f"{c} Airlines" for c in carriers]})


@program(flights_2013)
def flights(path, airlines):
    t = pd.read_csv(path)
    t["date"] = pd.to_datetime(t["date"])
    t = t.dropna(subset=["dep_delay", "arr_delay"])
    t["gain"] = t["dep_delay"] - t["arr_delay"]
    by_line = t.groupby("carrier")[["dep_delay", "arr_delay", "gain"]].mean().reset_index().merge(airlines, on="carrier").sort_values("arr_delay")
    far = t[(t["distance"] > 1000) & (t["origin"] == "JFK")]
    return {
        "lines": by_line,
        "hours": t.groupby("hour")["dep_delay"].agg(["mean", "median", "count"]),
        "days": t.groupby(t["date"].dt.dayofweek)["arr_delay"].mean(),
        "months": t.groupby([t["date"].dt.month, "origin"]).size().unstack(),
        "routes": t.groupby(["origin", "dest"]).size().sort_values(ascending=False, kind="stable").head(20),
        "far": far.sort_values(["arr_delay", "date", "dep_delay", "distance", "hour", "dest", "carrier"], ascending=False).head(10).reset_index(drop=True),
        "corr": t[["distance", "dep_delay", "arr_delay", "gain"]].corr(),
    }


def prices():
    r = np.random.default_rng(4)
    days = pd.bdate_range("2010-01-01", periods=2_520)
    return (pd.DataFrame(100 * np.exp(np.cumsum(r.normal(3e-4, 0.015, (2_520, 5)), axis=0)), index=days, columns=["AAPL", "GOOG", "MSFT", "AMZN", "IBM"]),)


@program(prices)
def stocks(price):
    change = price.pct_change()
    short, long = price.rolling(20).mean(), price.rolling(100).mean()
    held = (short > long).astype(float).shift(1)
    return {"bands": (short + 2 * price.rolling(20).std()), "grown": (1 + change * held).cumprod(), "months": price.resample("ME").last(), "years": change.groupby(price.index.year).std(), "corr": change.corr(), "smooth": price.ewm(span=20).mean(), "drop": price / price.cummax() - 1}


def orders():
    r, n = np.random.default_rng(5), 541_909
    stock = np.array([f"{k}" for k in r.integers(10_000, 99_999, 4_070)], dtype=object)
    customer = (4_372 * r.random(n) ** 2).astype(float) + 12_346
    customer = np.floor(customer)
    customer[r.random(n) < 0.25] = np.nan
    return (pd.DataFrame({
        "invoice": np.sort(r.integers(536_365, 581_587, n)), "stock": stock[(4_070 * r.random(n) ** 2).astype(int)],
        "quantity": r.integers(-5, 40, n), "date": np.datetime64("2010-12-01", "s") + np.sort(r.integers(0, 32_000_000, n)).astype("timedelta64[s]"),
        "price": r.lognormal(0.8, 1, n).round(2), "customer": customer, "country": r.choice(["United Kingdom", "Germany", "France", "Spain"], n, p=[0.9, 0.04, 0.04, 0.02]),
    }),)


@program(orders)
def online_retail(table):
    t = table.dropna(subset=["customer"]).drop_duplicates()
    t = t[(t["quantity"] > 0) & (t["price"] > 0)].copy()
    t["revenue"] = t["quantity"] * t["price"]
    end = t["date"].max()
    who = t.groupby("customer").agg(last=("date", "max"), orders=("invoice", "nunique"), spent=("revenue", "sum"))
    who["days"] = (end - who["last"]).dt.days
    who["group"] = pd.qcut(who["spent"], 4, labels=False)
    return {"who": who, "groups": who.groupby("group")[["days", "orders", "spent"]].mean(), "months": t.groupby(t["date"].dt.to_period("M"))["revenue"].sum(), "goods": t.groupby("stock")["revenue"].sum().nlargest(10), "lands": t.groupby("country")["customer"].nunique()}


if __name__ == "__main__":
    main("turbopan")
