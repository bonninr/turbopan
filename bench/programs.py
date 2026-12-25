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


def shop(orders=150_000):
    """The tables of TPC-H at a tenth of their size, as far as the queries need them."""
    r = np.random.default_rng(20)
    day = lambda low, high, n: np.datetime64("1992-01-01", "s") + r.integers(low, high, n).astype("timedelta64[D]")
    n = 4 * orders
    order = np.sort(r.integers(0, orders, n))
    placed = day(0, 2_406, orders)
    ship = placed[order] + r.integers(1, 122, n).astype("timedelta64[D]")
    lines = pd.DataFrame({
        "orderkey": order, "partkey": r.integers(0, 20_000, n), "suppkey": r.integers(0, 1_000, n), "quantity": r.integers(1, 51, n).astype(float),
        "price": r.uniform(900, 105_000, n).round(2), "discount": r.integers(0, 11, n) / 100, "tax": r.integers(0, 9, n) / 100,
        "flag": r.choice(["A", "N", "R"], n), "status": r.choice(["O", "F"], n), "ship": ship, "commit": placed[order] + r.integers(30, 91, n).astype("timedelta64[D]"),
        "receipt": ship + r.integers(1, 31, n).astype("timedelta64[D]"), "mode": r.choice(["AIR", "MAIL", "SHIP", "RAIL", "TRUCK", "FOB", "REG AIR"], n),
    })
    order_table = pd.DataFrame({"orderkey": np.arange(orders), "custkey": r.integers(0, 15_000, orders), "date": placed, "priority": r.choice(["1-URGENT", "2-HIGH", "3-MEDIUM", "4-NOT SPECIFIED", "5-LOW"], orders), "total": r.uniform(900, 500_000, orders).round(2)})
    customers = pd.DataFrame({"custkey": np.arange(15_000), "name": [f"Customer#{k:09d}" for k in range(15_000)], "nationkey": r.integers(0, 25, 15_000), "segment": r.choice(["BUILDING", "AUTOMOBILE", "MACHINERY", "HOUSEHOLD", "FURNITURE"], 15_000), "balance": r.uniform(-999, 9_999, 15_000).round(2)})
    parts = pd.DataFrame({"partkey": np.arange(20_000), "type": r.choice(["PROMO BRUSHED TIN", "STANDARD POLISHED BRASS", "ECONOMY ANODIZED STEEL", "PROMO PLATED COPPER"], 20_000), "size": r.integers(1, 51, 20_000)})
    suppliers = pd.DataFrame({"suppkey": np.arange(1_000), "nationkey": r.integers(0, 25, 1_000)})
    nations = pd.DataFrame({"nationkey": np.arange(25), "nation": [f"NATION {k}" for k in range(25)], "regionkey": np.arange(25) % 5})
    regions = pd.DataFrame({"regionkey": np.arange(5), "region": ["AFRICA", "AMERICA", "ASIA", "EUROPE", "MIDDLE EAST"]})
    return lines, order_table, customers, parts, suppliers, nations, regions


@program(shop)
def shop_totals(lines, orders, customers, parts, suppliers, nations, regions):
    """TPC-H 1 and 6: one table, filtered and summed up."""
    t = lines[lines["ship"] <= pd.Timestamp("1998-09-02")].copy()
    t["reduced"] = t["price"] * (1 - t["discount"])
    t["charge"] = t["reduced"] * (1 + t["tax"])
    one = t.groupby(["flag", "status"]).agg(quantity=("quantity", "sum"), price=("price", "sum"), reduced=("reduced", "sum"), charge=("charge", "sum"), mean=("quantity", "mean"), discount=("discount", "mean"), orders=("orderkey", "count")).reset_index()
    six = lines[(lines["ship"] >= "1994-01-01") & (lines["ship"] < "1995-01-01") & lines["discount"].between(0.05, 0.07) & (lines["quantity"] < 24)]
    return {"one": one, "six": pd.Series([(six["price"] * six["discount"]).sum()])}


@program(shop)
def shop_joins(lines, orders, customers, parts, suppliers, nations, regions):
    """TPC-H 3, 5 and 10: several tables put together."""
    day = pd.Timestamp("1995-03-15")
    t = customers[customers["segment"] == "BUILDING"].merge(orders[orders["date"] < day], on="custkey").merge(lines[lines["ship"] > day], on="orderkey")
    t["revenue"] = t["price"] * (1 - t["discount"])
    three = t.groupby(["orderkey", "date"], as_index=False)["revenue"].sum().sort_values(["revenue", "date"], ascending=[False, True]).head(10)
    t = regions[regions["region"] == "ASIA"].merge(nations, on="regionkey").merge(customers, on="nationkey").merge(orders[(orders["date"] >= "1994-01-01") & (orders["date"] < "1995-01-01")], on="custkey").merge(lines, on="orderkey").merge(suppliers, on=["suppkey", "nationkey"])
    five = t.assign(revenue=t["price"] * (1 - t["discount"])).groupby("nation")["revenue"].sum().sort_values(ascending=False)
    t = customers.merge(orders[(orders["date"] >= "1993-10-01") & (orders["date"] < "1994-01-01")], on="custkey").merge(lines[lines["flag"] == "R"], on="orderkey").merge(nations, on="nationkey")
    t["revenue"] = t["price"] * (1 - t["discount"])
    ten = t.groupby(["custkey", "name", "balance", "nation"])["revenue"].sum().reset_index().sort_values("revenue", ascending=False).head(20)
    return {"three": three.reset_index(drop=True), "five": five, "ten": ten.reset_index(drop=True)}


@program(shop)
def shop_service(lines, orders, customers, parts, suppliers, nations, regions):
    """TPC-H 4, 12, 14 and 18: late parcels, promotions, large orders."""
    late = lines[lines["commit"] < lines["receipt"]]
    t = orders[(orders["date"] >= "1993-07-01") & (orders["date"] < "1993-10-01") & orders["orderkey"].isin(late["orderkey"])]
    four = t.groupby("priority").size()
    t = lines[lines["mode"].isin(["MAIL", "SHIP"]) & (lines["commit"] < lines["receipt"]) & (lines["ship"] < lines["commit"]) & (lines["receipt"] >= "1994-01-01") & (lines["receipt"] < "1995-01-01")].merge(orders, on="orderkey")
    t["high"] = t["priority"].isin(["1-URGENT", "2-HIGH"]).astype(int)
    twelve = t.groupby("mode")["high"].agg(["sum", "count"])
    t = lines[(lines["ship"] >= "1995-09-01") & (lines["ship"] < "1995-10-01")].merge(parts, on="partkey")
    revenue = t["price"] * (1 - t["discount"])
    fourteen = 100 * revenue[t["type"].str.startswith("PROMO")].sum() / revenue.sum()
    size = lines.groupby("orderkey")["quantity"].sum()
    t = orders[orders["orderkey"].isin(size.index[size > 250])].merge(customers, on="custkey").merge(lines, on="orderkey")
    eighteen = t.groupby(["name", "custkey", "orderkey", "date", "total"])["quantity"].sum().reset_index().sort_values(["total", "date"], ascending=[False, True]).head(100)
    return {"four": four, "twelve": twelve, "fourteen": pd.Series([fourteen]), "eighteen": eighteen.reset_index(drop=True)}


def groups(n=1_000_000, k=100):
    r = np.random.default_rng(21)
    low, high = np.array([f"id{i:03d}" for i in range(1, k + 1)], dtype=object), np.array([f"id{i:010d}" for i in range(1, n // k + 1)], dtype=object)
    return pd.DataFrame({"id1": low[r.integers(0, k, n)], "id2": low[r.integers(0, k, n)], "id3": high[r.integers(0, n // k, n)], "id4": r.integers(1, k + 1, n), "id5": r.integers(1, k + 1, n), "id6": r.integers(1, n // k + 1, n), "v1": r.integers(1, 6, n), "v2": r.integers(1, 16, n), "v3": r.uniform(0, 100, n).round(6)}),


@program(groups)
def ten_groupings(x):
    """The group questions of the h2o benchmark."""
    return [
        x.groupby("id1", as_index=False, sort=False, observed=True).agg({"v1": "sum"}),
        x.groupby(["id1", "id2"], as_index=False, sort=False, observed=True).agg({"v1": "sum"}),
        x.groupby("id3", as_index=False, sort=False, observed=True).agg({"v1": "sum", "v3": "mean"}),
        x.groupby("id4", as_index=False, sort=False, observed=True).agg({"v1": "mean", "v2": "mean", "v3": "mean"}),
        x.groupby("id6", as_index=False, sort=False, observed=True).agg({"v1": "sum", "v2": "sum", "v3": "sum"}),
        x.groupby(["id4", "id5"], as_index=False, sort=False, observed=True).agg({"v3": ["median", "std"]}),
        x.groupby("id3", as_index=False, sort=False, observed=True).agg({"v1": "max", "v2": "min"}).assign(range=lambda t: t["v1"] - t["v2"]),
        x[["id6", "v3"]].sort_values("v3", ascending=False, kind="stable").groupby("id6", as_index=False, sort=False, observed=True).head(2).reset_index(drop=True),
        x[["id1", "id2", "id3", "id4", "id5", "id6", "v1", "v3"]].groupby(["id1", "id2", "id3", "id4", "id5", "id6"], as_index=False, sort=False, observed=True).agg({"v3": "sum", "v1": "size"}),
    ]


@program(lambda: (*groups(500_000), pd.DataFrame({"id4": np.arange(1, 91), "w4": np.random.default_rng(22).random(90)}), pd.DataFrame({"id6": np.random.default_rng(23).permutation(5_000)[:4_500] + 1, "w6": np.random.default_rng(24).random(4_500)}), pd.DataFrame({"id3": [f"id{i:010d}" for i in range(1, 4_501)], "w3": np.random.default_rng(25).random(4_500)})))
def five_joins(x, small, medium, texts):
    """The join questions of the h2o benchmark."""
    return [x.merge(small, on="id4"), x.merge(medium, on="id6"), x.merge(medium, how="left", on="id6"), x.merge(texts, on="id3"), x.merge(x[["id1", "id2", "id6", "v3"]].iloc[:100_000], on=["id1", "id2", "id6"], suffixes=("", "_right"))]


def stations(n=2_000_000):
    r = np.random.default_rng(26)
    name = np.sort(names(r, 413, 9))
    mean = r.uniform(-10, 30, 413)
    which = r.integers(0, 413, n)
    path = FOLDER / "stations.txt"
    with open(path, "w", newline="\n") as file:
        file.writelines(f"{name[k]};{v:.1f}\n" for k, v in zip(which, mean[which] + r.normal(0, 10, n)))
    return path,


@program(stations)
def billion_rows(path):
    """The weather stations of the billion row challenge, two million of them."""
    t = pd.read_csv(path, sep=";", header=None, names=["station", "measure"])
    return t.groupby("station")["measure"].agg(["min", "mean", "max"]).round(1).sort_index()


def trips(n=500_000):
    r = np.random.default_rng(27)
    start = np.datetime64("2016-01-01", "s") + np.sort(r.integers(0, 182 * 86_400, n)).astype("timedelta64[s]")
    seconds = r.lognormal(6.5, 0.7, n).astype(int) + 1
    return pd.DataFrame({
        "id": np.arange(n), "vendor": r.integers(1, 3, n), "pickup": pd.Series(start).dt.strftime("%Y-%m-%d %H:%M:%S"), "dropoff": pd.Series(start + seconds.astype("timedelta64[s]")).dt.strftime("%Y-%m-%d %H:%M:%S"), "passengers": r.integers(0, 7, n),
        "lon1": r.normal(-73.97, 0.03, n), "lat1": r.normal(40.75, 0.03, n), "lon2": r.normal(-73.97, 0.03, n), "lat2": r.normal(40.75, 0.03, n), "flag": r.choice(["N", "Y"], n, p=[0.99, 0.01]),
    }),


@program(trips)
def taxi(t):
    """Trips of New York: times, distances, speeds, the city by hour."""
    t = t.copy()
    t["pickup"], t["dropoff"] = pd.to_datetime(t["pickup"]), pd.to_datetime(t["dropoff"])
    t["seconds"] = (t["dropoff"] - t["pickup"]).dt.total_seconds()
    t = t[(t["seconds"] > 60) & (t["seconds"] < 7_200) & (t["passengers"] > 0)]
    a, b, c, d = (np.radians(t[k]) for k in ("lat1", "lat2", "lon1", "lon2"))
    t["km"] = 2 * 6371 * np.arcsin(np.sqrt(np.sin((b - a) / 2) ** 2 + np.cos(a) * np.cos(b) * np.sin((d - c) / 2) ** 2))
    t["speed"] = t["km"] / (t["seconds"] / 3600)
    t["hour"], t["day"], t["month"] = t["pickup"].dt.hour, t["pickup"].dt.day_name(), t["pickup"].dt.month
    t["long"] = t["seconds"] > t["seconds"].quantile(0.9)
    return {"hours": t.groupby("hour")["speed"].median(), "week": t.pivot_table("seconds", "day", "hour", aggfunc="mean"), "months": t.groupby(["month", "vendor"]).agg({"km": ["mean", "sum"], "seconds": "mean", "id": "count"}), "log": np.log1p(t["seconds"]).describe(), "flags": pd.get_dummies(t["flag"], prefix="flag").sum(), "night": t[t["hour"].isin([22, 23, 0, 1])]["speed"].mean(), "table": t.head(1_000)}


def cases():
    r = np.random.default_rng(28)
    days = pd.date_range("2020-01-22", periods=1_100)
    land = names(r, 200, 8)
    wide = pd.DataFrame(r.poisson(50, (280, 1_100)).cumsum(axis=1), columns=[f"{d.month}/{d.day}/{d.year % 100}" for d in days])
    wide.insert(0, "Province", [None if r.random() < 0.7 else p for p in names(r, 280, 5)])
    wide.insert(1, "Country", land[np.r_[np.arange(200), r.integers(0, 200, 80)]])
    wide.insert(2, "Lat", r.uniform(-60, 70, 280))
    wide.insert(3, "Long", r.uniform(-180, 180, 280))
    return wide, pd.DataFrame({"Country": land, "people": r.integers(10**5, 10**9, 200), "continent": r.choice(["Asia", "Europe", "Africa", "Americas"], 200)})


@program(cases)
def pandemic(wide, land):
    """Cases by day: from wide to long, new ones, weekly means, by continent."""
    t = wide.melt(id_vars=["Province", "Country", "Lat", "Long"], var_name="date", value_name="cases")
    t["date"] = pd.to_datetime(t["date"], format="%m/%d/%y")
    t = t.groupby(["Country", "date"], as_index=False)["cases"].sum()
    t["new"] = t.groupby("Country")["cases"].diff().fillna(0).clip(lower=0)
    t["week"] = t.groupby("Country")["new"].transform(lambda s: s.rolling(7).mean())
    t = t.merge(land, on="Country")
    t["rate"] = t["new"] / t["people"] * 1e6
    last = t[t["date"] == t["date"].max()].nlargest(10, "cases")
    worst = t.loc[t.groupby("Country")["new"].idxmax(), ["Country", "date", "new"]]
    return {"last": last, "worst": worst, "lands": t.groupby(["continent", pd.Grouper(key="date", freq="MS")])["new"].sum().unstack(0), "growth": t.pivot(index="date", columns="Country", values="cases").iloc[:, :20].pct_change(7), "rate": t.groupby("continent")["rate"].describe()}


def homes(n=1_460):
    r = np.random.default_rng(29)
    numbers = {f"n{k}": np.where(r.random(n) < 0.04 * (k % 4), np.nan, r.lognormal(5, 1, n).round()) for k in range(37)}
    words = {f"c{k}": np.where(r.random(n) < 0.06 * (k % 5), None, r.choice(["TA", "Gd", "Ex", "Fa", "Po"][: 2 + k % 4], n)) for k in range(43)}
    return pd.DataFrame(numbers | words | {"SalePrice": r.lognormal(12, 0.4, n).round()}),


@program(homes)
def house_prices(t):
    """80 columns of 1,460 houses made ready for a model."""
    t = t.copy()
    missing = t.isnull().sum().sort_values(ascending=False, kind="stable")
    share = missing[missing > 0] / len(t)
    t = t.drop(columns=share.index[share > 0.2])
    for name in t.columns:
        if t[name].dtype.kind == "f":
            t[name] = t[name].fillna(t[name].median())
        else:
            t[name] = t[name].fillna(t[name].mode()[0])
    corr = t.select_dtypes("number").corr()["SalePrice"].sort_values(ascending=False)
    skew = t.select_dtypes("number").skew()
    for name in skew.index[skew.abs() > 0.75]:
        t[name] = np.log1p(t[name])
    t["total"] = t["n0"] + t["n1"] + t["n2"]
    t["quality"] = t["c3"].map({"Ex": 5, "Gd": 4, "TA": 3, "Fa": 2, "Po": 1})
    whole = pd.get_dummies(t)
    low, high = whole["total"].quantile([0.01, 0.99])
    return {"missing": missing, "corr": corr, "skew": skew, "whole": whole[whole["total"].between(low, high)], "by": t.groupby("c3")["SalePrice"].agg(["mean", "median", "count"])}


def contracts(n=7_043):
    r = np.random.default_rng(30)
    yes = lambda p: np.where(r.random(n) < p, "Yes", "No")
    months = r.integers(0, 73, n)
    fee = r.uniform(18, 119, n).round(2)
    return pd.DataFrame({"id": names(r, n, 10), "gender": r.choice(["Male", "Female"], n), "senior": r.integers(0, 2, n), "partner": yes(0.5), "months": months, "phone": yes(0.9), "internet": r.choice(["DSL", "Fiber optic", "No"], n), "contract": r.choice(["Month-to-month", "One year", "Two year"], n, p=[0.55, 0.2, 0.25]), "paper": yes(0.6), "fee": fee, "total": np.where(months == 0, " ", (fee * months).round(2).astype(str)), "churn": yes(0.27)}),


@program(contracts)
def leaving_customers(t):
    """Who leaves a telephone company: cleaning, shares, tables."""
    t = t.drop(columns="id")
    t["total"] = pd.to_numeric(t["total"], errors="coerce")
    t = t.dropna()
    t["left"] = t["churn"].map({"Yes": 1, "No": 0})
    for name in ("partner", "phone", "paper"):
        t[name] = t[name].replace({"Yes": 1, "No": 0}).astype(int)
    t["age"] = pd.cut(t["months"], bins=[0, 12, 24, 48, 72], labels=["0-1", "1-2", "2-4", "4-6"])
    shares = {name: t.groupby(name, observed=True)["left"].mean() for name in ("gender", "senior", "partner", "internet", "contract", "age")}
    return {"shares": shares, "table": pd.crosstab(t["contract"], t["churn"], normalize="index"), "corr": t.select_dtypes("number").corr(), "fees": t.groupby("churn")["fee"].describe(), "pivot": t.pivot_table("left", index="contract", columns="internet"), "counts": t["contract"].value_counts(normalize=True), "ready": pd.get_dummies(t.drop(columns=["churn"]), drop_first=True, dtype=int)}


def restaurant(n=244):
    r = np.random.default_rng(31)
    bill = r.lognormal(2.9, 0.45, n).round(2)
    return pd.DataFrame({"total_bill": bill, "tip": (bill * r.normal(0.16, 0.06, n).clip(0.03)).round(2), "sex": r.choice(["Male", "Female"], n), "smoker": r.choice(["Yes", "No"], n), "day": r.choice(["Sun", "Sat", "Thur", "Fri"], n), "time": r.choice(["Dinner", "Lunch"], n), "size": r.integers(1, 7, n)}),


@program(restaurant)
def tips(t):
    """The table of 244 bills that most lessons on groups use."""
    t = t.assign(tip_pct=t["tip"] / t["total_bill"])
    by = t.groupby(["day", "smoker"])
    return {
        "mean": by["tip_pct"].mean(), "agg": by["tip_pct"].agg(["mean", "std", lambda x: x.max() - x.min()]), "named": by.agg({"tip": "max", "size": "sum"}),
        "top": t.groupby("smoker")[t.columns.tolist()].apply(lambda g: g.sort_values("tip_pct", kind="stable")[-5:]),
        "described": t.groupby("smoker")["tip_pct"].describe(), "pivot": t.pivot_table(["tip_pct", "size"], index=["time", "day"], columns="smoker", margins=True),
        "cross": pd.crosstab([t["time"], t["day"]], t["smoker"], margins=True), "cut": t.groupby(pd.cut(t["total_bill"], 4), observed=True)["tip"].mean(),
        "filled": t.groupby("sex")["tip"].transform("mean"), "large": t[t["size"] >= 5].sort_values("total_bill", ascending=False), "corr": t.groupby("day")[["total_bill", "tip"]].corr(),
    }


def shows(n=8_807):
    r = np.random.default_rng(32)
    genre, land, person = ["Dramas", "Comedies", "Action", "Documentaries", "Kids", "Horror", "Romance", "Thrillers"], ["United States", "India", "France", "Japan", "Spain"], names(r, 3_000, 7)
    many = lambda pool, most: [", ".join(pool[i] for i in r.integers(0, len(pool), r.integers(1, most))) for _ in range(n)]
    return pd.DataFrame({"type": r.choice(["Movie", "TV Show"], n, p=[0.7, 0.3]), "title": names(r, n, 12), "director": np.where(r.random(n) < 0.3, None, person[r.integers(0, 3_000, n)]), "cast": many(person, 9), "country": np.where(r.random(n) < 0.1, None, np.array(many(land, 4), dtype=object)), "added": pd.Series(pd.Timestamp("2015-01-01") + pd.to_timedelta(r.integers(0, 2_400, n), unit="D")).dt.strftime("%B %d, %Y"), "year": r.integers(1950, 2022, n), "rating": r.choice(["TV-MA", "PG", "R", "TV-14"], n), "duration": [f"{k} min" for k in r.integers(40, 200, n)], "genres": many(genre, 4), "text": [" ".join(w) for w in person[r.integers(0, 3_000, (n, 12))]]}),


@program(shows)
def films_and_shows(t):
    """A catalogue: lists in cells, dates as text, words in descriptions."""
    t = t.copy()
    t["added"] = pd.to_datetime(t["added"], format="%B %d, %Y")
    t["director"] = t["director"].fillna("Unknown")
    t["minutes"] = t["duration"].str.replace(" min", "", regex=False).astype(int)
    genre = t.assign(genre=t["genres"].str.split(", ")).explode("genre")
    actor = t["cast"].str.split(", ", expand=True).stack()
    land = t["country"].dropna().str.split(", ").explode().str.strip()
    return {"genres": genre["genre"].value_counts().sort_index(), "years": genre.groupby(["year", "genre"]).size().unstack(fill_value=0), "actors": actor.value_counts().sort_index().nlargest(10), "lands": land.value_counts().sort_index(), "months": t.groupby([t["added"].dt.year, t["added"].dt.month_name()]).size().unstack(), "long": t.groupby("rating")["minutes"].agg(["mean", "max"]), "words": t["text"].str.lower().str.contains("an").sum(), "length": t["text"].str.len().describe(), "first": t["title"].str[0].value_counts().sort_index(), "director": t.groupby("director").size().sort_values(ascending=False, kind="stable").head(10)}


def answers(n=60_000):
    r = np.random.default_rng(33)
    language = np.array(["Python", "SQL", "JavaScript", "Java", "C++", "Go", "Rust", "R", "Bash/Shell", "HTML/CSS"], dtype=object)
    known = [";".join(language[r.random(10) < 0.4]) or None for _ in range(n)]
    return pd.DataFrame({"country": r.choice(["USA", "India", "Germany", "Brazil", "Poland"], n), "known": known, "years": r.choice(["Less than 1 year", "More than 50 years", *map(str, range(1, 50))], n), "school": r.choice(["Bachelor\u2019s degree (B.A.)", "Master\u2019s degree (M.A.)", "Less than a Bachelors", None], n), "pay": np.where(r.random(n) < 0.3, np.nan, r.lognormal(11, 0.7, n).round()), "age": r.choice(["18-24 years old", "25-34 years old", "35-44 years old"], n)}),


@program(answers)
def developers(t):
    """A survey: many answers in a cell, words turned into numbers."""
    t = t.dropna(subset=["pay"]).copy()
    t["years"] = t["years"].replace({"Less than 1 year": "0.5", "More than 50 years": "50"}).astype(float)
    t["school"] = t["school"].fillna("none").str.split(" ").str[0]
    each = t.assign(one=t["known"].str.split(";")).explode("one")
    flags = t["known"].str.get_dummies(sep=";")
    kept = t[t["pay"].between(t["pay"].quantile(0.05), t["pay"].quantile(0.95))]
    return {"languages": each["one"].value_counts(normalize=True), "pay": each.groupby("one")["pay"].median().sort_values(ascending=False), "both": flags.T.dot(flags), "lands": kept.groupby(["country", "school"])["pay"].agg(["median", "mean", "count"]), "python": t["known"].str.contains("Python", na=False).groupby(t["country"]).mean(), "years": kept.groupby(pd.cut(kept["years"], range(0, 55, 5)), observed=True)["pay"].mean(), "count": t["known"].str.count(";").value_counts().sort_index()}


def rooms(n=48_895):
    r = np.random.default_rng(34)
    price = r.lognormal(4.7, 0.7, n).round(2)
    return pd.DataFrame({"id": np.arange(n), "name": np.char.add(np.char.add(names(r, n, 6).astype(str), " nice "), names(r, n, 5).astype(str)).astype(object), "host": r.integers(0, 37_000, n), "area": r.choice(["Manhattan", "Brooklyn", "Queens", "Bronx", "Staten Island"], n, p=[0.44, 0.41, 0.12, 0.02, 0.01]), "street": names(r, 221, 8)[r.integers(0, 221, n)], "kind": r.choice(["Entire home/apt", "Private room", "Shared room"], n, p=[0.52, 0.46, 0.02]), "price": [f"${p:,.2f}" for p in price], "nights": r.geometric(0.15, n), "reviews": r.geometric(0.04, n) - 1, "last": np.where(r.random(n) < 0.2, None, pd.Series(pd.Timestamp("2018-01-01") + pd.to_timedelta(r.integers(0, 550, n), unit="D")).dt.strftime("%Y-%m-%d")), "monthly": np.where(r.random(n) < 0.2, np.nan, r.exponential(1.3, n).round(2))}),


@program(rooms)
def rooms_to_let(t):
    """Airbnb in New York: prices as text, streets, hosts, outliers."""
    t = t.copy()
    t["price"] = t["price"].str.replace("$", "", regex=False).str.replace(",", "").astype(float)
    t["last"] = pd.to_datetime(t["last"])
    t["monthly"] = t["monthly"].fillna(0)
    t["name"] = t["name"].str.strip().str.lower()
    q1, q3 = t["price"].quantile(0.25), t["price"].quantile(0.75)
    t = t[(t["price"] >= q1 - 1.5 * (q3 - q1)) & (t["price"] <= q3 + 1.5 * (q3 - q1))]
    host = t.groupby("host").agg(rooms=("id", "count"), mean=("price", "mean")).sort_values(["rooms", "mean"], ascending=False).head(10)
    street = t.groupby(["area", "street"])["price"].agg(["mean", "count"]).query("count > 100").sort_values("mean", ascending=False)
    t["rank"] = t.groupby("street")["price"].rank(ascending=False, method="dense")
    t["against"] = t["price"] / t.groupby(["area", "kind"])["price"].transform("median")
    return {"host": host, "street": street, "kinds": t.pivot_table("price", "area", "kind", aggfunc=["mean", "count"]), "rank": t[t["rank"] <= 3].sort_values(["street", "rank", "id"]), "days": (t["last"].max() - t["last"]).dt.days.describe(), "against": t["against"].describe(), "words": t["name"].str.split().str[-1].value_counts().sort_index().head(20)}


def server_log(n=200_000):
    r = np.random.default_rng(35)
    when = pd.Series(np.datetime64("2024-03-01", "s") + np.sort(r.integers(0, 7 * 86_400, n)).astype("timedelta64[s]")).dt.strftime("%d/%b/%Y:%H:%M:%S +0000")
    page = np.array([f"/{a.lower()}/{b.lower()}" for a, b in zip(names(r, 300, 5), names(r, 300, 7))], dtype=object)
    return pd.Series([f'{a}.{b}.{c}.7 - - [{w}] "{m} {p} HTTP/1.1" {s} {z}' for a, b, c, w, m, p, s, z in zip(r.integers(1, 40, n), r.integers(0, 9, n), r.integers(0, 256, n), when, r.choice(["GET", "POST"], n, p=[0.9, 0.1]), page[(300 * r.random(n) ** 2).astype(int)], r.choice([200, 304, 404, 500], n, p=[0.85, 0.08, 0.05, 0.02]), r.integers(200, 90_000, n))]),


@program(server_log)
def web_server(line):
    """200,000 lines of a web server taken apart and counted."""
    t = line.str.extract(r'^(?P<ip>\S+) \S+ \S+ \[(?P<time>[^\]]+)\] "(?P<method>\S+) (?P<page>\S+) [^"]*" (?P<status>\d+) (?P<size>\d+)$')
    t["time"] = pd.to_datetime(t["time"], format="%d/%b/%Y:%H:%M:%S %z")
    t[["status", "size"]] = t[["status", "size"]].astype(int)
    t["part"] = t["page"].str.split("/").str[1]
    by = t.set_index("time")
    t = t.sort_values(["ip", "time"], kind="stable")
    new = (t["ip"] != t["ip"].shift()) | (t["time"].diff() > pd.Timedelta(minutes=30))
    return {"minutes": by.resample("5min")["size"].agg(["count", "sum"]), "pages": t["page"].value_counts().head(20).sort_index(), "errors": t[t["status"] >= 400].groupby(["status", "page"]).size().sort_values(ascending=False, kind="stable").head(20), "hours": by.groupby([by.index.hour, "status"]).size().unstack(fill_value=0), "users": t["ip"].nunique(), "sessions": new.groupby(t["ip"]).sum().describe(), "parts": t.groupby("part")["size"].sum().nlargest(5)}


def bikes():
    r = np.random.default_rng(36)
    hour = pd.date_range("2011-01-01", periods=17_544, freq="h")
    wave = 100 + 80 * np.sin(np.arange(17_544) / 24 * 2 * np.pi) + np.arange(17_544) / 200
    t = pd.DataFrame({"count": r.poisson(np.maximum(wave, 5)), "temp": 15 + 10 * np.sin(np.arange(17_544) / 8_766 * 2 * np.pi) + r.normal(0, 3, 17_544), "wind": r.gamma(2, 5, 17_544), "weather": r.choice([1, 2, 3], 17_544, p=[0.65, 0.27, 0.08]), "holiday": (r.random(17_544) < 0.03).astype(int)}, index=hour)
    t.loc[r.random(17_544) < 0.02, "temp"] = np.nan
    return t,


@program(bikes)
def bicycles(t):
    """Two years of hours: calendar, lags, rolling windows, resampling."""
    t = t.copy()
    t["temp"] = t["temp"].interpolate()
    t["hour"], t["weekday"], t["month"], t["year"] = t.index.hour, t.index.dayofweek, t.index.month, t.index.year
    t["weekend"] = t["weekday"] >= 5
    for lag in (1, 24, 168):
        t[f"lag{lag}"] = t["count"].shift(lag)
    for window in (24, 168):
        t[f"mean{window}"] = t["count"].rolling(window).mean()
        t[f"spread{window}"] = t["count"].rolling(window).std()
    t["smooth"] = t["count"].ewm(span=12).mean()
    day = t.resample("D").agg({"count": "sum", "temp": "mean", "wind": "max"})
    trend = day["count"].rolling(30, center=True).mean()
    return {"ready": t.dropna(), "grid": t.pivot_table("count", "hour", "weekday"), "day": day, "week": t["count"].resample("W").sum(), "left": day["count"] - trend, "season": (day["count"] - trend).groupby(day.index.dayofweek).mean(), "best": day.nlargest(5, "count"), "corr": t[["count", "temp", "wind"]].corr(), "weather": t.groupby(["year", "weather"])["count"].mean().unstack(), "2012": t.loc["2012-06":"2012-08", "count"].describe(), "quarter": t["count"].resample("QE").mean().pct_change()}


def customers_orders(n=300_000):
    r = np.random.default_rng(37)
    return pd.DataFrame({"user": (40_000 * r.random(n) ** 1.5).astype(int), "date": np.datetime64("2022-01-01", "s") + r.integers(0, 720 * 86_400, n).astype("timedelta64[s]"), "amount": r.lognormal(3, 0.8, n).round(2)}),


@program(customers_orders)
def cohorts(t):
    """Who comes back, by month of the first order; what customers are worth."""
    t = t.copy()
    t["month"] = t["date"].dt.to_period("M")
    t["first"] = t.groupby("user")["date"].transform("min").dt.to_period("M")
    t["age"] = (t["month"].dt.year - t["first"].dt.year) * 12 + t["month"].dt.month - t["first"].dt.month
    table = t.groupby(["first", "age"])["user"].nunique().unstack()
    t = t.sort_values(["user", "date"], kind="stable")
    t["gap"] = t.groupby("user")["date"].diff().dt.days
    t["order"] = t.groupby("user").cumcount() + 1
    t["spent"] = t.groupby("user")["amount"].cumsum()
    who = t.groupby("user").agg(first=("date", "min"), last=("date", "max"), orders=("amount", "size"), worth=("amount", "sum"), gap=("gap", "median"))
    return {"stay": table.div(table[0], axis=0).round(3), "money": t.pivot_table("amount", "first", "age", aggfunc="sum"), "who": who, "second": t[t["order"] == 2]["gap"].describe(), "tenth": who["worth"].nlargest(len(who) // 10).sum() / who["worth"].sum(), "spent": t["spent"].describe()}


def basket(n=150_000):
    r = np.random.default_rng(38)
    goods = names(r, 160, 8)
    return pd.DataFrame({"order": np.sort(r.integers(0, 20_000, n)), "good": goods[(160 * r.random(n) ** 2).astype(int)], "count": r.integers(1, 5, n)}),


@program(basket)
def bought_together(t):
    """Baskets as a table of yes and no, pairs with their support and lift."""
    table = t.groupby(["order", "good"])["count"].sum().unstack(fill_value=0)
    has = (table > 0).astype(int)
    share = has.mean()
    both = has.T.dot(has) / len(has)
    pairs = both.stack().rename_axis(["a", "b"]).reset_index(name="support")
    pairs = pairs[pairs["a"] != pairs["b"]]
    pairs["confidence"] = pairs["support"] / pairs["a"].map(share)
    pairs["lift"] = pairs["confidence"] / pairs["b"].map(share)
    return {"share": share.sort_values(ascending=False, kind="stable").head(20), "pairs": pairs.sort_values(["lift", "a", "b"], ascending=False).head(50).reset_index(drop=True), "size": has.sum(axis=1).value_counts().sort_index()}


def sales():
    r = np.random.default_rng(39)
    days = pd.date_range("2013-01-01", periods=1_000)
    index = pd.MultiIndex.from_product([range(1, 11), range(1, 51), days], names=["store", "item", "date"])
    t = pd.DataFrame({"sales": r.poisson(50, len(index))}, index=index).reset_index()
    return t[["date", "store", "item", "sales"]],


@program(sales)
def demand(t):
    """Features for a forecast: lags and windows within shop and article."""
    t = t.sort_values(["store", "item", "date"]).copy()
    by = t.groupby(["store", "item"])["sales"]
    for lag in (1, 7, 28):
        t[f"lag{lag}"] = by.shift(lag)
    t["mean7"] = by.transform(lambda s: s.shift(1).rolling(7).mean())
    t["std28"] = by.transform(lambda s: s.shift(1).rolling(28).std())
    t["smooth"] = by.transform(lambda s: s.shift(1).ewm(alpha=0.5).mean())
    t["sofar"] = by.cumsum()
    t["change"] = by.pct_change(7)
    t["weekday"], t["month"] = t["date"].dt.dayofweek, t["date"].dt.month
    t["usual"] = t.groupby(["store", "item", "weekday"])["sales"].transform("mean")
    t["rank"] = t.groupby(["date", "store"])["sales"].rank(pct=True)
    return {"ready": t.dropna().reset_index(drop=True), "monthly": t.groupby(["store", pd.Grouper(key="date", freq="ME")])["sales"].sum().unstack(0), "best": t.groupby(["store", "item"])["sales"].sum().groupby(level=0, group_keys=False).nlargest(3)}


def ticks(n=400_000):
    r = np.random.default_rng(40)
    when = lambda n: np.datetime64("2024-01-02T09:30", "us") + np.sort(r.integers(0, 23_400_000_000, n)).astype("timedelta64[us]")
    names_ = np.array(["AAPL", "MSFT", "GOOG", "AMZN", "TSLA"], dtype=object)
    bid = 100 + np.cumsum(r.normal(0, 0.005, n)).round(2)
    return pd.DataFrame({"time": when(n // 4), "ticker": names_[r.integers(0, 5, n // 4)], "price": (100 + np.cumsum(r.normal(0, 0.01, n // 4))).round(2), "size": r.integers(1, 500, n // 4)}), pd.DataFrame({"time": when(n), "ticker": names_[r.integers(0, 5, n)], "bid": bid, "ask": bid + 0.01})


@program(ticks)
def trades_and_quotes(trades, quotes):
    """Each trade with the last quote before it; bars of a minute; signals."""
    t = pd.merge_asof(trades, quotes, on="time", by="ticker", tolerance=pd.Timedelta("1s"))
    t["cost"] = (t["price"] - (t["bid"] + t["ask"]) / 2).abs()
    bars = t.set_index("time").groupby("ticker")["price"].resample("1min").ohlc()
    t["money"] = t["price"] * t["size"]
    by = t.groupby([pd.Grouper(key="time", freq="1min"), "ticker"])
    vwap = (by["money"].sum() / by["size"].sum()).unstack()
    close = bars["close"].unstack(0).ffill()
    change = close.diff()
    gain, loss = change.clip(lower=0).rolling(14).mean(), -change.clip(upper=0).rolling(14).mean()
    macd = close.ewm(span=12, adjust=False).mean() - close.ewm(span=26, adjust=False).mean()
    return {"bars": bars, "vwap": vwap, "rsi": 100 - 100 / (1 + gain / loss), "macd": macd - macd.ewm(span=9, adjust=False).mean(), "cost": t.groupby("ticker")["cost"].mean(), "missing": t["bid"].isna().sum(), "spread": (quotes["ask"] - quotes["bid"]).mean()}


def staff(n=20_000):
    r = np.random.default_rng(41)
    return [{"name": a, "team": t, "pay": float(p), "start": s, "marks": int(m)} for a, t, p, s, m in zip(names(r, n, 8), r.choice(["sales", "IT", "legal"], n), r.normal(5e4, 1e4, n).round(2), pd.Series(pd.Timestamp("2010-01-01") + pd.to_timedelta(r.integers(0, 5_000, n), unit="D")).dt.strftime("%Y-%m-%d"), r.integers(0, 100, n))],


@program(staff)
def row_by_row(records):
    """As beginners write it: records, functions for each row, loops over rows."""
    t = pd.DataFrame(records)
    t["grade"] = t["marks"].apply(lambda m: "A" if m >= 90 else "B" if m >= 70 else "C")
    t["bonus"] = t.apply(lambda row: row["pay"] * 0.1 if row["team"] == "sales" and row["marks"] > 50 else 0.0, axis=1)
    t["year"] = t["start"].apply(lambda s: int(s[:4]))
    total = 0.0
    for _, row in t.head(3_000).iterrows():
        total += row["pay"] + row["bonus"]
    for row in t.itertuples():
        total += row.pay
    t["place"] = t["name"].map(str.upper) + "-" + t["year"].astype(str)
    return {"table": t, "total": pd.Series([total]), "teams": t.groupby("team").apply(lambda g: pd.Series({"mean": g["pay"].mean(), "best": g.loc[g["marks"].idxmax(), "name"]}), include_groups=False), "records": len(t.to_dict("records")), "sorted": t.sort_values("pay", key=lambda s: -s).head(10)}


def dirty(n=100_000):
    r = np.random.default_rng(42)
    who = names(r, 20_000, 7)[r.integers(0, 20_000, n)]
    space = np.array(["", " ", "  "], dtype=object)
    return pd.DataFrame({"Full Name": space[r.integers(0, 3, n)] + who + space[r.integers(0, 3, n)], "E-Mail": np.char.add(np.char.upper(who.astype(str)), "@Example.com").astype(object), "Phone": [f"({a}) {b}-{c}" for a, b, c in zip(r.integers(200, 999, n), r.integers(100, 999, n), r.integers(1_000, 9_999, n))], "Age": np.where(r.random(n) < 0.05, "unknown", r.integers(18, 90, n).astype(str)), "City": r.choice(["new york", "New York", "NYC", "boston", "Boston ", None], n), "Joined": pd.Series(pd.Timestamp("2015-01-01") + pd.to_timedelta(r.integers(0, 3_000, n), unit="D")).dt.strftime("%m/%d/%Y"), "Spent": [f"{v:,.2f} USD" for v in r.lognormal(6, 1.5, n)]}),


@program(dirty)
def cleaning(t):
    """A table as it comes: names, spaces, telephone numbers, doubles."""
    t = t.rename(columns=lambda c: c.strip().lower().replace(" ", "_").replace("-", "_"))
    t["full_name"] = t["full_name"].str.strip().str.title()
    t["e_mail"] = t["e_mail"].str.lower()
    t["phone"] = t["phone"].str.replace(r"\D", "", regex=True)
    t["age"] = pd.to_numeric(t["age"], errors="coerce")
    t["age"] = t["age"].fillna(t["age"].median()).astype(int)
    t["city"] = t["city"].str.strip().str.title().replace({"Nyc": "New York"}).fillna("Unknown").astype("category")
    t["joined"] = pd.to_datetime(t["joined"], format="%m/%d/%Y")
    t["spent"] = t["spent"].str.replace(" USD", "").str.replace(",", "").astype(float)
    t = t.drop_duplicates(subset=["full_name", "city"], keep="last").reset_index(drop=True)
    t["domain"] = t["e_mail"].str.split("@").str[1]
    good = t["phone"].str.match(r"^\d{10}$") & t["e_mail"].str.contains("@", regex=False)
    path = FOLDER / "clean.csv"
    t.to_csv(path, index=False)
    return {"table": t, "good": good.mean(), "cities": t["city"].value_counts().sort_index(), "size": path.stat().st_size, "twice": t.duplicated("full_name").sum()}


def shares():
    r = np.random.default_rng(43)
    minute = pd.date_range("2023-01-02", periods=300_000, freq="min")
    return pd.DataFrame({"close": 100 * np.exp(np.cumsum(r.normal(0, 5e-4, 300_000))), "volume": r.integers(1, 1_000, 300_000)}, index=minute),


@program(shares)
def trading_rules(t):
    """Indicators and a strategy over 300,000 minutes."""
    t = t.copy()
    middle, spread = t["close"].rolling(20).mean(), t["close"].rolling(20).std()
    t["upper"], t["lower"] = middle + 2 * spread, middle - 2 * spread
    t["fast"], t["slow"] = t["close"].ewm(span=12).mean(), t["close"].ewm(span=26).mean()
    t["side"] = np.where(t["fast"] > t["slow"], 1, -1)
    t["change"] = np.log(t["close"] / t["close"].shift())
    t["earned"] = t["side"].shift() * t["change"]
    worth = t["earned"].cumsum().apply(np.exp)
    t["top"], t["low"] = t["close"].rolling("1h").max(), t["close"].rolling("1h").min()
    bars = t["close"].resample("1h").ohlc().join(t["volume"].resample("1h").sum())
    return {"bars": bars, "worth": worth, "drop": (worth / worth.cummax() - 1).min(), "table": t.dropna(), "days": t["earned"].groupby(t.index.date).sum(), "median": t["close"].rolling(60).median(), "beta": t["change"].rolling(1_000).corr(t["volume"].astype(float)), "sharp": t["earned"].mean() / t["earned"].std() * np.sqrt(252 * 1_440)}


def nations_by_year():
    r = np.random.default_rng(44)
    land = names(r, 142, 8)
    t = pd.MultiIndex.from_product([land, range(1952, 2012, 5)], names=["country", "year"]).to_frame(index=False)
    t["continent"] = t["country"].map(dict(zip(land, r.choice(["Africa", "Americas", "Asia", "Europe", "Oceania"], 142))))
    return t.assign(life=r.normal(60, 10, len(t)).round(2), people=r.integers(10**5, 10**9, len(t)), money=r.lognormal(8, 1, len(t)).round(2)),


@program(nations_by_year)
def countries(t):
    """Gapminder: 1,704 rows and every way to turn a table."""
    wide = t.pivot(index="country", columns="year", values="life")
    long = wide.reset_index().melt(id_vars="country", value_name="life").sort_values(["country", "year"])
    deep = t.set_index(["continent", "country", "year"]).sort_index()
    weighted = (t["life"] * t["people"]).groupby([t["continent"], t["year"]]).sum() / t.groupby(["continent", "year"])["people"].sum()
    return {"wide": wide, "long": long.reset_index(drop=True), "gain": (wide[2007] - wide[1952]).sort_values(ascending=False, kind="stable").head(10), "asia": deep.loc["Asia"], "year": deep.xs(2007, level="year"), "stack": deep["life"].unstack("year").stack(), "weighted": weighted.unstack(), "rank": t.assign(rank=t.groupby("year")["money"].rank(ascending=False)).query("year == 2007 and rank <= 10").sort_values("rank"), "growth": t.sort_values(["country", "year"]).groupby("country")["people"].pct_change(), "ends": t.groupby("country").agg(["first", "last"])[["life", "money"]], "level": deep.groupby(level="continent")["money"].describe(), "best": t.loc[t.groupby("continent")["life"].idxmax()]}


def many_files():
    r = np.random.default_rng(45)
    folder = FOLDER / "months"
    folder.mkdir(exist_ok=True)
    for k in range(60):
        pd.DataFrame({"date": pd.date_range(f"{2019 + k // 12}-{k % 12 + 1:02d}-01", periods=2_000, freq="17min"), "region": r.choice(["north", "south", "east", "west"], 2_000), "sold": r.integers(1, 100, 2_000), "price": r.uniform(1, 50, 2_000).round(2)}).to_csv(folder / f"{k:02d}.csv", index=False)
    return folder,


@program(many_files)
def sixty_files(folder):
    """A file for each month: read, put together, reported."""
    t = pd.concat([pd.read_csv(path, parse_dates=["date"]).assign(source=path.stem) for path in sorted(folder.glob("*.csv"))], ignore_index=True)
    t["money"] = t["sold"] * t["price"]
    month = t.groupby([t["date"].dt.to_period("M"), "region"])["money"].sum().unstack()
    return {"month": month, "change": month.pct_change(), "years": t.groupby([t["date"].dt.year, t["date"].dt.quarter])["money"].agg(["sum", "mean"]), "share": month.div(month.sum(axis=1), axis=0), "sofar": month.cumsum(), "best": month.idxmax(), "source": t.groupby("source").size()}


if __name__ == "__main__":
    import more_programs  # noqa: F401

    main("turbopan")
