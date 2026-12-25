"""More of the programs with which people learn and use pandas, on made-up tables
of the shape and size of the real ones."""
import io
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from harness import program

FOLDER = Path(tempfile.mkdtemp())


def pick(r, kinds, n, **how):
    return np.array(kinds, dtype=object)[r.choice(len(kinds), n, **how)]


def loans(n=150_000):
    r = np.random.default_rng(301)
    t = pd.DataFrame({
        "id": np.arange(n),
        "amount": r.integers(10, 400, n) * 100,
        "term": pick(r, [" 36 months", " 60 months"], n, p=[0.7, 0.3]),
        "rate": [f"{x:.2f}%" for x in r.uniform(5, 28, n)],
        "grade": pick(r, list("ABCDEFG"), n),
        "years": pick(r, ["< 1 year", "1 year", "2 years", "5 years", "10+ years", None], n),
        "home": pick(r, ["RENT", "OWN", "MORTGAGE"], n),
        "income": np.where(r.random(n) < 0.03, np.nan, r.lognormal(11, 0.5, n).round()),
        "issued": pd.Timestamp("2015-01-01") + pd.to_timedelta(r.integers(0, 1500, n), unit="D"),
        "status": pick(r, ["Fully Paid", "Charged Off", "Current", "Late (31-120 days)"], n, p=[0.6, 0.12, 0.25, 0.03]),
    })
    path = FOLDER / "loans.csv"
    t.to_csv(path, index=False)
    return (path,)


@program(loans)
def bank_loans(path):
    """Who does not pay back: text to numbers, bands, shares, quantiles."""
    t = pd.read_csv(path, parse_dates=["issued"])
    t["months"] = t["term"].str.strip().str.split(" ").str[0].astype(int)
    t["rate"] = t["rate"].str.rstrip("%").astype(float)
    t["years"] = t["years"].str.extract(r"(\d+)", expand=False).fillna(0).astype(int)
    t = t[t["status"] != "Current"].copy()
    t["bad"] = t["status"].isin(["Charged Off", "Late (31-120 days)"]).astype(int)
    t["income"] = t.groupby("grade")["income"].transform(lambda x: x.fillna(x.median()))
    t["load"] = t["amount"] / t["income"]
    t["band"] = pd.qcut(t["income"], 5, labels=False)
    low, high = t["load"].quantile([0.01, 0.99])
    t["load"] = t["load"].clip(low, high)
    return {
        "grade": t.groupby("grade").agg(n=("id", "count"), bad=("bad", "mean"), rate=("rate", "median"), money=("amount", "sum")),
        "band": t.pivot_table(index="band", columns="home", values="bad", aggfunc="mean"),
        "year": t.groupby(t["issued"].dt.to_period("Q").astype(str))["amount"].agg(["sum", "size"]),
        "corr": t[["amount", "rate", "income", "months", "years", "load", "bad"]].corr(),
        "status": t["status"].value_counts(normalize=True),
    }


def staff(n=60_000):
    r = np.random.default_rng(302)
    return (pd.DataFrame({
        "id": np.arange(n),
        "boss": np.where(np.arange(n) < 40, -1, r.integers(0, 2_000, n)),
        "team": pick(r, ["Sales", "IT", "HR", "Legal", "Research", "Support"], n),
        "pay": r.lognormal(10.8, 0.35, n).round(-2),
        "start": pd.Timestamp("2005-01-01") + pd.to_timedelta(r.integers(0, 7_000, n), unit="D"),
        "sex": pick(r, ["F", "M"], n),
        "score": r.integers(1, 6, n).astype(float),
    }),)


@program(staff)
def company(t):
    """Questions of job interviews: the best three, above the boss, gaps, ranks."""
    t = t.copy()
    t["place"] = t.groupby("team")["pay"].rank(method="dense", ascending=False)
    best = t[t["place"] <= 3].sort_values(["team", "place", "id"])
    with_boss = t.merge(t[["id", "pay"]], left_on="boss", right_on="id", how="left", suffixes=("", "_boss"))
    above = with_boss[with_boss["pay"] > with_boss["pay_boss"]]
    t["share"] = t["pay"] / t.groupby("team")["pay"].transform("sum")
    t["over"] = t["pay"] - t.groupby(["team", "sex"])["pay"].transform("mean")
    second = t.groupby("team")["pay"].nlargest(2).groupby(level=0).last()
    newest = t.loc[t.groupby("team")["start"].idxmax(), ["team", "id", "start"]]
    t = t.sort_values(["team", "start", "id"])
    t["wait"] = t.groupby("team")["start"].diff().dt.days
    t["sofar"] = t.groupby("team")["pay"].cumsum()
    return best, above[["id", "pay", "pay_boss"]], second, newest, t.groupby("team")["wait"].agg(["mean", "max"]), t[["id", "share", "over", "sofar"]], t.groupby(["team", "sex"])["pay"].median().unstack()


def match_results(n=48_000):
    r = np.random.default_rng(303)
    teams = np.array([f"Team {k:03d}" for k in range(300)], dtype=object)
    home = r.integers(0, 300, n)
    return (pd.DataFrame({"date": np.sort(np.datetime64("1950-01-01") + r.integers(0, 26_000, n)), "home": teams[home], "away": teams[(home + r.integers(1, 300, n)) % 300], "goals": r.poisson(1.6, n), "against": r.poisson(1.1, n), "cup": pick(r, ["Friendly", "World Cup", "League", "Qualifier"], n), "neutral": r.random(n) < 0.25}),)


@program(match_results)
def football(t):
    """All matches as results of teams: points, tables, streaks, form."""
    a = t.rename(columns={"home": "team", "away": "other", "goals": "scored", "against": "let"})
    b = t.rename(columns={"away": "team", "home": "other", "against": "scored", "goals": "let"})
    long = pd.concat([a.assign(at="home"), b.assign(at="away")], ignore_index=True).sort_values(["team", "date"], kind="stable")
    long["result"] = np.select([long["scored"] > long["let"], long["scored"] == long["let"]], ["win", "draw"], "loss")
    long["points"] = long["result"].map({"win": 3, "draw": 1, "loss": 0})
    table = long.groupby("team").agg(played=("points", "size"), points=("points", "sum"), scored=("scored", "sum"), let=("let", "sum"))
    table["difference"] = table["scored"] - table["let"]
    table = table.sort_values(["points", "difference", "scored"], ascending=False)
    form = long.groupby("team")["points"].rolling(5).mean().reset_index(level=0, drop=True)
    won = long["result"].eq("win")
    streak = won.groupby([long["team"], (~won).groupby(long["team"]).cumsum()]).sum().groupby(level=0).max()
    decade = long.groupby([long["date"].dt.year // 10 * 10, "result"]).size().unstack(fill_value=0)
    return table, form, streak, decade, pd.crosstab(long["at"], long["result"], normalize="index"), t.groupby("cup")[["goals", "against"]].mean()


def athletes(n=270_000):
    r = np.random.default_rng(304)
    games = np.arange(1896, 2020, 4)
    return (pd.DataFrame({"name": r.integers(0, 130_000, n), "sex": pick(r, ["M", "F"], n, p=[0.7, 0.3]), "age": np.where(r.random(n) < 0.03, np.nan, r.normal(25, 5, n).round()), "height": np.where(r.random(n) < 0.2, np.nan, r.normal(175, 10, n).round()), "noc": pick(r, [f"N{k:02d}" for k in range(200)], n), "year": games[r.integers(0, len(games), n)], "sport": pick(r, [f"Sport{k}" for k in range(60)], n), "medal": pick(r, ["Gold", "Silver", "Bronze", None], n, p=[0.05, 0.05, 0.05, 0.85])}), pd.DataFrame({"noc": [f"N{k:02d}" for k in range(200)], "region": [f"Region {k % 150}" for k in range(200)]}))


@program(athletes)
def olympics(t, regions):
    """Medals by country and year, ages, first women, doubles dropped."""
    t = t.merge(regions, on="noc", how="left").drop_duplicates()
    won = t.dropna(subset=["medal"])
    table = won.groupby(["region", "medal"]).size().unstack(fill_value=0)
    table["total"] = table.sum(axis=1)
    by_year = won.pivot_table(index="year", columns="sex", values="name", aggfunc="count", fill_value=0)
    most = won["name"].value_counts().head(10)
    t["height"] = t["height"].fillna(t.groupby(["sport", "sex"])["height"].transform("mean"))
    ages = t.groupby(["sport", "sex"])["age"].agg(["mean", "std", "min", "max"])
    return table.sort_values(["Gold", "Silver", "Bronze"], ascending=False).head(20), by_year, most.sort_index(), ages, t.groupby("year")["name"].nunique(), t[t["sex"] == "F"].groupby("sport")["year"].min(), pd.get_dummies(won["medal"]).groupby(won["region"]).sum(), t["height"].describe()


def bakery(n=90_000):
    r = np.random.default_rng(305)
    stores = pd.DataFrame({"store": np.arange(1, 46), "type": pick(r, list("ABC"), 45), "size": r.integers(30, 220, 45) * 1000})
    weeks = pd.date_range("2010-02-05", periods=143, freq="W-FRI")
    sales = pd.MultiIndex.from_product([np.arange(1, 46), np.arange(1, 71), weeks], names=["store", "dept", "date"]).to_frame(index=False)
    sales["sales"] = r.gamma(2, 8_000, len(sales)).round(2)
    extra = pd.MultiIndex.from_product([np.arange(1, 46), weeks], names=["store", "date"]).to_frame(index=False)
    extra["temp"], extra["fuel"] = r.normal(60, 18, len(extra)).round(1), r.normal(3.3, 0.4, len(extra)).round(3)
    extra["holiday"] = extra["date"].isin(weeks[::17])
    return sales, stores, extra


@program(bakery)
def store_sales(sales, stores, extra):
    """Weekly sales of 45 stores: joins, holidays, last year, shares."""
    t = sales.merge(stores, on="store").merge(extra, on=["store", "date"], how="left")
    t["year"], t["week"] = t["date"].dt.year, t["date"].dt.isocalendar().week.astype(int)
    t = t.sort_values(["store", "dept", "date"])
    t["last"] = t.groupby(["store", "dept"])["sales"].shift(52)
    t["growth"] = t["sales"] / t["last"] - 1
    t["mean4"] = t.groupby(["store", "dept"])["sales"].transform(lambda x: x.rolling(4, min_periods=1).mean())
    t["share"] = t["sales"] / t.groupby(["store", "date"])["sales"].transform("sum")
    return t.groupby("type")["sales"].describe(), t.groupby("holiday")["sales"].mean(), t.pivot_table(index="week", columns="year", values="sales", aggfunc="sum"), t.groupby("store")["growth"].median(), t[["last", "mean4", "share"]].iloc[::100], t[["sales", "temp", "fuel", "size"]].corr(), t.groupby(pd.cut(t["temp"], [-50, 32, 50, 70, 150]), observed=True)["sales"].mean(), t.nlargest(20, "sales")[["store", "dept", "sales"]]


def tweets(n=80_000):
    r = np.random.default_rng(306)
    words = ["flight", "late", "thanks", "@air", "#fail", "great", "crew", "bag", "lost", "http://t.co/x1", "again", "love", "delay", "gate", "hours"]
    text = [" ".join(words[k] for k in row) for row in r.integers(0, len(words), (n, 9))]
    return (pd.DataFrame({"text": text, "airline": pick(r, ["United", "Delta", "Virgin", "Southwest"], n), "mood": pick(r, ["negative", "neutral", "positive"], n, p=[0.6, 0.2, 0.2]), "sure": r.random(n).round(3), "when": pd.Timestamp("2015-02-16") + pd.to_timedelta(np.sort(r.integers(0, 9 * 86_400, n)), unit="s")}),)


@program(tweets)
def airline_tweets(t):
    """Short texts cleaned, words counted, moods by airline and hour."""
    t = t.copy()
    t["clean"] = t["text"].str.lower().str.replace(r"http\S+", "", regex=True).str.replace(r"[^a-z\s]", "", regex=True).str.strip()
    t["length"], t["words"] = t["text"].str.len(), t["clean"].str.split().str.len()
    t["tag"] = t["text"].str.contains("#")
    words = t["clean"].str.split().explode().value_counts()
    mood = pd.crosstab(t["airline"], t["mood"], normalize="index").round(3)
    hour = t.set_index("when").groupby("airline")["sure"].resample("6h").mean().unstack(0)
    return words.sort_index(), mood, hour, t.groupby("mood")[["length", "words"]].mean(), t["tag"].groupby(t["airline"]).sum(), t["clean"].str.count("late").sum(), t["text"].str.findall(r"#\w+").str.len().sum(), t["clean"].str.slice(0, 10).nunique()


def readings_of_things(n=500_000):
    r = np.random.default_rng(307)
    when = pd.Timestamp("2024-01-01") + pd.to_timedelta(np.sort(r.integers(0, 60 * 86_400, n)), unit="s")
    return (pd.DataFrame({"when": when, "device": pick(r, [f"dev-{k:02d}" for k in range(40)], n), "temp": np.where(r.random(n) < 0.03, np.nan, r.normal(21, 3, n)), "damp": r.normal(50, 10, n)}),)


@program(readings_of_things)
def sensors(t):
    """Forty devices: gaps filled, hours, odd values, joined to an even clock."""
    t = t.copy()
    t["temp"] = t.groupby("device")["temp"].ffill()
    mean, spread = t.groupby("device")["temp"].transform("mean"), t.groupby("device")["temp"].transform("std")
    t["odd"] = ((t["temp"] - mean) / spread).abs() > 3
    hourly = t.groupby(["device", pd.Grouper(key="when", freq="h")])[["temp", "damp"]].mean()
    wide = hourly["temp"].unstack(0).interpolate()
    one = t[t["device"] == "dev-07"].set_index("when")
    even = one["temp"].resample("15min").mean().ffill()
    return hourly.iloc[::50], wide.rolling(24).mean().iloc[::10], even, t.groupby("device")["odd"].sum(), wide.corr().iloc[:5], one["damp"].rolling("6h").mean().iloc[::20], t.groupby(t["when"].dt.hour)["temp"].mean(), wide.between_time("08:00", "17:00").mean(), wide.resample("D").agg(["min", "max"]).iloc[:5]


def lists_of_json(n=30_000):
    r = np.random.default_rng(308)
    return ([{"id": k, "user": {"name": f"u{k % 900}", "place": {"city": "Lima" if k % 3 else "Oslo", "zip": str(10_000 + k % 77)}}, "items": [{"sku": f"s{j}", "n": j + 1} for j in range(k % 4)], "total": k * 0.5} for k in range(n)],)


@program(lists_of_json)
def nested_records(rows):
    """Answers of a web service made flat, joined, and written as JSON."""
    flat = pd.json_normalize(rows)
    items = pd.json_normalize(rows, "items", ["id"])
    items["id"] = items["id"].astype(int)
    both = items.merge(flat[["id", "user.name", "user.place.city"]], on="id")
    out = both.head(5_000).to_json(orient="records")
    again = pd.read_json(io.StringIO(out))
    return flat.drop(columns="items"), both.groupby(["user.place.city", "sku"])["n"].sum(), again, pd.DataFrame(both.head(2_000).to_dict("records")), len(out)


def energy(n=120_000):
    r = np.random.default_rng(309)
    hours = pd.date_range("2005-01-01", periods=n, freq="h")
    load = 30_000 + 5_000 * np.sin(np.arange(n) * 2 * np.pi / 24) + r.normal(0, 900, n)
    load[r.integers(0, n, 2_000)] = np.nan
    return (pd.DataFrame({"load": load, "wind": r.gamma(2, 900, n), "sun": np.maximum(0, np.sin(np.arange(n) * 2 * np.pi / 24)) * 800}, index=hours),)


@program(energy)
def power_grid(t):
    """Hourly load over 13 years: calendar, trends, lags, a naive forecast."""
    t = t.assign(load=t["load"].interpolate(method="time"))
    t["hour"], t["day"], t["month"], t["year"] = t.index.hour, t.index.dayofweek, t.index.month, t.index.year
    daily = t[["load", "wind", "sun"]].resample("D").sum()
    trend = daily.rolling(365, center=True, min_periods=360).mean()
    for k in (1, 24, 168):
        t[f"lag{k}"] = t["load"].shift(k)
    t["mean24"], t["top24"] = t["load"].rolling(24).mean(), t["load"].rolling(24).max()
    clean = t.dropna()
    error = (clean["load"] - clean["lag168"]).abs().groupby(clean["year"]).mean()
    profile = t.pivot_table(index="hour", columns="day", values="load")
    return daily, trend, clean.iloc[::200], error, profile, t.loc["2010-03"].describe(), t.groupby(["year", "month"])["wind"].sum().unstack(), t["load"].resample("ME").agg(["mean", "max", "idxmax"]), daily["load"].ewm(span=30).mean(), daily.pct_change().iloc[-50:]


def diamonds(n=54_000):
    r = np.random.default_rng(310)
    carat = r.gamma(2, 0.4, n).round(2) + 0.2
    return (pd.DataFrame({"carat": carat, "cut": pd.Categorical(pick(r, ["Fair", "Good", "Very Good", "Premium", "Ideal"], n), ["Fair", "Good", "Very Good", "Premium", "Ideal"], ordered=True), "color": pick(r, list("DEFGHIJ"), n), "clarity": pick(r, ["SI1", "VS1", "IF", "I1"], n), "price": (carat**1.7 * 4_000 * r.lognormal(0, 0.2, n)).astype(int), "x": carat**0.33 * 6, "y": carat**0.33 * 6, "z": carat**0.33 * 3.7}),)


@program(diamonds)
def jewels(t):
    """The table of 54,000 diamonds: queries, ordered groups, encodings."""
    t = t.query("x > 0 and price < 60000").eval("volume = x * y * z\neach = price / carat")
    top = t.groupby("cut", observed=True)["price"].describe(percentiles=[0.1, 0.5, 0.9])
    coded = pd.get_dummies(t, columns=["color", "clarity"], dtype=int)
    coded["cut"] = coded["cut"].cat.codes
    small = t[t["cut"] >= "Premium"].sort_values(["cut", "price"], ascending=[False, True])
    return top, coded.corr()["price"], small.head(50), t.groupby(["cut", "color"], observed=True)["each"].mean().unstack(), t.groupby(pd.qcut(t["carat"], 10, duplicates="drop"), observed=True)["price"].median(), t.sample(100, random_state=1), t["cut"].value_counts(sort=False), t.select_dtypes("number").agg(["mean", "std", "skew"]), t.memory_usage()


def bank_statement(n=200_000):
    r = np.random.default_rng(311)
    shops = ["SQ *COFFEE 12", "AMZN Mktp US", "UBER TRIP", "Grocery #221", "PAYROLL ACME", "Rent May", "NETFLIX.COM", "Fuel 7-11"]
    return (pd.DataFrame({"date": pd.Timestamp("2020-01-01") + pd.to_timedelta(np.sort(r.integers(0, 1_400, n)), unit="D"), "text": pick(r, shops, n), "amount": np.where(r.random(n) < 0.1, r.uniform(500, 3_000, n), -r.gamma(2, 20, n)).round(2), "account": r.integers(0, 500, n)}),)


@program(bank_statement)
def budget(t):
    """Accounts: kinds by words, balance, months, cumulative shares."""
    t = t.copy()
    low = t["text"].str.lower()
    t["kind"] = np.select([low.str.contains("coffee|grocery"), low.str.contains("uber|fuel"), low.str.contains("payroll"), low.str.contains("rent")], ["food", "travel", "pay", "home"], "other")
    t["balance"] = t.groupby("account")["amount"].cumsum()
    t["month"] = t["date"].dt.to_period("M")
    month = t.pivot_table(index="month", columns="kind", values="amount", aggfunc="sum", margins=False)
    spent = t[t["amount"] < 0].groupby("kind")["amount"].sum().sort_values()
    low_point = t.loc[t.groupby("account")["balance"].idxmin(), ["account", "date", "balance"]]
    last = t.drop_duplicates("account", keep="last").set_index("account")["balance"].sort_index()
    return month, spent.cumsum() / spent.sum(), low_point, last, t.groupby(["account", "month"])["amount"].sum().groupby(level=0).std(), t["amount"].where(t["amount"] > 0, 0).sum(), t.groupby(t["date"].dt.day_name())["amount"].mean()


def clinic(n=100_000):
    r = np.random.default_rng(312)
    t = pd.DataFrame({"patient": r.integers(0, 20_000, n), "visit": pd.Timestamp("2016-01-01") + pd.to_timedelta(r.integers(0, 2_000, n), unit="D"), "born": pd.Timestamp("1940-01-01") + pd.to_timedelta(r.integers(0, 25_000, n), unit="D"), "ward": pick(r, ["A", "B", "C", None], n), "weight": np.where(r.random(n) < 0.1, np.nan, r.normal(75, 15, n)), "height": r.normal(1.7, 0.1, n)})
    return t, pd.DataFrame({"patient": np.arange(0, 25_000), "group": pick(r, ["yes", "no"], 25_000)})


@program(clinic)
def hospital(t, people):
    """Visits: ages, returns within 30 days, gaps in tables, both sides kept."""
    t = t.sort_values(["patient", "visit"], kind="stable").reset_index(drop=True)
    t["age"] = (t["visit"] - t["born"]).dt.days // 365
    t["next"] = t.groupby("patient")["visit"].shift(-1)
    t["back"] = (t["next"] - t["visit"]).dt.days <= 30
    t["weight"] = t.groupby("patient")["weight"].transform("ffill").fillna(t["weight"].mean())
    t["bmi"] = t["weight"] / t["height"] ** 2
    t["ward"] = t["ward"].fillna("none").astype("category")
    t["number"] = t.groupby("patient").cumcount() + 1
    all_ = people.merge(t, on="patient", how="outer", indicator=True)
    return t.groupby("ward", observed=True)["back"].mean(), all_["_merge"].value_counts(), all_.groupby("group")["bmi"].agg(["mean", "sem"]), t.groupby(pd.cut(t["age"], range(0, 100, 10)), observed=False).size(), t[t["number"] == 1].groupby(t["visit"].dt.year)["patient"].count(), t.isna().mean(), t.groupby("patient")["visit"].agg(["min", "max"]).iloc[::100], all_["bmi"].isna().sum()


def prices_wide(days=2_500, shares=100):
    r = np.random.default_rng(313)
    return (pd.DataFrame(100 * np.exp(np.cumsum(r.normal(0.0003, 0.012, (days, shares)), axis=0)), index=pd.bdate_range("2012-01-02", periods=days), columns=[f"S{k:03d}" for k in range(shares)]),)


@program(prices_wide)
def share_portfolio(p):
    """A hundred shares: returns, risk, drawdowns, rebalanced by month."""
    change = p.pct_change().dropna()
    year = change.mean() * 252 / (change.std() * np.sqrt(252))
    worth = (1 + change).cumprod()
    fall = (worth / worth.cummax() - 1).min()
    month = p.resample("ME").last().pct_change()
    rank = month.shift(1).rank(axis=1, pct=True)
    winners = month.where(rank > 0.8).mean(axis=1)
    beta = change.apply(lambda x: x.cov(change["S000"]) / change["S000"].var())
    long = change.stack().rename("change").reset_index()
    long.columns = ["date", "share", "change"]
    return year, fall, winners, beta, change.corr().iloc[:3], long.groupby("share")["change"].agg(["std", "min"]), change.rolling(60).std().iloc[::50], change.resample("YE").apply(lambda x: (1 + x).prod() - 1), p.iloc[-1].sort_values().head(), change.quantile(0.05)


def web_events(n=400_000):
    r = np.random.default_rng(314)
    return (pd.DataFrame({"user": r.integers(0, 20_000, n), "when": pd.Timestamp("2023-05-01") + pd.to_timedelta(r.integers(0, 30 * 86_400, n), unit="s"), "event": pick(r, ["view", "cart", "buy", "search"], n, p=[0.6, 0.15, 0.05, 0.2]), "price": r.gamma(2, 20, n).round(2)}),)


@program(web_events)
def sessions(t):
    """Clicks cut into visits, the funnel, first and last of each."""
    t = t.sort_values(["user", "when"], kind="stable")
    gap = t.groupby("user")["when"].diff()
    t["new"] = gap.isna() | (gap > pd.Timedelta(minutes=30))
    t["visit"] = t["new"].cumsum()
    visits = t.groupby("visit").agg(user=("user", "first"), start=("when", "min"), end=("when", "max"), n=("event", "size"), paid=("price", "sum"))
    visits["minutes"] = (visits["end"] - visits["start"]).dt.total_seconds() / 60
    funnel = t.groupby("event")["user"].nunique().reindex(["search", "view", "cart", "buy"])
    first = t.drop_duplicates(["user", "event"]).pivot(index="user", columns="event", values="when")
    return visits.iloc[::50], funnel / funnel.iloc[0], (first["buy"] > first["view"]).mean(), (first["buy"] - first["view"]).median(), t.groupby([t["when"].dt.date, "event"]).size().unstack(), visits.groupby("user")["n"].sum().value_counts().sort_index(), t["event"].shift(-1).groupby(t["event"]).value_counts().unstack()


def census(n=48_842):
    r = np.random.default_rng(315)
    t = pd.DataFrame({"age": r.integers(17, 90, n), "work": pick(r, [" Private", " State-gov", " ?", " Self-emp"], n), "school": pick(r, [" Bachelors", " HS-grad", " 11th", " Masters"], n), "years": r.integers(1, 17, n), "married": pick(r, [" Never-married", " Married-civ-spouse", " Divorced"], n), "sex": pick(r, [" Male", " Female"], n), "gain": np.where(r.random(n) < 0.9, 0, r.integers(100, 99_999, n)), "hours": r.integers(1, 99, n), "country": pick(r, [" United-States", " Mexico", " ?"], n), "income": pick(r, [" <=50K", " >50K"], n, p=[0.76, 0.24])})
    path = FOLDER / "census.csv"
    t.to_csv(path, index=False, header=False)
    return (path,)


@program(census)
def adult_income(path):
    """The census table of the machine learning courses made ready."""
    names = ["age", "work", "school", "years", "married", "sex", "gain", "hours", "country", "income"]
    t = pd.read_csv(path, names=names, na_values="?", skipinitialspace=True)
    for name in ("work", "country"):
        t[name] = t[name].fillna(t[name].mode()[0])
    t["target"] = (t["income"] == ">50K").astype(int)
    t["log"] = np.log1p(t["gain"])
    numbers = t[["age", "years", "gain", "hours"]]
    scaled = (numbers - numbers.mean()) / numbers.std()
    coded = pd.concat([scaled, pd.get_dummies(t[["work", "school", "married", "sex"]], drop_first=True)], axis=1)
    odd = numbers[(numbers < numbers.quantile(0.25) - 1.5 * (numbers.quantile(0.75) - numbers.quantile(0.25))).any(axis=1)]
    return t.isna().sum(), coded, len(odd), t.groupby("school")["target"].mean().sort_values(), t.pivot_table(index="work", columns="sex", values="target"), t.duplicated().sum(), t.describe(include="object"), t.groupby(["sex", pd.cut(t["age"], 5, labels=False)])["target"].mean().unstack(), scaled.corr()


def wide_survey(n=5_000, questions=60):
    r = np.random.default_rng(316)
    t = pd.DataFrame(r.integers(1, 6, (n, questions)), columns=[f"q{k % 20 + 1}_{y}" for y in (2021, 2022, 2023) for k in range(20)])
    t.insert(0, "id", np.arange(n))
    t.insert(1, "group", pick(r, ["a", "b", "c"], n))
    return (t,)


@program(wide_survey)
def tidy_survey(t):
    """From wide to long and back: melt, split names, tables of answers."""
    long = t.melt(["id", "group"], var_name="what", value_name="answer")
    long[["question", "year"]] = long["what"].str.split("_", expand=True)
    long["year"] = long["year"].astype(int)
    mean = long.pivot_table(index="question", columns=["group", "year"], values="answer")
    share = long.groupby(["question", "answer"]).size().unstack().pipe(lambda x: x.div(x.sum(axis=1), axis=0))
    wide = long.pivot(index=["id", "year"], columns="question", values="answer")
    again = pd.wide_to_long(t.iloc[:1_000], [f"q{k}" for k in range(1, 21)], i="id", j="year", sep="_")
    return mean, share, wide.iloc[::50], again.sort_index().iloc[::50], wide.mean(axis=1).groupby(level="year").mean(), wide.stack().groupby(level=1).std(), long.groupby(["group", "question"])["answer"].agg(lambda x: x.mode().iloc[0])


def cars(n=300_000):
    r = np.random.default_rng(317)
    return (pd.DataFrame({"brand": pick(r, ["ford", "vw", "bmw", "audi", "opel", "fiat", "kia", "seat"], n), "price": r.lognormal(8.5, 0.9, n).astype(int), "year": r.integers(1980, 2018, n), "km": r.choice([5_000, 20_000, 50_000, 90_000, 125_000, 150_000], n), "gear": pick(r, ["manuell", "automatik", None], n), "damage": pick(r, ["ja", "nein", None], n), "seen": pd.Timestamp("2016-03-05") + pd.to_timedelta(r.integers(0, 33 * 86_400, n), unit="s"), "zip": r.integers(1_000, 99_999, n)}),)


@program(cars)
def used_cars(t):
    """Offers of used cars: impossible ones out, words changed, brands compared."""
    t = t.drop(columns="zip").rename(columns={"seen": "ad_seen"})
    t = t[t["price"].between(500, 100_000) & t["year"].between(1985, 2016)]
    t["gear"] = t["gear"].replace({"manuell": "manual", "automatik": "automatic"}).fillna("unknown")
    t["damage"] = t["damage"].map({"ja": True, "nein": False}).fillna(False).astype(bool)
    top = t["brand"].value_counts(normalize=True)
    brands = t[t["brand"].isin(top[top > 0.05].index)].groupby("brand").agg({"price": ["mean", "median", "count"], "km": "mean", "year": lambda x: x.max() - x.min()})
    brands.columns = ["_".join(c) for c in brands.columns]
    return top.sort_index(), brands.sort_values("price_mean"), t.groupby(["brand", "damage"])["price"].mean().unstack(), t.groupby("km")["price"].agg(["mean", "std"]), t["ad_seen"].dt.strftime("%Y-%m-%d").value_counts().sort_index(), t.groupby("gear")["price"].quantile([0.25, 0.75]).unstack(), t.sort_values("price", ascending=False, kind="stable").head(20), t["price"].rank(pct=True).iloc[::1_000]


def weather_events(n=90_000):
    r = np.random.default_rng(318)
    days = pd.date_range("1950-01-01", periods=n // 6, freq="D")
    t = pd.DataFrame({"date": np.repeat(days, 6), "city": np.tile(np.array(["Oslo", "Rome", "Lima", "Cairo", "Delhi", "Quito"], dtype=object), len(days)), "high": r.normal(22, 9, len(days) * 6).round(1), "rain": np.where(r.random(len(days) * 6) < 0.7, 0, r.gamma(1.5, 6, len(days) * 6)).round(1)})
    return (t,)


@program(weather_events)
def climate(t):
    """Forty years of days in six cities: normals, warm spells, records."""
    wide = t.pivot(index="date", columns="city", values="high")
    year = wide.groupby(wide.index.year).mean()
    normal = wide.groupby([wide.index.month, wide.index.day]).transform("mean")
    odd = (wide - normal).resample("YS").mean()
    warm = wide > wide.quantile(0.9)
    spell = {c: warm[c].groupby((~warm[c]).cumsum()).sum().max() for c in warm}
    dry = t["rain"].eq(0).groupby(t["city"]).mean()
    record = t.loc[t.groupby("city")["high"].idxmax()]
    month = t.groupby(["city", t["date"].dt.month])["rain"].agg(["sum", "max"]).unstack(0)
    return year, odd, spell, dry, record, month, wide.rolling("30D").mean().iloc[::100], t.groupby("city")["high"].transform(lambda x: (x - x.mean()) / x.std()).iloc[::100], wide.idxmax(), wide.loc["1960":"1969"].std(), wide.asfreq("7D").diff().abs().mean()


def small_questions():
    r = np.random.default_rng(319)
    return ([pd.DataFrame({"a": r.integers(0, 5, 40), "b": r.normal(size=40), "c": pick(r, ["x", "y", None], 40)}) for _ in range(150)],)


@program(small_questions)
def small_tables(tables):
    """150 tables of forty rows, each asked the usual questions."""
    found = []
    for t in tables:
        t = t[t["b"] > -1].copy()
        t["c"] = t["c"].fillna("z")
        t["d"] = t["b"].round(2) * 2
        s = t.groupby("a")["b"].mean()
        found.append((s.iloc[0], t["c"].value_counts().iloc[0], t.sort_values("b")["d"].iloc[-1], t.merge(s.rename("m").reset_index(), on="a")["m"].sum(), len(t.drop_duplicates("a")), t["b"].describe()["std"]))
    return pd.DataFrame(found), pd.concat(tables, keys=range(150)).groupby(level=0)["b"].sum()


def product_reviews(n=60_000):
    r = np.random.default_rng(320)
    return (pd.DataFrame({"product": r.integers(0, 3_000, n), "stars": r.integers(1, 6, n), "helpful": [f"[{a}, {a + b}]" for a, b in r.integers(0, 20, (n, 2))], "price": [f"${x:,.2f}" for x in r.lognormal(5, 1.5, n)], "when": r.integers(1_000_000_000, 1_400_000_000, n), "kinds": pick(r, ["Books|Novel", "Books|Travel", "Toys", "Garden|Tools|Metal"], n)}),)


@program(product_reviews)
def reviews(t):
    """Stars weighed, prices and pairs in text, kinds in one cell."""
    t = t.copy()
    t["when"] = pd.to_datetime(t["when"], unit="s")
    t["price"] = t["price"].str.replace("$", "", regex=False).str.replace(",", "", regex=False).astype(float)
    t[["yes", "all"]] = t["helpful"].str.strip("[]").str.split(", ", expand=True).astype(int)
    t["useful"] = (t["yes"] / t["all"].replace(0, np.nan)).fillna(0)
    group = t.groupby("product")["stars"].agg(["mean", "count"])
    m, c = group["count"].quantile(0.6), group["mean"].mean()
    group["score"] = (group["count"] * group["mean"] + m * c) / (group["count"] + m)
    flags = t["kinds"].str.get_dummies("|")
    return group.sort_values(["score", "count"], ascending=False).head(50), flags.sum(), flags.mul(t["stars"], axis=0).sum() / flags.sum(), t.groupby(t["when"].dt.year)["stars"].agg(["mean", "size"]), t.assign(kind=t["kinds"].str.split("|")).explode("kind").groupby("kind")["price"].median(), t.groupby("stars")["useful"].mean(), t["price"].apply(lambda x: "low" if x < 50 else "mid" if x < 500 else "high").value_counts()


def two_systems(n=120_000):
    r = np.random.default_rng(321)
    a = pd.DataFrame({"key": r.permutation(n), "name": pick(r, [f"item {k}" for k in range(5_000)], n), "stock": r.integers(0, 100, n), "price": r.uniform(1, 90, n).round(2)})
    b = a.sample(frac=0.95, random_state=2).reset_index(drop=True)
    b["stock"] = b["stock"] + (r.random(len(b)) < 0.02)
    b.loc[r.integers(0, len(b), 500), "price"] = np.nan
    return a, b


@program(two_systems)
def reconcile(a, b):
    """Two lists of one stock compared: missing, changed, patched, written."""
    both = a.merge(b, on="key", how="outer", suffixes=("_a", "_b"), indicator="side")
    lost = both[both["side"] == "left_only"]
    changed = both[(both["side"] == "both") & (both["stock_a"] != both["stock_b"])]
    x, y = a.set_index("key").sort_index(), b.set_index("key").sort_index()
    patched = y.combine_first(x)
    x.update(y[["stock"]])
    same = x.loc[y.index, "name"].eq(y["name"]).all()
    text = patched.head(40_000).to_csv()
    back = pd.read_csv(io.StringIO(text), index_col="key")
    return len(lost), changed[["key", "stock_a", "stock_b"]], patched, x, same, back.equals(patched.head(40_000)), patched["price"].isna().sum(), a["key"].isin(b["key"]).sum(), pd.concat([a, b]).drop_duplicates(["key", "stock"]).shape, y.reindex(range(0, 120_000, 100)).iloc[:, 1:]
