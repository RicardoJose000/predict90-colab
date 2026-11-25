"""Insights: Sofascore-style facts for every match, worked out from our own data (no scraping).

For every club match on the page:
- Odds check: the price now and its implied chance (1 / odds), and how often this team really won at
  about the same price (implied chance within 5 points) in the last 5 seasons and the last 12 months,
  at this price or shorter, and at this price or longer. Too few games: a wider range, then all teams
  of the league at that price (marked), then "not enough games". The number of games is always shown.
- Last 10 matches of each team (all opponents): won, over 1.5 / 2.5, BTTS, scored, clean sheet,
  goal in the 1st half, won the 1st half, over 8.5 corners, over 3.5 / 4.5 cards (yellow + red).
- Goals by half over the same games: scored and conceded in the 1st and the 2nd half.
- Head to head: the last 10 meetings, the same stats, and who won.
- Injuries from API-Football.
- Hot facts: every stat that happened, or did not happen, in 8+ of the last 10 (5+ meetings for
  head to head), strongest first.
League matches only (the free data has no cup games). Corners, cards and half-time goals exist for
the 22 main leagues; the others show "-". National teams are left out: no match stats for them.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import props
from .config import INTL_LEAGUES, LEAGUES

TAB = "Insights"
N = 10                  # last 10 matches / meetings
HOT = 0.8               # 8 of 10
MIN_GAMES = 8           # a hot fact needs 8+ games with that stat
MIN_H2H = 5             # and 5+ meetings for head to head
BAND, WIDE = 0.05, 0.08  # "same odds" = implied chance within 5 (then 8) points
MIN_ODDS_GAMES = 5
# quick lists: the matches where the real numbers say 70%+ (the client's line)
MIN_RATE = 0.70
MIN_PICK_GAMES = 10     # 1X2 list: the team's own games at about this price, at least 10
PICK_TABS = ("1X2 70%+", "Over 2.5 70%+", "BTTS 70%+", "Over 1.5 85%+", "Corners 70%+", "Cards 70%+")
# over 1.5 happens in most games: at 70% nearly every match is in (113 of 122 on a test Saturday), so 85%
MIN_BY_TAB = {"Over 1.5 85%+": 0.85}
# tab, stat, pick name, model chance, odds column, model minimum, tested %. Goals, corners, cards: both teams'
# last 10 together 70%+, each team 8+ games with that stat, AND our model agrees. Streaks alone look safer than they
# are: tested on 2023/24-2026/27 (41,199 matches), a 70%+ streak list won only 60% (over 2.5), 59% (BTTS),
# 67% (corners), 70% (cards), 80% (over 1.5 at 85%+). With the model filter: 74%, 65%, 72%, 77%, 82% (= Tested %).
# BTTS never reaches 70% (the model is never that sure about BTTS), so it is marked careful.
# Corners over 8.5, cards over 3.5 (yellow + red), the bookmakers' usual lines.
MARKETS = [("Over 2.5 70%+", "o25", "Over 2.5 goals", "p_over", "o_over", 0.70, 0.74),
           ("BTTS 70%+", "btts", "BTTS yes", "p_btts", "b_btts_yes", 0.60, 0.65),
           ("Over 1.5 85%+", "o15", "Over 1.5 goals", "p_over15", None, 0.75, 0.82),
           ("Corners 70%+", "c85", "Over 8.5 corners", ("corners", 8.5), None, 0.70, 0.72),
           ("Cards 70%+", "k35", "Over 3.5 cards", ("cards", 3.5), None, 0.70, 0.77)]
CAREFUL = {"BTTS 70%+": "careful: tested 65%, BTTS never gets to 70%"}


def _model(m: pd.Series, model) -> float:
    """Our model's chance for this match: a column, or a count line from the corners/cards model."""
    if isinstance(model, tuple):
        st, line = model
        mu, a = m.get(f"mu_{st}_total"), m.get(f"alpha_{st}_total")
        if mu is None or a is None or pd.isna(mu) or pd.isna(a):
            return np.nan
        return float(props.p_over(float(mu), float(a), line))
    v = m.get(model)
    return float(v) if v is not None and pd.notna(v) else np.nan
SECTIONS = ("Hot facts", "Odds check", "Last 10 matches", "Goals by half", "Head to head", "Injuries")

# key, row label, hot label when it happened 8/10+, hot label when it did not happen 8/10+
STATS = [
    ("win", "Won", "Won", "No win"),
    ("o15", "Over 1.5 goals", "Over 1.5 goals", "Under 1.5 goals"),
    ("o25", "Over 2.5 goals", "Over 2.5 goals", "Under 2.5 goals"),
    ("btts", "Both teams scored", "Both teams scored", "Not both teams scored"),
    ("scored", "Scored", "Scored", "Did not score"),
    ("cs", "Clean sheet", "Clean sheet", "No clean sheet"),
    ("htg", "Goal in 1st half", "Goal in 1st half", "No goal in 1st half"),
    ("htw", "Won 1st half", "Won 1st half", None),
    ("c85", "Over 8.5 corners", "Over 8.5 corners", "Under 8.5 corners"),
    ("k35", "Over 3.5 cards", "Over 3.5 cards", "Under 3.5 cards"),
    ("k45", "Over 4.5 cards", "Over 4.5 cards", "Under 4.5 cards"),
]
# a hot fact that says the same as a stronger one is left out: over 2.5 -> no over 1.5, under 1.5 -> no under 2.5
IMPLIED = {("o15", True): ("o25", True), ("o25", False): ("o15", False),
           ("k35", True): ("k45", True), ("k45", False): ("k35", False)}


def _long(results: pd.DataFrame) -> pd.DataFrame:
    """Every finished match twice, once for each team, seen from that team."""
    r = results
    nan = pd.Series(np.nan, index=r.index)
    hth, hta = r.get("hthg", nan), r.get("htag", nan)
    corners = r.get("hc", nan) + r.get("ac", nan)
    cards = r.get("hy", nan) + r.get("ay", nan) + r.get("hr", nan) + r.get("ar", nan)
    odds_h = r["o_h"].fillna(r["b_h"]) if "b_h" in r else r["o_h"]
    odds_a = r["o_a"].fillna(r["b_a"]) if "b_a" in r else r["o_a"]
    common = {"date": r["date"], "league": r["league"], "country": r["country"], "corners": corners, "cards": cards}
    home = pd.DataFrame({**common, "team": r["home"], "opp": r["away"], "gf": r["hg"], "ga": r["ag"],
                         "htf": hth, "hta": hta, "odds": odds_h})
    away = pd.DataFrame({**common, "team": r["away"], "opp": r["home"], "gf": r["ag"], "ga": r["hg"],
                         "htf": hta, "hta": hth, "odds": odds_a})
    d = pd.concat([home, away], ignore_index=True).sort_values("date", kind="stable").reset_index(drop=True)
    gf, ga, hf, ha = (d[c].to_numpy(float) for c in ("gf", "ga", "htf", "hta"))
    ht = ~np.isnan(hf) & ~np.isnan(ha)
    c, k = d["corners"].to_numpy(float), d["cards"].to_numpy(float)

    def known(x, ok):
        return np.where(ok, x, np.nan)

    d["win"] = (gf > ga).astype(float)
    d["draw"] = (gf == ga).astype(float)
    d["o15"] = (gf + ga > 1.5).astype(float)
    d["o25"] = (gf + ga > 2.5).astype(float)
    d["btts"] = ((gf > 0) & (ga > 0)).astype(float)
    d["scored"] = (gf > 0).astype(float)
    d["cs"] = (ga == 0).astype(float)
    d["htg"] = known((hf + ha > 0).astype(float), ht)
    d["htw"] = known((hf > ha).astype(float), ht)
    d["c85"] = known((c > 8.5).astype(float), ~np.isnan(c))
    d["k35"] = known((k > 3.5).astype(float), ~np.isnan(k))
    d["k45"] = known((k > 4.5).astype(float), ~np.isnan(k))
    return d


class _Teams:
    def __init__(self, results: pd.DataFrame):
        self.d = _long(results)
        self.by = {t: g.index.to_numpy() for t, g in self.d.groupby("team", sort=False)}
        self.by_league = {lg: g.index.to_numpy() for lg, g in self.d.groupby("league", sort=False)}

    def rows(self, team: str, country: str | None, before) -> pd.DataFrame:
        idx = self.by.get(team)
        if idx is None:
            return self.d.iloc[0:0]
        g = self.d.loc[idx]
        if g["country"].nunique() > 1:          # the same name in two countries: the one of this match
            keep = country if country in set(g["country"]) else g["country"].iloc[-1]
            g = g[g["country"] == keep]
        return g[g["date"] < before]


def _ratio(x: pd.Series) -> tuple[int, int]:
    x = x.dropna()
    return int(x.sum()), int(len(x))


def _fmt(h: int, n: int) -> str:
    return f"{h}/{n}" if n else "-"


def _odds_lines(teams: _Teams, g: pd.DataFrame, name: str, odds: float, day) -> tuple[list[tuple[str, str]], dict | None]:
    """The odds check lines, and the team's own numbers (None when it is all teams of the league or too few games)."""
    if not (odds and odds > 1):
        return [("Odds now", "no odds yet")], None
    p = 1 / odds
    five = g[(g["date"] >= day - pd.DateOffset(years=5)) & g["odds"].notna()]
    year = five[five["date"] >= day - pd.DateOffset(years=1)]

    def band(df, w):
        q = 1 / df["odds"]
        return df[(q >= p - w) & (q <= p + w)]

    def rng(w):
        lo, hi = 1 / (p + w), (1 / (p - w) if p - w > 0.01 else None)
        return f"{lo:.2f}-{hi:.2f}" if hi else f"{lo:.2f}+"

    def pct(df):
        w, n = int(df["win"].sum()), len(df)
        return f"{w / n:.0%} ({w} of {n})"

    w, same, who = BAND, band(five, BAND), ""
    if len(same) < MIN_ODDS_GAMES:
        w, same = WIDE, band(five, WIDE)
    if len(same) < MIN_ODDS_GAMES and len(g):
        lg = g["league"].iloc[-1]                 # all teams of its league at this price
        pool = teams.d.loc[teams.by_league.get(lg, [])]
        pool = pool[(pool["date"] >= day - pd.DateOffset(years=5)) & (pool["date"] < day) & pool["odds"].notna()]
        w, same, who = BAND, band(pool, BAND), " - all teams in its league"
    out = [("Odds now", f"{odds:.2f} = {p:.0%} implied")]
    if len(same) < MIN_ODDS_GAMES:
        out.append(("Summary", f"At {odds:.2f} the implied chance is {p:.0%}: not enough old games at this price"))
        return out, None
    real = same["win"].mean()
    out.append(("Summary", f"When the odds are {odds:.2f} the implied chance is {p:.0%}, but "
                           f"{'teams like ' + name if who else name} actually won {real:.0%} at these odds "
                           f"({int(same['win'].sum())} of {len(same)} games, odds {rng(w)}, last 5 seasons{who})"))
    out.append((f"Odds {rng(w)}, last 5 seasons", pct(same) + (" all teams" if who else "")))
    y = band(year, w)
    out.append((f"Odds {rng(w)}, last 12 months", pct(y) if len(y) else "no games"))
    low, high = five[five["odds"] <= odds + 1e-9], five[five["odds"] >= odds - 1e-9]
    out.append((f"Odds {odds:.2f} or lower", pct(low) if len(low) else "no games"))
    out.append((f"Odds {odds:.2f} or higher", pct(high) if len(high) else "no games"))
    info = None if who else {"real": real, "n": len(same), "range": rng(w), "implied": p,
                             "year": y["win"].mean() if len(y) else np.nan, "year_n": len(y)}
    return out, info


def _hot(stats: dict, min_n: int) -> list[tuple[str, int, int, float]]:
    """(label, times, games, rate) for every stat that happened or did not happen in 80%+ of the games."""
    found, out = {}, []
    for key, _, yes, no in STATS:
        h, n = stats.get(key, (0, 0))
        if n < min_n:
            continue
        if h / n >= HOT:
            found[(key, True)] = (yes, h, n)
        elif no and (n - h) / n >= HOT:
            found[(key, False)] = (no, n - h, n)
    for k, (label, h, n) in found.items():
        if IMPLIED.get(k) in found:
            continue
        out.append((label, h, n, h / n))
    return out


def table(pred: pd.DataFrame, results: pd.DataFrame, league_label, league_type) -> pd.DataFrame:
    return build(pred, results, league_label, league_type)[TAB]


def build(pred: pd.DataFrame, results: pd.DataFrame, league_label, league_type) -> dict[str, pd.DataFrame]:
    """{Insights: the cards (one row per fact), and one quick list per market: the matches at 70%+}."""
    cols = ["Date", "Time", "League", "League type", "Home", "Away", "Home logo", "Away logo",
            "Section", "Team", "Stat", "Value", "Hot"]
    if pred is None or pred.empty or results is None or results.empty:
        return {TAB: pd.DataFrame(columns=cols), **{k: pd.DataFrame() for k in PICK_TABS}}
    picks = {k: [] for k in PICK_TABS}
    teams = _Teams(results)
    keys = [k for k, *_ in STATS]
    rows = []
    for _, m in pred[~pred["league"].isin(INTL_LEAGUES)].iterrows():
        day = pd.Timestamp(m["date_local"]).normalize()
        country = LEAGUES[m["league"]][0] if m["league"] in LEAGUES else None
        H, A = str(m["home"]), str(m["away"])
        gh, ga = teams.rows(H, country, day), teams.rows(A, country, day)
        if gh.empty and ga.empty:
            continue
        meta = {"Date": day.strftime("%a %d %b"), "Time": m.get("time_local", ""), "League": league_label(m["league"]),
                "League type": league_type(m["league"]).iloc[0], "Home": H, "Away": A,
                "Home logo": m.get("logo_h") if isinstance(m.get("logo_h"), str) else "",
                "Away logo": m.get("logo_a") if isinstance(m.get("logo_a"), str) else ""}
        out = []

        def add(section, team, stat, value, hot=""):
            out.append({**meta, "Section": section, "Team": team, "Stat": stat, "Value": value, "Hot": hot})

        last = {H: gh.tail(N), A: ga.tail(N)}
        st = {t: {k: _ratio(g[k]) for k in keys} for t, g in last.items()}
        h2h = gh[gh["opp"] == A].tail(N)
        sh = {k: _ratio(h2h[k]) for k in keys}

        # hot facts first: the strongest across both teams and the meetings
        hot = [(t, *x) for t in (H, A) for x in _hot(st[t], MIN_GAMES)]
        neutral = {k: v for k, v in sh.items() if k not in ("win", "scored", "cs", "htw")}   # the same for both teams
        hot += [("", "H2H: " + lab, h, n, r) for lab, h, n, r in _hot(neutral, MIN_H2H)]
        if len(h2h) >= MIN_H2H:
            for t, col in ((H, "win"), (A, None)):
                w = int(h2h["win"].sum()) if col else int(((h2h["win"] == 0) & (h2h["draw"] == 0)).sum())
                if w / len(h2h) >= HOT:
                    hot.append(("", f"H2H: {t} won", w, len(h2h), w / len(h2h)))
        for t, lab, h, n, r in sorted(hot, key=lambda x: (-x[4], -x[3])):
            add("Hot facts", t, lab, f"{h}/{n}", "HOT")

        base = {k: meta[k] for k in ("Date", "Time", "League", "League type", "Home", "Away")}
        for t, g, side in ((H, gh, "h"), (A, ga, "a")):
            odds = m.get(f"odds_{side}")
            odds = float(odds) if pd.notna(odds) else 0.0
            lines, info = _odds_lines(teams, g, t, odds, day)
            for stat, val in lines:
                add("Odds check", t, stat, val)
            if info and info["n"] >= MIN_PICK_GAMES and info["real"] >= MIN_RATE:
                picks[PICK_TABS[0]].append({**base, "Pick": f"{t} to win", "Real %": info["real"], "Games": info["n"],
                                            "At odds": info["range"], "Odds": odds, "Implied %": info["implied"],
                                            "Last 12 months %": info["year"], "Games 12 months": info["year_n"],
                                            "Our model %": m.get(f"p_{side}")})
        for tab, key, line, model, odds_col, model_min, tested in MARKETS:
            (hh, hn), (ah, an) = st[H][key], st[A][key]
            if hn < MIN_GAMES or an < MIN_GAMES:
                continue
            rate = (hh + ah) / (hn + an)
            if rate < MIN_BY_TAB.get(tab, MIN_RATE):
                continue
            mp = _model(m, model)
            if not mp >= model_min:                 # the model does not agree (or has no number): out
                continue
            hk, hnn = sh[key]
            row = {**base, "Pick": line, "Real %": rate, "Our model %": mp, "Tested %": tested,
                   "Home last 10": f"{hh}/{hn}", "Away last 10": f"{ah}/{an}",
                   "H2H": f"{hk}/{hnn}" if hnn else "-", "H2H %": hk / hnn if hnn else np.nan}
            if key == "k35":                        # the next line up, for a bigger price
                (h5, n5), (a5, m5) = st[H]["k45"], st[A]["k45"]
                row["Over 4.5 %"] = (h5 + a5) / (n5 + m5) if n5 + m5 else np.nan
            if odds_col:
                row["Odds"] = m.get(odds_col)
            if tab in CAREFUL:
                row["Note"] = CAREFUL[tab]
            picks[tab].append(row)

        for key, label, *_ in STATS:
            if not (st[H][key][1] or st[A][key][1]):      # no data for either team (corners, cards, half time)
                continue
            for t in (H, A):
                h, n = st[t][key]
                add("Last 10 matches", t, label, _fmt(h, n), "HOT" if n >= MIN_GAMES and (h / n >= HOT or
                                                                                         (n - h) / n >= HOT) else "")

        for t, g in last.items():
            g = g.dropna(subset=["htf", "hta"])
            if len(g):
                f1, f2 = int(g["htf"].sum()), int((g["gf"] - g["htf"]).sum())
                c1, c2 = int(g["hta"].sum()), int((g["ga"] - g["hta"]).sum())
                tot = f1 + f2 + c1 + c2
                add("Goals by half", t, "Scored 1st / 2nd half", f"{f1} / {f2}")
                add("Goals by half", t, "Conceded 1st / 2nd half", f"{c1} / {c2}")
                add("Goals by half", t, "Goals in 2nd half", f"{(f2 + c2) / tot:.0%}" if tot else "-")
                add("Goals by half", t, "Games counted", str(len(g)))

        if len(h2h):
            hw, dr = int(h2h["win"].sum()), int(h2h["draw"].sum())
            add("Head to head", "", "Meetings", str(len(h2h)))
            add("Head to head", "", "Results", f"{H} {hw}, draw {dr}, {A} {len(h2h) - hw - dr}")
            for key, label, *_ in STATS[1:]:
                h, n = sh[key]
                if not n:
                    continue
                if key in ("scored", "cs", "htw"):        # seen from the home team: say so
                    label = f"{H}: {label.lower()}"
                add("Head to head", "", label, _fmt(h, n), "HOT" if n >= MIN_H2H and (h / n >= HOT or (n - h) / n >= HOT) else "")
        else:
            add("Head to head", "", "Meetings", "no meetings in our data")

        for side, t in (("home", H), ("away", A)):
            o, d = str(m.get(f"out_{side}") or ""), str(m.get(f"doubt_{side}") or "")
            if o and o != "nan":
                add("Injuries", t, "Out", o)
            if d and d != "nan":
                add("Injuries", t, "Doubtful", d)
        rows += out
    out = {TAB: pd.DataFrame(rows, columns=cols)}
    for tab, rows_ in picks.items():
        df = pd.DataFrame(rows_)
        # the model's chance first: in the test it ranked the matches better than the streak alone
        key = "Our model %" if tab != PICK_TABS[0] else "Real %"
        out[tab] = df.sort_values([key, "Real %"], ascending=False, kind="stable").reset_index(drop=True) if len(df) else df
    return out
