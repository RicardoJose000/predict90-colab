"""Bet tracker: every suggestion is logged, then settled automatically from the results.

output/bet_tracker.xlsx -> sheet "Bets": you may change the columns
"Played" (Y / N) and "Stake". Everything else is filled in by the system.
Sheet "Summary" shows the live record: all suggestions, and only what you played.
"""
from __future__ import annotations

import json
import re
from datetime import datetime

import numpy as np
import pandas as pd

from .betting import leg_won, pick_name
from .config import OUTPUT
from .report import write_table

FILE = OUTPUT / "bet_tracker.xlsx"
COLS = ["ID", "Added", "Match day", "Type", "Bet", "Odds", "Model chance", "Stake", "Played",
        "Status", "Return", "Profit", "Legs"]
OLD_SETS = {"Main acca", "Strong acca", "Banger acca", "Other acca", "Picks acca", "International acca"}


def load() -> pd.DataFrame:
    if FILE.exists():
        try:
            df = pd.read_excel(FILE, sheet_name="Bets", dtype={"ID": str})
            for c in COLS:
                if c not in df:
                    df[c] = np.nan
            return df[COLS]
        except PermissionError:
            raise
        except Exception as e:
            print(f"  ! bet tracker could not be read ({e}); a fresh one will be started")
            backup = FILE.with_name(f"bet_tracker_backup_{datetime.now():%Y%m%d_%H%M}.xlsx")
            FILE.rename(backup)
    return pd.DataFrame(columns=COLS)


def _leg(r, pick, odds, prob) -> dict:
    return {"league": r["league"], "home": r["home"], "away": r["away"],
            "date": pd.Timestamp(r["date"]).strftime("%Y-%m-%d"), "pick": pick,
            "odds": round(float(odds), 2), "prob": round(float(prob), 4)}


def add(track: pd.DataFrame, entries: list[dict], today: str | None = None) -> pd.DataFrame:
    """Add new suggestions. Each day's slips of each set are logged once, from the first run of that
    day, and only for that day: a second run must not add more slips and inflate the record."""
    have = set(track["ID"].astype(str))
    is_slip = track["Type"].astype(str).str.contains(" slip | acca ")
    set_of = lambda t: re.sub(r" \d+$", "", str(t))          # "Corners over acca 2" -> "Corners over acca"
    locked = set(zip(track.loc[is_slip, "Match day"].astype(str), track.loc[is_slip, "Type"].map(set_of)))
    new = []
    for e in entries:
        if e["ID"] in have:
            continue
        if " acca " in e["Type"] and ((e["Match day"], set_of(e["Type"])) in locked or (today and e["Match day"] != today)):
            continue
        new.append(e)
    if not new:
        return track
    add_df = pd.DataFrame(new, columns=COLS)
    return add_df if track.empty else pd.concat([track, add_df], ignore_index=True)


def entries_from(preds: pd.DataFrame, value: pd.DataFrame, sets, s: dict) -> list[dict]:
    """sets = (("Main acca", slips by day), ("Strong acca", ...), ("Banger acca", ...), ("Other acca", ...))"""
    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    out = []
    names = {"H": "Home", "D": "Draw", "A": "Away"}
    strong = preds[(preds[["p_h", "p_d", "p_a"]].max(axis=1) >= s["strong_threshold"]) & (preds.get("confidence", "") != "WEAK")]
    for i, r in strong.iterrows():
        k = int(np.argmax(r[["p_h", "p_d", "p_a"]].to_numpy(float)))
        pick = "HDA"[k]
        odds = r[["odds_h", "odds_d", "odds_a"]].iloc[k]
        if pd.isna(odds):
            continue                     # no odds yet: nothing to settle a bet on
        leg = _leg(r, pick, odds, r[["p_h", "p_d", "p_a"]].iloc[k])
        out.append({"ID": f"S|{leg['date']}|{r['league']}|{r['home']}|{r['away']}", "Added": now,
                    "Match day": leg["date"], "Type": "Strong pick",
                    "Bet": f"{r['home']} v {r['away']}: {names[pick]}", "Odds": leg["odds"],
                    "Model chance": leg["prob"], "Stake": 1.0, "Played": "", "Status": "pending",
                    "Legs": json.dumps([leg])})
    for i, v in value.iterrows():
        r = preds.loc[i]
        leg = _leg(r, v["bet"], v["odds"], v["prob"])
        out.append({"ID": f"V|{leg['date']}|{r['league']}|{r['home']}|{r['away']}|{v['bet']}", "Added": now,
                    "Match day": leg["date"], "Type": "Value bet",
                    "Bet": f"{r['home']} v {r['away']}: {names[v['bet']]}", "Odds": leg["odds"],
                    "Model chance": leg["prob"], "Stake": 1.0, "Played": "",
                    "Status": "pending", "Legs": json.dumps([leg])})
    for label, by_day in sets:
        for day, day_slips in by_day.items():
            for n, sl in enumerate(day_slips, 1):
                legs = [_leg(preds.loc[i], pick, odds, prob) for i, pick, prob, odds in sl["legs"]]
                marks = [" (price is an estimate)" if i in sl.get("est", ()) else "" for i, *_ in sl["legs"]]
                text = " | ".join(f"{l['home']} v {l['away']}: {pick_name(l['pick'])}{m}" for l, m in zip(legs, marks))
                key = "+".join(sorted(f"{l['league']}:{l['home']}:{l['pick']}" for l in legs))
                tag = label[0] if label in OLD_SETS else label    # the old sets keep their IDs: no double rows
                out.append({"ID": f"{tag}|{day}|{key}", "Added": now, "Match day": day,
                            "Type": f"{label} {n}", "Bet": text, "Odds": round(sl["odds"], 2),
                            "Model chance": round(sl["win_prob"], 4), "Stake": 1.0, "Played": "",
                            "Status": "pending", "Legs": json.dumps(legs)})
    return out


def settle(track: pd.DataFrame, results: pd.DataFrame) -> pd.DataFrame:
    if track.empty:
        return track
    recent = results[results["date"] >= results["date"].max() - pd.Timedelta(days=60)]
    def stats(r):
        get = lambda c: getattr(r, c, np.nan)
        return {"hc": get("hc"), "ac": get("ac"), "hk": get("hy") + get("hr"), "ak": get("ay") + get("ar"),
                "hs": get("hs"), "as_": get("as_")}

    lookup = {(r.league, r.home, r.away): (r.date, r.hg, r.ag, stats(r)) for r in recent.itertuples()}
    track = track.copy()
    for i, row in track[track["Status"] == "pending"].iterrows():
        try:
            legs = json.loads(row["Legs"])
        except Exception:
            continue
        outcome = "won"
        for l in legs:
            hit = lookup.get((l["league"], l["home"], l["away"]))
            if hit is None or abs((hit[0] - pd.Timestamp(l["date"])).days) > 4:
                outcome = "pending" if outcome != "lost" else "lost"
                continue
            won = leg_won(l["pick"], hit[1], hit[2], hit[3])
            if won is None:
                outcome = "pending" if outcome != "lost" else "lost"
            elif not won:
                outcome = "lost"
        if outcome == "pending" and pd.Timestamp(row["Match day"]) < pd.Timestamp.now() - pd.Timedelta(days=10):
            outcome = "void"          # postponed / not found
        track.at[i, "Status"] = outcome
        stake = float(row["Stake"]) if pd.notna(row["Stake"]) else 1.0
        if outcome == "won":
            track.at[i, "Return"] = round(stake * float(row["Odds"]), 2)
            track.at[i, "Profit"] = round(stake * (float(row["Odds"]) - 1), 2)
        elif outcome == "lost":
            track.at[i, "Return"], track.at[i, "Profit"] = 0.0, -stake
        elif outcome == "void":
            track.at[i, "Return"], track.at[i, "Profit"] = stake, 0.0
    return track


def summary(track: pd.DataFrame) -> pd.DataFrame:
    done = track[track["Status"].isin(["won", "lost"])].copy()
    rows = []
    if done.empty:
        return pd.DataFrame(columns=["Group", "Type", "Bets", "Won", "Hit rate", "Staked", "Profit", "ROI"])
    done["T"] = done["Type"].str.replace(r" \d+$", "", regex=True)
    done["Stake"] = pd.to_numeric(done["Stake"], errors="coerce").fillna(1.0)
    done["Profit"] = pd.to_numeric(done["Profit"], errors="coerce").fillna(0.0)
    for group, sub in (("All suggestions", done),
                       ("Only what I played", done[done["Played"].astype(str).str.upper().str.startswith("Y")])):
        for t, g in list(sub.groupby("T")) + [("TOTAL", sub)]:
            if g.empty:
                continue
            staked = g["Stake"].sum()
            rows.append({"Group": group, "Type": t, "Bets": len(g), "Won": int((g["Status"] == "won").sum()),
                         "Hit rate": (g["Status"] == "won").mean(), "Staked": round(staked, 2),
                         "Profit": round(g["Profit"].sum(), 2), "ROI": g["Profit"].sum() / staked if staked else 0})
    return pd.DataFrame(rows)


# the Results tab: how each list did, as if 1 unit was played on every bet (the Stake column is ignored,
# so old Kelly-size value bets count the same as everything else)
RESULT_ORDER = ["Picks acca", "1X2 acca", "Over 2.5 goals acca", "Over 8.5 corners acca", "Over 3.5 cards acca",
                "Shots over acca", "Mixed acca", "Strong pick", "Value bet", "Cup acca", "International acca", "Strong acca",
                "Banger acca", "Other acca", "Main acca"]
RESULT_NAMES = {"Picks acca": "My picks: 1X2 accas", "1X2 acca": "Banger accas: 1X2",
                "Over 2.5 goals acca": "Banger accas: Over 2.5", "Over 8.5 corners acca": "Banger accas: Over 8.5 corners",
                "Over 3.5 cards acca": "Banger accas: Over 3.5 cards", "Shots over acca": "Banger accas: shots",
                "Over 1.5 goals acca": "Banger accas: Over 1.5 (old)", "Cards over acca": "Banger accas: cards (old)",
                "Corners over acca": "Banger accas: corners (old)", "Mixed acca": "Mixed acca",
                "Strong pick": "Strong picks (singles)", "Value bet": "Value bets (draws)",
                "Strong acca": "Accas tab: Strong acca", "Banger acca": "Accas tab: Banger acca",
                "Other acca": "Accas tab: Other acca", "Main acca": "Accas tab: Main acca"}


def results_table(track, today=None) -> pd.DataFrame:
    cols = ["List", "This week", "Last week", "Won % (30 days)", "Profit 30 days (units)",
            "Profit since start (units)", "Verdict"]
    if track is None or len(track) == 0:
        return pd.DataFrame(columns=cols)
    d = track[track["Status"].isin(["won", "lost"])].copy()
    d["T"] = d["Type"].astype(str).str.replace(r" \d+$", "", regex=True)
    d = d[(d["T"] != "Value bet") | d["Bet"].astype(str).str.endswith(": Draw")]    # value bets are draws only now
    d["day"] = pd.to_datetime(d["Match day"], errors="coerce")
    d["won"] = d["Status"] == "won"
    d["u"] = np.where(d["won"], pd.to_numeric(d["Odds"], errors="coerce").fillna(1.0) - 1, -1.0)
    today = pd.Timestamp(today) if today is not None else pd.Timestamp.now(tz="UTC").tz_localize(None) + pd.Timedelta(hours=1)
    today = today.normalize()
    monday = today - pd.Timedelta(days=today.weekday())
    month = d[d["day"] > today - pd.Timedelta(days=30)]
    def won_of(g):
        return f"{int(g['won'].sum())} of {len(g)} won" if len(g) else "-"
    rows = []
    kinds = [t for t in RESULT_ORDER if t in set(month["T"])] + sorted(set(month["T"]) - set(RESULT_ORDER))
    for t in kinds:
        g, m = d[d["T"] == t], month[month["T"] == t]
        roi = m["u"].sum() / len(m)
        verdict = ("too few yet" if len(m) < 5 else "HOT" if roi >= 0.05 else "COLD, skip for now" if roi <= -0.15 else "OK")
        rows.append({"List": RESULT_NAMES.get(t, t),
                     "This week": won_of(g[g["day"] >= monday]),
                     "Last week": won_of(g[(g["day"] >= monday - pd.Timedelta(days=7)) & (g["day"] < monday)]),
                     "Won % (30 days)": float(m["won"].mean()), "Profit 30 days (units)": round(float(m["u"].sum()), 2),
                     "Profit since start (units)": round(float(g["u"].sum()), 2), "Verdict": verdict})
    return pd.DataFrame(rows, columns=cols)


STAT_WORD = {"C": "corners", "K": "cards", "S": "shots"}


def match_results(track, results, days: int = 7, today=None, label=None) -> pd.DataFrame:
    """The Results > Per match tab: every match this page suggested in the last days, once per pick,
    with the final score and WON / LOST, and the lists it was in."""
    cols = ["Date", "Home", "Away", "League", "Pick", "Odds", "Our %", "Score", "Result", "In"]
    if track is None or len(track) == 0:
        return pd.DataFrame(columns=cols)
    today = pd.Timestamp(today) if today is not None else pd.Timestamp.now(tz="UTC").tz_localize(None) + pd.Timedelta(hours=1)
    today = today.normalize()
    t = track.copy()
    t["T"] = t["Type"].astype(str).str.replace(r" \d+$", "", regex=True)
    t = t[(t["T"] != "Value bet") | t["Bet"].astype(str).str.endswith(": Draw")]
    day = pd.to_datetime(t["Match day"], errors="coerce")
    t = t[(day > today - pd.Timedelta(days=days)) & (day <= today)]
    lookup = {}
    if results is not None and len(results):
        for r in results[results["date"] >= today - pd.Timedelta(days=days + 5)].itertuples():
            get = lambda c: getattr(r, c, np.nan)
            lookup[(r.league, r.home, r.away)] = (r.date, r.hg, r.ag, {
                "hc": get("hc"), "ac": get("ac"), "hk": get("hy") + get("hr"), "ak": get("ay") + get("ar"),
                "hs": get("hs"), "as_": get("as_")})
    picks = {}
    for row in t.itertuples():
        try:
            legs = json.loads(row.Legs)
        except Exception:
            continue
        for l in legs:
            k = (l["date"], l["league"], l["home"], l["away"], l["pick"])
            p = picks.setdefault(k, {"odds": l.get("odds"), "prob": l.get("prob"), "in": []})
            name = RESULT_NAMES.get(row.T, row.T)
            if name not in p["in"]:
                p["in"].append(name)
    rows = []
    for (date, league, home, away, pick), p in picks.items():
        hit = lookup.get((league, home, away))
        if hit is not None and abs((hit[0] - pd.Timestamp(date)).days) > 4:
            hit = None
        score, result = "", "waiting"
        if hit is not None:
            score = f"{int(hit[1])}-{int(hit[2])}" if hit[1] == hit[1] and hit[2] == hit[2] else ""
            won = leg_won(pick, hit[1], hit[2], hit[3])
            if ":" in pick or pick in ("CH", "CA"):
                st = hit[3]
                kind = "C" if pick in ("CH", "CA") else pick[0]
                hx, ax = {"C": ("hc", "ac"), "K": ("hk", "ak"), "S": ("hs", "as_")}[kind]
                if st.get(hx) == st.get(hx) and st.get(ax) == st.get(ax):
                    score += f", {STAT_WORD[kind]} {int(st[hx])}-{int(st[ax])}"
            result = "WON" if won else "LOST" if won is not None else "no stats"
        elif pd.Timestamp(date) < today - pd.Timedelta(days=1):
            result = "no result yet"
        rows.append({"Date": pd.Timestamp(date).strftime("%a %d %b"), "_d": date, "Home": home, "Away": away,
                     "League": label(league) if label else league, "Pick": pick_name(pick), "Odds": p["odds"],
                     "Our %": p["prob"], "Score": score, "Result": result, "In": ", ".join(p["in"])})
    if not rows:
        return pd.DataFrame(columns=cols)
    out = pd.DataFrame(rows).sort_values(["_d", "Home"], ascending=[False, True], kind="mergesort")
    return out[cols].reset_index(drop=True)


def save(track: pd.DataFrame):
    track = track.sort_values(["Match day", "Type"], kind="mergesort")
    write_table(FILE, {"Bets": track, "Summary": summary(track)})
