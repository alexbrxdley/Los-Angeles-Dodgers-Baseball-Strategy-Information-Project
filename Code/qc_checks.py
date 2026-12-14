"""
qc_checks.py - data quality checks for a PA log delivery

I wrote these after going through the Morishita file by hand. Every check is
based on a problem I actually found (or something close to it), so they can be
run again on the next file that comes in.

Usage (any file with the same columns):
    python qc_checks.py new_file.xlsx
    python qc_checks.py new_file.xlsx hanshin_2026_schedule.csv   <- also checks dates/opponents

Output: qc_issues.csv, one row per problem with the Excel row number so it can
be looked up in the original file. Nothing in the data gets changed here.
"""

import re
import sys

import pandas as pd

# ---- rules ----
REQUIRED_COLS = ["pa_id", "game_id", "game_date", "pa_number", "inning", "inning_half",
                 "home_away", "opponent", "result", "batted_ball_type",
                 "exit_velocity_mph", "launch_angle_deg"]

# results where the ball was put in play (should have a type, EV and LA)
BIP_RESULTS = ["single", "double", "triple", "home_run", "field_out", "field_error",
               "fielders_choice", "fielders_choice_out", "grounded_into_double_play",
               "sac_fly", "sac_bunt"]
NO_CONTACT_RESULTS = ["strikeout", "walk", "intent_walk", "hit_by_pitch"]
BATTED_BALL_TYPES = ["ground_ball", "line_drive", "fly_ball", "popup"]

# Hanshin's possible opponents (CL + PL, no Hanshin)
NPB_TEAMS = ["Yomiuri Giants", "Yokohama DeNA BayStars", "Hiroshima Toyo Carp",
             "Tokyo Yakult Swallows", "Chunichi Dragons", "Orix Buffaloes",
             "Hokkaido Nippon-Ham Fighters", "Fukuoka SoftBank Hawks", "Chiba Lotte Marines",
             "Saitama Seibu Lions", "Tohoku Rakuten Golden Eagles"]

EV_MIN, EV_MAX = 15, 122   # mph. hardest ball ever tracked in MLB is ~122, so anything above is not real
HR_MIN_EV = 80             # a ball can't leave the park under ~80 mph
GB_MAX_LA = 25             # a "ground ball" launched above 25 degrees doesn't make sense
AIR_MIN_LA = 10            # same idea for fly balls / popups below 10 degrees
MAX_INNING = 12            # NPB regular season stops at 12 innings


def load_pa_log(path):
    # ids as text so nothing gets turned into a number / scientific notation
    df = pd.read_excel(path, sheet_name="PA Log", dtype={"pa_id": str, "game_id": str})
    df["game_date"] = pd.to_datetime(df["game_date"], errors="coerce")
    df["excel_row"] = df.index + 2   # +2 = header row + 1-based rows
    return df


def run_checks(df, schedule=None):
    issues = []

    def add(rows, check, severity, col=None, note=""):
        for _, r in rows.iterrows():
            issues.append({
                "excel_row": r.get("excel_row"),
                "game_date": r["game_date"].date() if pd.notna(r.get("game_date")) else None,
                "pa_id": r.get("pa_id"),
                "check": check,
                "severity": severity,
                "column": col,
                "value": r.get(col) if col else None,
                "note": note,
            })

    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        print("Missing columns, can't run the rest of the checks:", missing)
        return pd.DataFrame([{"check": "missing columns", "severity": "error", "note": str(missing)}])

    ev, la = df["exit_velocity_mph"], df["launch_angle_deg"]
    bip = df["result"].isin(BIP_RESULTS)

    # --- 1. structure ---
    add(df[df["pa_id"].duplicated(keep=False)], "duplicate pa_id", "error", "pa_id")
    add(df[df.duplicated(["game_id", "pa_number"], keep=False)],
        "same pa_number twice in a game", "error", "pa_number")

    # pa_number should go 1, 2, 3... inside each game
    for gid, g in df.groupby("game_id"):
        if sorted(g["pa_number"]) != list(range(1, len(g) + 1)):
            add(g, "pa_number not 1..n in game", "warning", "pa_number")

    # all ids should come from the same generator. most are UUID version 4,
    # so a different version usually means the row came from somewhere else
    version = df["pa_id"].astype(str).str.extract(r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-([0-9a-fA-F])")[0]
    if version.notna().any():   # skip if a future file doesn't use UUIDs at all
        main_version = version.mode()[0]
        add(df[version != main_version], "pa_id format different from rest of file", "warning", "pa_id",
            f"most ids are UUID v{main_version}")

    # one game = one date / opponent / home-away
    for col in ["game_date", "opponent", "home_away"]:
        bad_games = df.groupby("game_id")[col].nunique()
        add(df[df["game_id"].isin(bad_games[bad_games > 1].index)],
            f"game has more than one {col}", "error", col)

    # --- 2. allowed values ---
    add(df[~df["result"].isin(BIP_RESULTS + NO_CONTACT_RESULTS)], "unknown result code", "error", "result")
    add(df[df["batted_ball_type"].notna() & ~df["batted_ball_type"].isin(BATTED_BALL_TYPES)],
        "unknown batted_ball_type", "error", "batted_ball_type")
    add(df[~df["opponent"].isin(NPB_TEAMS)], "opponent not an NPB team", "error", "opponent")
    add(df[~df["inning"].between(1, MAX_INNING)], "inning out of range", "error", "inning")
    # Hanshin bats in the top when away, bottom when home
    away_bottom = (df["home_away"] == "Away") & (df["inning_half"] != "Top")
    home_top = (df["home_away"] == "Home") & (df["inning_half"] != "Bottom")
    add(df[away_bottom | home_top], "inning_half doesn't match home_away", "error", "inning_half")

    # --- 3. batted ball / tracking ---
    add(df[ev > EV_MAX], "exit velo impossible (too high)", "error", "exit_velocity_mph",
        f"over {EV_MAX} mph - maybe km/h? (divide by 1.609)")
    add(df[ev < EV_MIN], "exit velo impossible (zero/negative/too low)", "error", "exit_velocity_mph",
        f"under {EV_MIN} mph - looks like a placeholder")
    add(df[la.notna() & ~la.between(-90, 90)], "launch angle impossible", "error", "launch_angle_deg")
    add(df[(df["result"] == "home_run") & (ev < HR_MIN_EV)], "home run too soft", "error",
        "exit_velocity_mph", f"HR under {HR_MIN_EV} mph")
    add(df[~bip & (df["batted_ball_type"].notna() | ev.notna() | la.notna())],
        "tracking data on a non-contact PA", "error", "result")
    add(df[bip & df["batted_ball_type"].isna()], "ball in play has no batted_ball_type", "warning",
        "batted_ball_type")
    add(df[bip & (ev.isna() | la.isna())], "ball in play has no EV/LA", "info", "exit_velocity_mph")
    # EV and LA come from the same reading, so one without the other is a feed problem
    add(df[ev.notna() != la.notna()], "only one of EV / LA filled in", "warning", "exit_velocity_mph")
    # outcome vs label: a double play has to be on the ground, a sac fly can't be
    add(df[(df["result"] == "grounded_into_double_play") & df["batted_ball_type"].notna()
           & (df["batted_ball_type"] != "ground_ball")], "double play not labeled ground ball", "error",
        "batted_ball_type")
    add(df[(df["result"] == "sac_fly") & (df["batted_ball_type"] == "ground_ball")],
        "sac fly labeled ground ball", "error", "batted_ball_type")
    add(df[(df["batted_ball_type"] == "ground_ball") & (la > GB_MAX_LA)],
        "ground ball label but high launch angle", "warning", "launch_angle_deg")
    add(df[df["batted_ball_type"].isin(["fly_ball", "popup"]) & (la < AIR_MIN_LA)],
        "fly ball/popup label but low launch angle", "warning", "launch_angle_deg")

    # games where nothing at all got tracked (camera/feed down?) - one row per game
    tracked_per_game = df[bip].assign(t=ev.notna()).groupby("game_id")["t"].sum()
    for gid in tracked_per_game[tracked_per_game == 0].index:
        g = df[df["game_id"] == gid]
        issues.append({"excel_row": g["excel_row"].min(), "game_date": g["game_date"].iloc[0].date(),
                       "pa_id": None, "check": "no tracking for whole game", "severity": "info",
                       "column": "game_id", "value": gid,
                       "note": f"{(g['result'].isin(BIP_RESULTS)).sum()} balls in play, none tracked"})

    # --- 4. against the official schedule (optional) ---
    if schedule is not None:
        sched = schedule.copy()
        sched["date"] = pd.to_datetime(sched["date"])
        official_opp = df["game_date"].map(sched.set_index("date")["opponent"])
        add(df[official_opp.isna()], "date not on Hanshin schedule", "error", "game_date")
        wrong = official_opp.notna() & (official_opp != df["opponent"])
        for i in df.index[wrong]:
            add(df.loc[[i]], "opponent doesn't match NPB schedule", "error", "opponent",
                f"schedule says {official_opp[i]}")
        # whole games that are on the schedule but not in the file
        for _, s in sched[~sched["date"].isin(df["game_date"])].iterrows():
            issues.append({"excel_row": None, "game_date": s["date"].date(), "pa_id": None,
                           "check": "scheduled game missing from file", "severity": "error",
                           "column": None, "value": s["opponent"], "note": "whole game not in file"})

    out = pd.DataFrame(issues, columns=["excel_row", "game_date", "pa_id", "check", "severity",
                                        "column", "value", "note"])
    out["excel_row"] = out["excel_row"].astype("Int64")
    return out


def summarize(issues):
    if issues.empty:
        print("No issues found.")
        return
    summary = issues.groupby(["severity", "check"]).size().rename("rows").reset_index()
    order = {"error": 0, "warning": 1, "info": 2}
    summary = summary.sort_values("severity", key=lambda s: s.map(order))
    print(summary.to_string(index=False))


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("usage: python qc_checks.py file.xlsx [schedule.csv]")
        sys.exit()
    data = load_pa_log(sys.argv[1])
    sched = pd.read_csv(sys.argv[2]) if len(sys.argv) > 2 else None
    found = run_checks(data, sched)
    summarize(found)
    found.to_csv("qc_issues.csv", index=False)
    print(f"\n{len(found)} rows saved to qc_issues.csv")
    # exit code 1 if anything is an error, so this can stop an automated load
    sys.exit(1 if (found["severity"] == "error").any() else 0)
