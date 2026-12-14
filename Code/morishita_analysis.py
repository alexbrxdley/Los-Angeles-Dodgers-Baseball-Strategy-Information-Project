"""
Shota Morishita 2026 NPB - Dodgers International BSI data exercise
Alex Bradley

What this does:
  1. loads the PA log and runs my QC checks (qc_checks.py)
  2. cleans the few values that can't be right (every change logged)
  3. builds the season statline and compares it to NPB's official line
  4. batted ball profile (EV / LA) vs 2026 MLB league averages + figures

Run:  python morishita_analysis.py
Everything gets saved to the output/ folder.
"""

import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Polygon

from qc_checks import BIP_RESULTS, EV_MAX, EV_MIN, HR_MIN_EV, load_pa_log, run_checks, summarize

HERE = os.path.dirname(os.path.abspath(__file__))   # so it works from any folder
DATA_FILE = os.path.join(HERE, "Morishita_2026_PA_Data.xlsx")
SCHEDULE_FILE = os.path.join(HERE, "hanshin_2026_schedule.csv")   # copied from NPB's 2026 monthly calendars
OUT = os.path.join(HERE, "output")
os.makedirs(OUT, exist_ok=True)

# NPB official 2026 line, https://npb.jp/bis/eng/players/43145157.html (pulled 12/9/2026)
# NPB's BB column already includes intentional walks
NPB_OFFICIAL = {"G": 143, "PA": 616, "AB": 521, "H": 152, "2B": 31, "3B": 1, "HR": 35,
                "BB": 71, "HBP": 20, "SO": 95, "SF": 4, "AVG": .292, "OBP": .394, "SLG": .557}

# 2026 MLB league averages from Baseball Savant, https://baseballsavant.mlb.com/league?season=2026
# Savant's GB/LD/FB/PU are by launch angle: GB < 10, LD 10-25, FB 25-50, PU > 50
MLB_2026 = {"Hard-hit% (95+ mph)": .386, "Barrel%": .077, "Sweet spot% (8-32)": .337,
            "Ground ball% (<10)": .424, "Line drive% (10-25)": .236, "Fly ball% (25-50)": .267,
            "Popup% (>50)": .073, "K%": 40700 / 183849, "BB%": 16337 / 183849,
            "Avg EV (mph)": 88.8, "Avg LA (deg)": 13.9}

EV, LA = "exit_velocity_mph", "launch_angle_deg"


# ------------------------------------------------------------------
# 1. load + QC
# ------------------------------------------------------------------
raw = load_pa_log(DATA_FILE)
schedule = pd.read_csv(SCHEDULE_FILE, parse_dates=["date"])

print("=== QC on the file as delivered ===")
issues = run_checks(raw, schedule)
summarize(issues)
issues.to_csv(f"{OUT}/qc_issues.csv", index=False)


# ------------------------------------------------------------------
# 2. cleaning
# I don't delete any plate appearances. A bad EV reading doesn't mean the PA
# didn't happen, so the result still counts toward the statline. I just blank
# out the bad tracking value and keep the original in ev_raw / la_raw.
# ------------------------------------------------------------------
def clean(df, schedule):
    df = df.copy()
    df["ev_raw"], df["la_raw"] = df[EV], df[LA]
    changes = []

    def change(i, col, new, reason):
        changes.append({"excel_row": df.at[i, "excel_row"], "game_date": df.at[i, "game_date"].date(),
                        "result": df.at[i, "result"], "column": col, "old_value": df.at[i, col],
                        "new_value": new, "reason": reason})
        df.at[i, col] = new

    bad_ev = df[EV].notna() & ~df[EV].between(EV_MIN, EV_MAX)
    soft_hr = (df["result"] == "home_run") & (df[EV] < HR_MIN_EV)
    for i in df.index[bad_ev | soft_hr]:
        why = "EV impossible" if bad_ev[i] else f"home run under {HR_MIN_EV} mph"
        change(i, EV, np.nan, why)
        # EV and LA come off the same tracking reading, so if one is junk I don't trust the other
        change(i, LA, np.nan, "same reading as the bad EV")

    # Oct 6 opponent: NPB's calendar has Hanshin vs Hiroshima that day, file says Yakult
    official_opp = df["game_date"].map(schedule.set_index("date")["opponent"])
    for i in df.index[official_opp.notna() & (official_opp != df["opponent"])]:
        change(i, "opponent", official_opp[i], "NPB 2026 calendar")

    # NOT changed, only flagged: the 6 "ground balls" hit at 26-55 degrees. could be a
    # label problem or an LA problem and I can't tell which without video

    return df, pd.DataFrame(changes)


df, changes = clean(raw, schedule)
changes.to_csv(f"{OUT}/changes_made.csv", index=False)
print(f"\n{len(changes)} cell changes, 0 rows deleted (see output/changes_made.csv)")


# ------------------------------------------------------------------
# 3. statline
# AB = PA - BB - HBP - SF - SH  (reached on error, FC and GDP count as AB)
# OBP = (H + BB + HBP) / (AB + BB + HBP + SF)
# K% and BB% are per PA, BB includes intentional walks (same as NPB / the dictionary)
# ------------------------------------------------------------------
def statline(df):
    r = df["result"]
    s = {"G": df["game_id"].nunique(), "PA": len(df)}
    s["1B"], s["2B"] = (r == "single").sum(), (r == "double").sum()
    s["3B"], s["HR"] = (r == "triple").sum(), (r == "home_run").sum()
    s["H"] = s["1B"] + s["2B"] + s["3B"] + s["HR"]
    s["BB"] = r.isin(["walk", "intent_walk"]).sum()
    s["HBP"], s["SO"] = (r == "hit_by_pitch").sum(), (r == "strikeout").sum()
    s["SF"], s["SH"] = (r == "sac_fly").sum(), (r == "sac_bunt").sum()
    s["AB"] = s["PA"] - s["BB"] - s["HBP"] - s["SF"] - s["SH"]
    tb = s["1B"] + 2 * s["2B"] + 3 * s["3B"] + 4 * s["HR"]
    s["AVG"] = s["H"] / s["AB"]
    s["OBP"] = (s["H"] + s["BB"] + s["HBP"]) / (s["AB"] + s["BB"] + s["HBP"] + s["SF"])
    s["SLG"] = tb / s["AB"]
    s["K%"], s["BB%"] = s["SO"] / s["PA"], s["BB"] / s["PA"]
    return s


def batted_ball(df):
    """Batted ball rates. EV/LA rates only use balls with a valid EV and LA ("tracked")."""
    bip = df[df["result"].isin(BIP_RESULTS)]
    t = bip.dropna(subset=[EV, LA])
    ev, la = t[EV], t[LA]
    return {
        "BIP": len(bip), "tracked": len(t),
        "Hard-hit% (95+ mph)": (ev >= 95).mean(),
        "GB% (file label)": (bip["batted_ball_type"] == "ground_ball").sum() / bip["batted_ball_type"].notna().sum(),
        "10-30 deg%": ((la >= 10) & (la < 30)).mean(),
        "30+ deg%": (la >= 30).mean(),
        "Barrel%": is_barrel(ev, la).mean(),
        "Sweet spot% (8-32)": la.between(8, 32).mean(),
        "Ground ball% (<10)": (la < 10).mean(),
        "Line drive% (10-25)": ((la >= 10) & (la < 25)).mean(),
        "Fly ball% (25-50)": ((la >= 25) & (la <= 50)).mean(),
        "Popup% (>50)": (la > 50).mean(),
        "Avg EV (mph)": ev.mean(), "Avg LA (deg)": la.mean(),
    }


def is_barrel(ev, la):
    # Statcast barrel zone from the MLB glossary: 98 mph needs 26-30 deg, 99 = 25-31,
    # 100 = 24-33, and it keeps widening until 116 mph = 8-50. I interpolate in between
    # (close approximation, Statcast's exact version also uses xBA/xSLG)
    ev, la = np.asarray(ev, float), np.asarray(la, float)
    low = np.interp(ev, [98, 99, 100, 116], [26, 25, 24, 8])
    high = np.interp(ev, [98, 99, 100, 116], [30, 31, 33, 50])
    return (ev >= 98) & (la >= low) & (la <= high)


me = statline(df)
bb = batted_ball(df)


def r3(x):
    # round rates to 3 places, leave counts as whole numbers (+ 0.0 gets rid of "-0.0")
    return round(x, 3) + 0.0 if isinstance(x, float) else x


official = dict(NPB_OFFICIAL, **{"K%": 95 / 616, "BB%": 71 / 616})
compare = pd.DataFrame([{"stat": k, "file": r3(me[k]), "NPB official": r3(v), "gap": r3(me[k] - v)}
                        for k, v in official.items()], dtype=object).set_index("stat")
compare.to_csv(f"{OUT}/statline_vs_npb.csv")

print("\n=== Statline (file) vs NPB official ===")
print(compare.to_string())
print(f"\nPA per game in file: {me['PA'] / me['G']:.2f},  missing PA per missing game: "
      f"{(616 - me['PA']) / (143 - me['G']):.2f}")
print(f"Hard-hit% {bb['Hard-hit% (95+ mph)']:.1%} ({bb['tracked']} tracked) | "
      f"GB% {bb['GB% (file label)']:.1%} ({bb['BIP']} BIP) | "
      f"10-30 {bb['10-30 deg%']:.1%} | 30+ {bb['30+ deg%']:.1%}")

# the file's labels vs FanGraphs' NPB batted ball split (2026: GB 39.9, LD 14.9, FB 45.2)
labels = df[df["result"].isin(BIP_RESULTS)]["batted_ball_type"].value_counts(normalize=True)
print("file labels:", labels.round(3).to_dict())


# ------------------------------------------------------------------
# options besides deleting - how much do the numbers move?
# ------------------------------------------------------------------
def kmh_version(raw):
    d, _ = clean(raw, schedule)
    fix = raw[EV] > EV_MAX
    conv = raw.loc[fix, EV] / 1.609344
    ok = conv[conv.between(EV_MIN, EV_MAX)].index   # 201 km/h = 124.9 mph, still impossible
    d.loc[ok, EV] = conv[ok].round(1)
    d.loc[ok, LA] = raw.loc[ok, LA]
    return d


minus_1 = df.copy()
minus_1[EV] = minus_1[EV] - 1     # what if NPB's cameras read 1 mph hot vs MLB?
dropped = df[~df["excel_row"].isin(changes.loc[changes["column"] == EV, "excel_row"])]

options = {
    "as delivered (keep bad values)": raw,
    "set bad values to missing (what I used)": df,
    "convert 3 high values from km/h": kmh_version(raw),
    "delete the 8 bad rows": dropped,
    "every EV 1 mph lower": minus_1,
}
rows = []
for name, d in options.items():
    s, b = statline(d), batted_ball(d)
    rows.append({"option": name, "PA": s["PA"], "HR": s["HR"], "SLG": round(s["SLG"], 3),
                 "tracked": b["tracked"], "Hard-hit%": round(b["Hard-hit% (95+ mph)"], 3),
                 "Barrel%": round(b["Barrel%"], 3), "30+ deg%": round(b["30+ deg%"], 3)})


def fill_missing(d, n=200, seed=7):
    """Fill every missing EV/LA by copying a tracked ball with the same result and
    batted_ball_type (same type only if fewer than 5 matches). Done n times and averaged.
    If the averages barely move, the missing balls probably aren't hiding a different hitter."""
    rng = np.random.default_rng(seed)
    bip = d[d["result"].isin(BIP_RESULTS)]
    known = bip.dropna(subset=[EV, LA])
    holes = bip[bip[EV].isna() | bip[LA].isna()]
    pools = []
    for _, r in holes.iterrows():
        p = known[(known["result"] == r["result"]) & (known["batted_ball_type"] == r["batted_ball_type"])]
        if len(p) < 5:
            p = known[known["batted_ball_type"] == r["batted_ball_type"]]
        pools.append(p[[EV, LA]].to_numpy())
    runs = []
    for _ in range(n):
        filled = d.copy()
        filled.loc[holes.index, [EV, LA]] = np.array([p[rng.integers(len(p))] for p in pools])
        runs.append(batted_ball(filled))
    return pd.DataFrame(runs).mean(), len(holes)


imp, n_holes = fill_missing(df)
rows.append({"option": f"fill the {n_holes} missing EV/LA from similar balls (avg of 200)",
             "PA": me["PA"], "HR": me["HR"], "SLG": round(me["SLG"], 3), "tracked": int(imp["tracked"]),
             "Hard-hit%": round(imp["Hard-hit% (95+ mph)"], 3), "Barrel%": round(imp["Barrel%"], 3),
             "30+ deg%": round(imp["30+ deg%"], 3)})
options_table = pd.DataFrame(rows)
options_table.to_csv(f"{OUT}/cleaning_options.csv", index=False)
print("\n=== Cleaning options ===")
print(options_table.to_string(index=False))


# ------------------------------------------------------------------
# 4. batted ball profile vs MLB
# 95% ranges by resampling whole games (PAs in the same game aren't independent)
# ------------------------------------------------------------------
bip = df[df["result"].isin(BIP_RESULTS)].dropna(subset=[EV, LA]).copy()
ev, la = bip[EV], bip[LA]
bip["hard"] = ev >= 95
bip["barrel"] = is_barrel(ev, la)
bip["swsp"] = la.between(8, 32)
bip["gb"], bip["ld"] = la < 10, (la >= 10) & (la < 25)
bip["fb"], bip["pu"] = (la >= 25) & (la <= 50), la > 50
bip["n"] = 1
per_game = bip.groupby("game_id")[["hard", "barrel", "swsp", "gb", "ld", "fb", "pu", "n"]].sum()
pa_game = df.groupby("game_id").agg(pa=("result", "size"),
                                    k=("result", lambda r: (r == "strikeout").sum()),
                                    bb=("result", lambda r: r.isin(["walk", "intent_walk"]).sum()))
per_game = pa_game.join(per_game).fillna(0)   # games with no tracking still count for K% / BB%

rng = np.random.default_rng(2026)
boot = []
for _ in range(2000):
    s = per_game.iloc[rng.integers(0, len(per_game), len(per_game))].sum()
    boot.append([s.hard / s.n, s.barrel / s.n, s.swsp / s.n, s.gb / s.n, s.ld / s.n,
                 s.fb / s.n, s.pu / s.n, s.k / s.pa, s.bb / s.pa])
names = ["Hard-hit% (95+ mph)", "Barrel%", "Sweet spot% (8-32)", "Ground ball% (<10)",
         "Line drive% (10-25)", "Fly ball% (25-50)", "Popup% (>50)", "K%", "BB%"]
lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)

mlb = pd.DataFrame({"Morishita": [bb[n] if n in bb else me[n] for n in names],
                    "low_95": lo, "high_95": hi,
                    "MLB_2026": [MLB_2026[n] for n in names]}, index=names)
mlb.loc["Avg EV (mph)"] = [bb["Avg EV (mph)"], np.nan, np.nan, MLB_2026["Avg EV (mph)"]]
mlb.loc["Avg LA (deg)"] = [bb["Avg LA (deg)"], np.nan, np.nan, MLB_2026["Avg LA (deg)"]]
mlb["diff"] = mlb["Morishita"] - mlb["MLB_2026"]
mlb.round(3).to_csv(f"{OUT}/batted_ball_vs_mlb.csv")
print("\n=== Morishita vs 2026 MLB ===")
print(mlb.round(3).to_string())


# a few things I wanted to look at for the scout section
def slash_on_contact(d):
    """hits / AB and SLG on a group of batted balls (sac flies aren't AB)"""
    ab = d[d["result"] != "sac_fly"]
    bases = ab["result"].map({"single": 1, "double": 2, "triple": 3, "home_run": 4}).fillna(0)
    hits = (bases > 0).sum()
    return hits, len(ab), bases.sum() / len(ab)


hr = bip[bip["result"] == "home_run"]
print(f"\ntracked HR: {len(hr)}, softest {hr[EV].min():.1f} mph")
groups = {
    "95+ mph, 10-30 deg": bip[(ev >= 95) & (la >= 10) & (la < 30)],
    "95+ mph, 30+ deg": bip[(ev >= 95) & (la >= 30)],
    "under 95, 30+ deg": bip[(ev < 95) & (la >= 30)],
    "under 95, under 10 deg": bip[(ev < 95) & (la < 10)],
}
for name, g in groups.items():
    h, ab, slg = slash_on_contact(g)
    print(f"{name:24s} n={len(g):3d}  {h}-for-{ab}  SLG {slg:.3f}")
weak_air_h, weak_air_ab, _ = slash_on_contact(groups["under 95, 30+ deg"])

all_bip = df[df["result"].isin(BIP_RESULTS)]
untracked = all_bip[EV].isna().groupby(all_bip["game_date"].dt.strftime("%m-%b")).mean()
print("\nshare of balls in play with no usable EV/LA, by month:")
print(untracked.round(2).to_string())

# are the untracked balls different from the tracked ones? compare what we still know
# about them (the result and the file's label). similar numbers = dropping them is less risky
hit_codes = ["single", "double", "triple", "home_run"]
side_by_side = (all_bip.assign(tracked=all_bip[EV].notna())
                .groupby("tracked")
                .agg(balls=("result", "size"),
                     hit_rate=("result", lambda r: r.isin(hit_codes).mean()),
                     hr_rate=("result", lambda r: (r == "home_run").mean()),
                     ground_ball_share=("batted_ball_type", lambda t: (t == "ground_ball").mean()))
                .rename(index={True: "tracked", False: "no EV/LA"}).round(3)
                .loc[["tracked", "no EV/LA"]])
side_by_side.to_csv(f"{OUT}/tracked_vs_untracked.csv")
print("\n=== tracked vs untracked balls in play ===")
print(side_by_side.to_string())


# ------------------------------------------------------------------
# figures
# ------------------------------------------------------------------
BLUE, ORANGE, AQUA, GRAY = "#257de0", "#f47230", "#00b894", "#b0b0b0"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

def draw_rates(ax, fs=9, title_fs=11, legend_y=-.33):
    """fig 1 - rates vs MLB. fs = font size (smaller for the side-by-side report version)"""
    k = fs / 9
    plot = mlb.loc[names[::-1]]
    y = np.arange(len(plot))
    ax.hlines(y, plot["low_95"] * 100, plot["high_95"] * 100, color=BLUE, alpha=.35, lw=6 * k)
    ax.scatter(plot["Morishita"] * 100, y, color=BLUE, s=55 * k ** 2, zorder=3, label="Morishita (bar = 95% range)")
    ax.scatter(plot["MLB_2026"] * 100, y, color=ORANGE, marker="D", s=45 * k ** 2, zorder=3, label="MLB 2026 average")
    for yi, (m, l) in enumerate(zip(plot["Morishita"], plot["MLB_2026"])):
        ax.text(62, yi, f"{m:.1%} vs {l:.1%}", va="center", fontsize=fs)
    ax.set_yticks(y)
    ax.set_yticklabels(plot.index)
    ax.set_xlim(0, 75)
    ax.set_xticks(range(0, 61, 10))
    ax.set_xlabel("% (batted ball rates use tracked balls, K% and BB% use PA)")
    ax.grid(axis="x", color="#e5e5e5")
    ax.legend(loc="lower center", bbox_to_anchor=(.42, legend_y), ncol=2, frameon=False, fontsize=fs)
    ax.set_title("Morishita 2026 vs MLB 2026 league average", fontsize=title_fs, loc="left")


def draw_ev_la(ax, fs=9, title_fs=11, legend_y=-.33):
    """fig 2 - every tracked ball, EV vs LA"""
    k = fs / 9
    evs = np.linspace(98, 120, 60)
    zone = list(zip(np.interp(evs, [98, 99, 100, 116], [26, 25, 24, 8]), evs)) + \
           list(zip(np.interp(evs, [98, 99, 100, 116], [30, 31, 33, 50]), evs))[::-1]
    ax.add_patch(Polygon(zone, closed=True, color=BLUE, alpha=.08, lw=0))
    ax.text(36, 116, "barrel zone", fontsize=fs - 1, color="#555555")
    ax.axvspan(30, 90, ymax=(95 - 30) / (122 - 30), color="#f2f2f2", zorder=0)
    ax.text(60, 41, f"30+ deg & under 95 mph:\n{weak_air_h}-for-{weak_air_ab}", ha="center", fontsize=fs - .5)
    ax.axhline(95, ls="--", color="#777777", lw=1)
    ax.text(-88, 96.5, "95 mph", fontsize=fs - 1, color="#555555")
    hit = bip["result"].isin(["single", "double", "triple"])
    is_hr = bip["result"] == "home_run"
    out = ~hit & ~is_hr
    ax.scatter(bip.loc[out, LA], bip.loc[out, EV], s=12 * k ** 2, color=GRAY, label=f"out / other ({out.sum()})")
    ax.scatter(bip.loc[hit, LA], bip.loc[hit, EV], s=16 * k ** 2, color=BLUE, edgecolor="white", lw=.4,
               label=f"1B / 2B / 3B ({hit.sum()})")
    ax.scatter(bip.loc[is_hr, LA], bip.loc[is_hr, EV], s=26 * k ** 2, color=AQUA, edgecolor="white", lw=.4,
               label=f"home run ({is_hr.sum()})")
    ax.set_xlim(-90, 90)
    ax.set_ylim(30, 122)
    ax.set_xlabel("Launch angle (degrees)")
    ax.set_ylabel("Exit velocity (mph)")
    ax.grid(color="#eeeeee")
    ax.legend(loc="lower center", bbox_to_anchor=(.5, legend_y), ncol=3, frameon=False, fontsize=fs)
    ax.set_title(f"Every tracked batted ball (n = {len(bip)})", fontsize=title_fs, loc="left")


for name, draw in [("fig1_rates_vs_mlb", draw_rates), ("fig2_ev_vs_la", draw_ev_la)]:
    fig, ax = plt.subplots(figsize=(6.6, 3.9))
    draw(ax)
    fig.tight_layout()
    fig.savefig(f"{OUT}/{name}.png", dpi=200)
    plt.close(fig)

# fig 3 - the same two charts side by side, sized to sit at full page width in the report
with plt.rc_context({"font.size": 7}):
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.4, 3.4))
    draw_rates(a, fs=6.3, title_fs=8, legend_y=-.36)
    draw_ev_la(b, fs=6.3, title_fs=8, legend_y=-.36)
    a.set_title("Morishita 2026 vs MLB 2026 average", fontsize=8, loc="left")
    fig.tight_layout(w_pad=1.5)
    fig.savefig(f"{OUT}/fig3_report_figure.png", dpi=250, bbox_inches="tight", pad_inches=.05)
    plt.close(fig)

print("\nDone. Tables and figures are in output/")
