"""Per-defender ratings: how well a defender sets himself up for off-ball runs.

Run:  python -m src.ratings   (after src.runs)
"""

import json
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from src import paths, style
from src.states import as_bool

# Config
REPORT_CSV = paths.OUTPUT_DIR / "defender_report.csv"
CARD_PATH = paths.FIG_DIR / "scouting_card.png"
CARD_PLAYER = "J. Courtney-Perkins"   # the defender shown on the scouting card

VIEW_DEG = 90
SITUATION = ("C(run_type) + C(phase) + C(third_start) + C(match_id)"
             " + def_runner_dist_m + def_speed_ms + def_goal_side")
CATEGORICAL = ["run_type", "phase", "third_start"]
MIN_LEVEL_N = 15            
SHRINK_RUNS = 10            
MIN_RUNS = 8                
MIN_COVER_RUNS = 4          
PER_RUNS = 10               
BLIND_SIDE_COST_M = 0.56    
SEED = 0                    


def load_runs(path=paths.RUNS_CSV):
    """Usable runs with the situation columns tidied for the expected-value models."""
    runs = pd.read_csv(path)
    runs = runs[runs.status == "ok"].rename(columns={"team_out_of_possession_phase_type": "phase"}).copy()
    runs["def_goal_side"] = as_bool(runs.def_goal_side).astype(float)
    for col in CATEGORICAL:
        runs[col] = runs[col].fillna("unknown").astype(str)
        counts = runs[col].value_counts()
        runs.loc[runs[col].isin(counts[counts < MIN_LEVEL_N].index), col] = "other"
    runs["runner_behind"] = (runs.ang_torso_to_runner >= VIEW_DEG).astype(float)
    runs["cover_sees"] = (runs.gscov_ang_torso_to_runner < VIEW_DEG).astype(float).where(as_bool(runs.gscov_has_pose))
    worst = runs[["ang_torso_to_ball", "ang_torso_to_runner"]].max(axis=1)
    runs["orientation_error"] = (worst - runs.ang_ball_vs_runner / 2).clip(lower=0)
    return runs


def player_lookup(match_ids):
    """Player id -> name, team, position, from each match's lineup file."""
    rows = []
    for match_id in match_ids:
        path = paths.OPENDATA_DIR / "data" / "matches" / str(match_id) / f"{match_id}_match.json"
        meta = json.loads(path.read_text())
        teams = {meta[side]["id"]: meta[side]["short_name"] for side in ("home_team", "away_team")}
        for p in meta["players"]:
            rows.append({"player_id": p["id"], "name": p["short_name"], "team": teams.get(p["team_id"]),
                         "position": p["player_role"]["acronym"]})
    return pd.DataFrame(rows).drop_duplicates("player_id").set_index("player_id")


def add_expected(runs):
    """Situation-only models: what an average defender would do in each run."""
    base = ["def_runner_dist_m", "def_speed_ms", "def_goal_side"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        marker = runs.dropna(subset=base + ["runner_behind", "orientation_error"])
        runs.loc[marker.index, "expected_behind"] = smf.logit(
            f"runner_behind ~ {SITUATION}", marker).fit(disp=0).predict(marker)
        runs.loc[marker.index, "expected_error"] = smf.ols(
            f"orientation_error ~ {SITUATION}", marker).fit().predict(marker)

        cover = runs[runs.runner_behind == 1].dropna(subset=base + ["cover_sees", "gscov_dist_m"])
        runs.loc[cover.index, "expected_cover"] = smf.logit(
            f"cover_sees ~ {SITUATION} + gscov_dist_m", cover).fit(disp=0).predict(cover)

    runs["shoulder_resid"] = runs.expected_behind - runs.runner_behind
    runs["angle_resid"] = runs.expected_error - runs.orientation_error
    runs["cover_resid"] = runs.cover_sees - runs.expected_cover
    return runs


def shrunk_mean(values):
    values = values.dropna()
    return values.sum() / (len(values) + SHRINK_RUNS)


def role_table(runs, id_column, rating_columns):
    data = runs.dropna(subset=[id_column])
    grouped = data.groupby(data[id_column].astype("int64"))
    return pd.DataFrame({name: fn(grouped) for name, fn in rating_columns.items()})


def defender_report(runs, players):
    marker = role_table(runs.dropna(subset=["shoulder_resid"]), "defender_id", {
        "runs_as_marker": lambda g: g.size(),
        "blind_side_rate": lambda g: g.runner_behind.mean(),
        "blind_side_expected": lambda g: g.expected_behind.mean(),
        "shoulder_control_per10": lambda g: g.shoulder_resid.apply(shrunk_mean) * PER_RUNS,
        "angle_deg": lambda g: g.orientation_error.mean(),
        "angle_expected_deg": lambda g: g.expected_error.mean(),
        "body_angle_better_deg": lambda g: g.angle_resid.apply(shrunk_mean),
    })
    marker["separation_saved_m_per10"] = marker.shoulder_control_per10 * BLIND_SIDE_COST_M
    cover = role_table(runs.dropna(subset=["cover_resid"]), "gscov_defender_id", {
        "blind_side_runs_covering": lambda g: g.size(),
        "cover_rate": lambda g: g.cover_sees.mean(),
        "cover_expected": lambda g: g.expected_cover.mean(),
        "cover_rate_per10": lambda g: g.cover_resid.apply(shrunk_mean) * PER_RUNS,
    })
    report = players.join(marker, how="inner").join(cover, how="left")
    return report.sort_values("shoulder_control_per10", ascending=False)


def scouting_card(report, name, path):
    """One defender among all defenders: a line per rating, everyone in grey, him in orange, better to the right."""
    style.apply()
    him, faded, ink, muted, good, bad = "#f47230", "#cfcfcf", "#191919", "#6b6b6b", "#2f8f4e", "#c8432b"
    row = report[report["name"] == name].iloc[0]
    rows = [("Keeps the runner in front", "shoulder_control_per10", "runs_as_marker", MIN_RUNS,
             f"{1 - row.blind_side_rate:.0%}  (average {1 - row.blind_side_expected:.0%})", row.runs_as_marker),
            ("Body shape", "body_angle_better_deg", "runs_as_marker", MIN_RUNS,
             f"{row.angle_deg:.0f}° off the ideal  (average {row.angle_expected_deg:.0f}°)", row.runs_as_marker),
            ("Picks up runners a teammate lost", "cover_rate_per10", "blind_side_runs_covering", MIN_COVER_RUNS,
             f"{row.cover_rate:.0%}  (average {row.cover_expected:.0%})" if pd.notna(row.cover_rate) else "no runs",
             row.blind_side_runs_covering)]

    fig, axes = plt.subplots(len(rows), 1, figsize=(9, 5))
    fig.subplots_adjust(left=0.02, right=0.98, top=0.74, bottom=0.08, hspace=1.3)
    fig.text(0.02, 0.99, row["name"], fontsize=16, color=ink, va="top")
    fig.text(0.02, 0.92, f"{row.team}  ·  {row.position}  ·  among {len(report)} defenders in the data",
             fontsize=9, color=muted, va="top")
    rng = np.random.default_rng(SEED)
    for ax, (title, column, n_column, min_runs, value_text, n_runs) in zip(axes, rows):
        others = report[(report[n_column] >= min_runs) & (report.index != row.name)][column].dropna()
        values = pd.concat([others, pd.Series([row[column]])]).dropna()
        reach = max(values.abs().max(), 1e-9) * 1.15
        ax.axhline(0, color="#eeeeee", lw=6, zorder=1)
        ax.axvline(0, color=muted, lw=1, ls=(0, (2, 2)), zorder=1)
        ax.scatter(others, rng.uniform(-0.25, 0.25, len(others)), s=30, color=faded, zorder=2)
        verdict_color, symbol, words = muted, "●", "About average"
        if pd.notna(row[column]):
            ax.scatter(row[column], 0, s=120, color=him, edgecolors="white", linewidths=1.5, zorder=3)
            if round(row[column], 1) != 0:
                verdict_color, symbol, words = (good, "▲", "Better") if row[column] > 0 else (bad, "▼", "Worse")
        ax.set_xlim(-reach, reach)
        ax.set_ylim(-0.6, 0.6)
        ax.axis("off")
        ax.text(-reach, 1.25, title, fontsize=11.5, color=ink, va="center")
        ax.text(-reach, 0.78, value_text, fontsize=9, color=muted, va="center")
        ax.text(reach, 1.25, f"{symbol} {words}", fontsize=10.5, color=verdict_color, va="center", ha="right")
        runs_text = f"{n_runs:.0f} run{'s' if n_runs != 1 else ''}" if pd.notna(n_runs) else ""
        ax.text(reach, 0.78, runs_text, fontsize=9, color=muted, va="center", ha="right")
    axes[-1].text(-axes[-1].get_xlim()[1], -1.1, "worse", fontsize=9, color=muted, va="center")
    axes[-1].text(0, -1.1, "average", fontsize=9, color=muted, va="center", ha="center")
    axes[-1].text(axes[-1].get_xlim()[1], -1.1, "better", fontsize=9, color=muted, va="center", ha="right")
    fig.text(0.02, -0.04, "Average: an average defender facing the same kind of runs. "
             "Two matches: a demonstration, not a ranking.", fontsize=style.NOTE_SIZE, color=muted)
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def run():
    runs = add_expected(load_runs())
    report = defender_report(runs, player_lookup(runs.match_id.unique()))
    pd.set_option("display.width", 200)

    shown = report[report.runs_as_marker >= MIN_RUNS]
    columns = ["name", "team", "position", "runs_as_marker", "shoulder_control_per10", "separation_saved_m_per10",
               "body_angle_better_deg", "blind_side_runs_covering", "cover_rate_per10"]
    print(f"Defenders with {MIN_RUNS}+ runs as marker, by shoulder control (positive = good):")
    print(pd.concat([shown.head(8), shown.tail(8)])[columns].round(2).to_string(index=False))

    report.round(4).to_csv(REPORT_CSV)
    card_player = CARD_PLAYER if (report["name"] == CARD_PLAYER).any() else shown.iloc[0]["name"]
    scouting_card(report, card_player, CARD_PATH)
    print(f"\nSaved {REPORT_CSV} and {CARD_PATH}")


if __name__ == "__main__":
    run()
