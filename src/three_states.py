"""Chapter 3: defending a run is a two-player job. Marker has him / rescued by the cover / unseen,
what each costs, whether it holds up, and where it matters most.

Run:  python -m src.three_states   (after src.runs)
"""

import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from src import paths, style
from src.ratings import player_lookup
from src.study import (CONTROLS, OUTCOMES, STATE_TERM, add_context, add_line_height, as_float,
                                  effect_row, fit, fit_states, fmt, load_runs, state_checks, with_states)

# Config
OUTPUT_CSV = paths.OUTPUT_DIR / "three_states_results.csv"
TEAM_CSV = paths.OUTPUT_DIR / "team_unseen_runs.csv"
BLOCKS_FIG = paths.CHART_DIR / "effect_by_defensive_block.png"

STATES = ["marker has him", "rescued", "unseen"]
TEAM_SITUATION = "C(run_type) + C(phase) + C(third_start) + C(match_id) + gscov_dist_m + def_runner_dist_m"

COVER_RULES = {
    "gscov": "main: nearest goal-side teammate",
    "corr": "nearest goal-side in runner's path",
    "back": "nearest goal-side back-line player",
    "last": "deepest goal-side on runner's side",
    "resp": "fastest to close on runner (observed)",
}
PHASES = {"low_block": "low block", "medium_block": "medium block", "high_block": "high block"}
PICKUP_BANDS = ["at run start", "within 1 s", "later or never"]

BLOCKS = ["low_block", "medium_block", "high_block"]
LINE_HEIGHTS_M = [20, 35, 50]
# Small subsets have too few dangerous runs for all category controls (the logit separates and blows up),
# so the danger model there uses numeric controls and match only.
SMALL_CONTROLS = "def_runner_dist_m + def_goal_side + def_speed_ms + C(match_id)"
MAX_PLAUSIBLE_ODDS_RATIO = 20


def stable(row, family):
    return family != "logit" or (1 / MAX_PLAUSIBLE_ODDS_RATIO < row["effect"] < MAX_PLAUSIBLE_ODDS_RATIO)


def show(results, index, extra=()):
    results = results.copy()
    results["estimate"] = results.apply(fmt, axis=1)
    table = results.pivot_table(index=index, columns="outcome", values="estimate", aggfunc="first", sort=False)
    first = results.groupby(index, sort=False).first()
    table["n"] = first.n
    for name, column in extra:
        table[name] = (first[column] * 100).round(0)
    return table[[c for c in list(OUTCOMES) + ["n"] + [name for name, _ in extra] if c in table]].to_string()


def cover_definition(runs):
    has_pose = as_float(runs.gscov_has_pose).fillna(0.0) == 1.0
    return pd.DataFrame([{
        "runs": len(runs),
        "goal-side cover found": runs.gscov_defender_id.notna().mean(),
        "goal-side cover has pose": has_pose.mean(),
        "same player as 2nd-closest": as_float(runs.gscov_is_rank2).mean(),
        "goal-side cover distance (m, median)": runs.gscov_dist_m.median(),
        "2nd-closest distance (m, median)": runs.rank2_dist_m.median(),
    }]).T.rename(columns={0: "value"})


def cover_vs_placebo(runs, threshold=90):
    both = (as_float(runs.gscov_has_pose).fillna(0.0) == 1.0) & (as_float(runs.rank3_has_pose).fillna(0.0) == 1.0)
    data = runs[both & (runs.ang_torso_to_runner >= threshold)].dropna(
        subset=["gscov_ang_torso_to_runner", "rank3_ang_torso_to_runner", "gscov_dist_m", "rank3_dist_m",
                "def_runner_dist_m", "def_speed_ms"]).copy()
    data["cover_sees"] = (data.gscov_ang_torso_to_runner < threshold).astype(float)
    data["placebo_sees"] = (data.rank3_ang_torso_to_runner < threshold).astype(float)
    rows = []
    for outcome, family in OUTCOMES.items():
        result, converged = fit(data, outcome, family,
                                f"cover_sees + placebo_sees + gscov_dist_m + rank3_dist_m + {CONTROLS}")
        for term in ("cover_sees", "placebo_sees"):
            rows.append({"check": term, "outcome": outcome, "n": len(data), "share": data[term].mean(),
                         "converged": converged, **effect_row(result, term, family)})
    return pd.DataFrame(rows)


def fit_terms(name, data, rhs, terms, small_logit=False):
    rows = []
    for outcome, family in OUTCOMES.items():
        formula = rhs if not (small_logit and family == "logit") else rhs.replace(CONTROLS, SMALL_CONTROLS)
        try:
            result, converged = fit(data.dropna(subset=[outcome]), outcome, family, formula)
        except Exception as error:
            rows.append({"check": name, "outcome": outcome, "note": f"fit failed: {type(error).__name__}"})
            continue
        for term, label in terms.items():
            if term not in result.params:
                continue
            row = {"check": name, "term": label, "outcome": outcome, "n": len(data), "converged": converged,
                   **effect_row(result, term, family)}
            rows.append(row if stable(row, family) else {**row, "effect": np.nan, "note": "unstable, too few events"})
    return rows


def rule_agreement(runs):
    rows = []
    for prefix, label in COVER_RULES.items():
        found = runs[f"{prefix}_defender_id"].notna()
        same = found if prefix == "gscov" else as_float(runs.get(f"{prefix}_is_gscov",
                                                                 pd.Series(False, runs.index))) == 1
        rows.append({"cover rule": label, "found": found.mean(), "same as main": same.mean(),
                     "has pose": (as_float(runs[f"{prefix}_has_pose"]).fillna(0) == 1).mean(),
                     "median distance (m)": runs[f"{prefix}_dist_m"].median()})
    return pd.DataFrame(rows)


def cover_rules(runs):
    rows = []
    for prefix, label in COVER_RULES.items():
        rows += fit_states(label, with_states(runs, "ang_torso_to_runner", prefix))
    return pd.DataFrame(rows)


def by_phase(main):
    main = main.assign(phase_group=main.phase.map(PHASES).fillna("transition and other"))
    terms = {f"{STATE_TERM}[T.{s}]": s for s in ("rescued", "unseen")}
    rhs = f"{STATE_TERM} + cover_dist + {CONTROLS.replace(' + C(phase)', '')}"
    rows = []
    for group in list(PHASES.values()) + ["transition and other"]:
        rows += fit_terms(group, main[main.phase_group == group], rhs, terms, small_logit=True)
    return pd.DataFrame(rows)


def during_run(main):
    main = main.copy()
    tracked = main.track_samples.fillna(0) >= 3
    band = np.where(main.pickup_time_s <= 0, PICKUP_BANDS[0],
                    np.where(main.pickup_time_s <= 1.0, PICKUP_BANDS[1], PICKUP_BANDS[2]))
    main["pickup_band"] = pd.Series(band, index=main.index).where(tracked & main.pickup_time_s.notna())
    main["handover"] = as_float(main.handover)
    crosstab = pd.crosstab(main.state, main.pickup_band, normalize="index").reindex(
        index=STATES, columns=PICKUP_BANDS)

    data = main.dropna(subset=["pickup_band"])
    term = f"C(pickup_band, Treatment('{PICKUP_BANDS[0]}'))"
    rows = fit_terms("all runs", data, f"{term} + cover_dist + {CONTROLS}",
                     {f"{term}[T.{b}]": b for b in PICKUP_BANDS[1:]})
    unseen = data[data.state == "unseen"].copy()
    unseen["picked_up_1s"] = (unseen.pickup_band == PICKUP_BANDS[1]).astype(float)
    rows += fit_terms("unseen at start", unseen, f"picked_up_1s + cover_dist + {CONTROLS}",
                      {"picked_up_1s": "picked up within 1 s"}, small_logit=True)
    share = data.dropna(subset=["unseen_share_1s"])
    rows += fit_terms("all runs", share, f"unseen_share_1s + cover_dist + {CONTROLS}",
                      {"unseen_share_1s": "unseen for the whole first second (vs none of it)"})

    handed = main.dropna(subset=["handover"])
    handover_rows = fit_terms("all runs", handed, f"handover + C(state) + cover_dist + {CONTROLS}",
                              {"handover": "handed over during the run"})
    handover_share = handed.groupby("state").handover.mean().reindex(STATES)
    return crosstab, pd.DataFrame(rows), handover_share, pd.DataFrame(handover_rows)


def by_block(runs):
    rows = []
    for block in BLOCKS:
        data = runs[runs.phase == block].dropna(subset=["in_view", "def_runner_dist_m", "def_speed_ms"])
        for outcome, family in OUTCOMES.items():
            sample = data.dropna(subset=[outcome])
            controls = SMALL_CONTROLS if family == "logit" else CONTROLS.replace(" + C(phase)", "")
            row = {"block": block, "outcome": outcome, "n": len(sample)}
            try:
                result, converged = fit(sample, outcome, family, f"in_view + {controls}")
                effect = effect_row(result, "in_view", family)
                row.update(share_in_view=sample.in_view.mean(), converged=converged,
                           line_height_m=sample.last_defensive_line_height_start.median())
                rows.append({**row, **effect} if stable(effect, family) else {**row, "note": "unstable fit, too few events"})
            except Exception as error:
                rows.append({**row, "note": f"fit failed: {type(error).__name__}"})
    return pd.DataFrame(rows)


def by_line_height(runs):
    data = runs.dropna(subset=["in_view", "line_height_10m", "def_runner_dist_m", "def_speed_ms"])
    interaction = "in_view:line_height_10m"
    rows = []
    for outcome, family in OUTCOMES.items():
        sample = data.dropna(subset=[outcome])
        result, converged = fit(sample, outcome, family, f"in_view * line_height_10m + {CONTROLS}")
        cov = result.cov_params()
        for height in LINE_HEIGHTS_M:
            h = height / 10
            estimate = result.params["in_view"] + h * result.params[interaction]
            se = np.sqrt(cov.loc["in_view", "in_view"] + h ** 2 * cov.loc[interaction, interaction]
                         + 2 * h * cov.loc["in_view", interaction])
            low, high = estimate - 1.96 * se, estimate + 1.96 * se
            if family == "logit":
                estimate, low, high = np.exp([estimate, low, high])
            rows.append({"outcome": outcome, "line_height_m": height, "effect": estimate,
                         "ci_low": low, "ci_high": high, "n": len(sample), "converged": converged})
        rows.append({"outcome": outcome, "line_height_m": "interaction per 10 m", "n": len(sample),
                     "converged": converged, **effect_row(result, interaction, family)})
    return pd.DataFrame(rows)


def plot_blocks(blocks, path):
    reference = {"dangerous": 1.0, "separation_gain": 0.0}
    labels = {"dangerous": "Odds ratio, dangerous run", "separation_gain": "Separation gained by runner (m)"}
    fig, axes = plt.subplots(1, len(OUTCOMES), figsize=(10, 4))
    for ax, outcome in zip(np.atleast_1d(axes), OUTCOMES):
        block = blocks[blocks.outcome == outcome].dropna(subset=["effect"])
        x = np.arange(len(block))
        ax.errorbar(x, block.effect, yerr=[block.effect - block.ci_low, block.ci_high - block.effect],
                    fmt="o", color=style.ATTACK, ecolor=style.MUTED, elinewidth=1, capsize=3, markersize=8)
        ax.axhline(reference[outcome], color=style.MUTED, linewidth=0.8, linestyle="--")
        ax.set_xticks(x, [f"{b.replace('_', ' ').capitalize()}\nline ~{h:.0f} m, n={n}"
                          for b, h, n in zip(block.block, block.line_height_m, block.n)], fontsize=9)
        ax.set_ylabel(labels[outcome])
        style.axis(ax)
    fig.suptitle("Effect of an open body shape by defensive block (95% CI)", fontsize=11, x=0.02, ha="left")
    fig.text(0.02, 0.01, "Below the dashed line = better for the defending team. "
             "Line = median height of the last defensive line from own goal.", fontsize=8, color=style.MUTED)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def team_report(main, players):
    data = main.assign(is_unseen=(main.state == "unseen").astype(float))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        data["expected_unseen"] = smf.logit(f"is_unseen ~ {TEAM_SITUATION}", data).fit(disp=0).predict(data)
    data["team"] = data.defender_id.astype("int64").map(players.team)
    grouped = data.groupby("team")
    return pd.DataFrame({"runs": grouped.size(), "unseen_rate": grouped.is_unseen.mean(),
                         "expected_unseen": grouped.expected_unseen.mean(),
                         "unseen_above_exp": (grouped.is_unseen.mean() - grouped.expected_unseen.mean())}
                        ).sort_values("unseen_above_exp")


def run():
    runs = add_context(load_runs())
    main = with_states(runs, "ang_torso_to_runner", "gscov")
    pd.set_option("display.width", 220)
    print("Adjusted, against 'marker has him'. dangerous = odds ratio, separation_gain = metres.\n")

    print("1. The cover: marker's nearest teammate between the runner and goal")
    print(cover_definition(runs).round(2).to_string())

    print("\n2. What each state costs")
    shares = main.state.value_counts(normalize=True).reindex(STATES)
    print("   Share of runs: " + ", ".join(f"{s} {shares.get(s, 0):.0%}" for s in STATES))
    checks = pd.DataFrame([row for name, data in state_checks(runs) for row in fit_states(name, data)])
    print(show(checks[checks.check == checks.check.iloc[0]], "state"))

    print("\n3. Does it hold up? The same comparison under every other choice")
    for state in ("rescued", "unseen"):
        print(f"\n   {state.upper()}")
        print(show(checks[checks.state == state], "check", extra=[(f"% {state}", "share")]))

    print("\n4. Cover against placebo: blind-side runs only, both in one model "
          "(below 1 / below 0 = that defender having the runner in front helps)")
    placebo = cover_vs_placebo(runs)
    print(show(placebo, "check", extra=[("% sees runner", "share")]))

    print("\n5. Other ways of choosing the cover")
    print(rule_agreement(runs).round(2).to_string(index=False))
    rules = cover_rules(runs)
    for state in ("rescued", "unseen"):
        print(f"\n   {state.upper()} with each cover rule")
        print(show(rules[rules.state == state], "check"))

    print("\n6. By defensive phase (danger uses fewer controls in these subsets)")
    phases = by_phase(main)
    for state in ("rescued", "unseen"):
        print(f"\n   {state.upper()}")
        print(show(phases[phases.term == state], "check"))

    print("\n7. During the run: when is the runner first in front of someone responsible? "
          "(share of runs, by state at run start)")
    crosstab, pickup, handover_share, handovers = during_run(main)
    print(crosstab.round(2).to_string())
    pickup["row"] = pickup.check + ": " + pickup.term
    print("\n   What being picked up later costs")
    print(show(pickup, "row"))
    print("\n   Handovers (defender nearest the runner at the end is not the marker), share by state: "
          + ", ".join(f"{s} {v:.0%}" for s, v in handover_share.items()))
    handovers["row"] = handovers.check + ": " + handovers.term
    print(show(handovers, "row"))

    print("\n8. Where it matters most: the open body shape effect by defensive block and line height")
    line_runs = add_line_height(load_runs())
    blocks = by_block(line_runs)
    blocks["estimate"] = blocks.apply(fmt, axis=1)
    table = blocks.pivot(index="block", columns="outcome", values="estimate").reindex(BLOCKS)
    first = blocks.groupby("block").first().reindex(BLOCKS)
    table["n"], table["% in view"] = first.n, (first.share_in_view * 100).round(0)
    table["median line (m)"] = first.line_height_m.round(0)
    print(table[list(OUTCOMES) + ["n", "% in view", "median line (m)"]].to_string())
    plot_blocks(blocks, BLOCKS_FIG)
    heights = by_line_height(line_runs)
    heights["estimate"] = heights.apply(fmt, axis=1)
    print("\n   At different line heights (m from own goal)")
    print(heights.pivot(index="line_height_m", columns="outcome", values="estimate").to_string())

    print("\n9. Unseen runs per defending team, against expected (four teams: a talking point, not a ranking)")
    teams = team_report(main, player_lookup(runs.match_id.unique()))
    print(teams.round(3).to_string())

    pd.concat([checks.assign(part="checks"), placebo.assign(part="placebo"), rules.assign(part="cover_rules"),
               phases.assign(part="phase"), pickup.assign(part="pickup"), handovers.assign(part="handover"),
               blocks.drop(columns="estimate").assign(part="by_block"),
               heights.drop(columns="estimate").assign(part="line_height")]).round(4).to_csv(OUTPUT_CSV, index=False)
    teams.round(4).to_csv(TEAM_CSV)
    print(f"\nFigure saved to {BLOCKS_FIG}, results to {OUTPUT_CSV} and {TEAM_CSV}")


if __name__ == "__main__":
    run()
