"""Chapter 2: does the marker's body shape matter, and where is the line? (the shoulder, 90 degrees)

Run:  python -m src.shoulder   (after src.runs)
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import paths, style
from src.study import (CATEGORICAL, CONTROLS, OUTCOMES, LOW_POSE_ERROR_CM, add_threshold_columns,
                                  as_float, effect_row, fit, fmt, load_runs, runner_or_ball)

# Config
OUTPUT_CSV = paths.OUTPUT_DIR / "shoulder_results.csv"
BANDS_FIG = paths.CHART_DIR / "effect_by_angle_band.png"
RANK_FIG = paths.CHART_DIR / "effect_by_defender_rank.png"

TREATMENTS = ["in_view", "view_cost_30"]
BANDS = [0, 30, 60, 90, 120, 150, 180]
BAND_LABELS = ["0-30", "30-60", "60-90", "90-120", "120-150", "150-180"]
REFERENCE_BAND = "0-30"
MIN_BAND_RUNS = 10          
THRESHOLDS_DEG = [75, 105]
GRADIENT = [("1st\n(marker)", None), ("2nd\n(cover)", "rank2"), ("3rd", "rank3"), ("4th", "rank4")]


def samples(runs):
    return {"all runs": runs,
            "forward runs": runs[runs.run_group == "forward"],
            "short runs": runs[runs.run_group == "short"],
            f"all, pose error < {LOW_POSE_ERROR_CM} cm": runs[runs.pose_err_cm < LOW_POSE_ERROR_CM]}


def open_shape_effects(runs):
    rows = []
    for sample_name, sample in samples(runs).items():
        for outcome, family in OUTCOMES.items():
            for treatment in TREATMENTS:
                needed = [outcome, treatment, "defender_id", "def_runner_dist_m", "def_goal_side",
                          "def_speed_ms", "match_id"] + CATEGORICAL
                data = sample.dropna(subset=needed)
                for adjustment, rhs in (("raw", treatment), ("adjusted", f"{treatment} + {CONTROLS}")):
                    row = {"sample": sample_name, "outcome": outcome, "treatment": treatment,
                           "model": adjustment, "n": len(data), "n_defenders": data.defender_id.nunique(),
                           "scale": "odds ratio" if family == "logit" else "metres"}
                    try:
                        result, converged = fit(data, outcome, family, rhs)
                        row.update(effect_row(result, treatment, family), converged=converged)
                    except Exception as error:
                        row["note"] = f"fit failed: {type(error).__name__}"
                    rows.append(row)
    return pd.DataFrame(rows)


def print_open_shape(results):
    shown = results.copy()
    shown["estimate"] = shown.apply(fmt, axis=1)
    for (outcome, treatment), block in shown.groupby(["outcome", "treatment"], sort=False):
        print(f"\n{outcome} ~ {treatment}  ({block.scale.iloc[0]})")
        table = block.pivot(index="sample", columns="model", values="estimate")[["raw", "adjusted"]]
        table["n"] = block.groupby("sample").n.first()
        print(table.reindex(block["sample"].unique()).to_string())


def control_ladder(runs, outcome="separation_gain", treatment="in_view"):
    terms = [t.strip() for t in CONTROLS.split("+")]
    data = runs.dropna(subset=[outcome, treatment, "def_runner_dist_m", "def_goal_side", "def_speed_ms"])
    rows = []
    steps = [("raw", treatment)] + [(t, f"{treatment} + {t}") for t in terms]
    for label, rhs in steps + [("all controls", f"{treatment} + {CONTROLS}")]:
        result, _ = fit(data, outcome, "ols", rhs)
        low, high = result.conf_int().loc[treatment]
        rows.append({"added": label, "effect_m": result.params[treatment], "ci_low": low, "ci_high": high})
    balance = data.groupby(treatment)[["def_runner_dist_m", "def_goal_side", "def_speed_ms", outcome]].mean()
    return pd.DataFrame(rows).round(2), balance.round(2)


def band_effects(runs):
    data = runs.dropna(subset=["ang_torso_to_runner", "ang_torso_to_ball", "def_runner_dist_m", "def_speed_ms"])
    rows = []
    for target in ("runner", "ball"):
        term = f"C({target}_band, Treatment('{REFERENCE_BAND}'))"
        for outcome, family in OUTCOMES.items():
            result, _ = fit(data, outcome, family, f"{term} + {CONTROLS}")
            for label in BAND_LABELS:
                n = int((data[f"{target}_band"] == label).sum())
                if label == REFERENCE_BAND:
                    ref = 1.0 if family == "logit" else 0.0
                    rows.append({"target": target, "band": label, "outcome": outcome, "n": n,
                                 "effect": ref, "ci_low": ref, "ci_high": ref})
                    continue
                name = f"{term}[T.{label}]"
                if name in result.params:
                    rows.append({"target": target, "band": label, "outcome": outcome, "n": n,
                                 **effect_row(result, name, family)})
    return pd.DataFrame(rows)


def plot_bands(bands, path):
    block = bands[bands.outcome == "separation_gain"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, target in zip(axes, ("runner", "ball")):
        b = block[block.target == target].set_index("band").reindex(BAND_LABELS).dropna(subset=["effect"])
        b = b[b.n >= MIN_BAND_RUNS]
        x = np.arange(len(b))
        ax.errorbar(x, b.effect, yerr=[b.effect - b.ci_low, b.ci_high - b.effect], fmt="o",
                    color=style.ATTACK, ecolor=style.MUTED, elinewidth=1, capsize=3, markersize=7)
        ax.axhline(0, color=style.MUTED, linewidth=0.8, linestyle="--")
        ax.axvline(2.5, color=style.MUTED, linewidth=0.8, linestyle=":")
        ax.set_xticks(x, [f"{band}°\nn={int(n)}" for band, n in zip(b.index, b.n)], fontsize=8)
        ax.set_title(f"Angle from marker's torso facing to the {target}", fontsize=10, loc="left")
        style.axis(ax)
    axes[0].set_ylabel(f"Separation gained vs {REFERENCE_BAND}° band (m)")
    fig.suptitle("Where does body orientation start to cost? (adjusted, 95% CI)", fontsize=11, x=0.02, ha="left")
    fig.text(0.02, 0.01, "Dotted line = 90°, beyond it the target is behind the marker. "
             "Above zero = runner gains more.", fontsize=8, color=style.MUTED)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def add_check_columns(runs):
    for threshold in THRESHOLDS_DEG:
        runs[f"in_view_{threshold}"] = ((runs.ang_torso_to_ball < threshold)
                                        & (runs.ang_torso_to_runner < threshold)).astype(float)
    for _, prefix in GRADIENT[1:] + [("", "ns")]:
        runs[f"{prefix}_in_view"] = as_float(runs[f"{prefix}_in_view"])
        runs[f"{prefix}_has_pose"] = as_float(runs[f"{prefix}_has_pose"]).fillna(0.0) == 1.0
    return runs


def fit_terms(name, data, rhs, report):
    rows = []
    data = data.dropna(subset=report + ["def_runner_dist_m", "def_goal_side", "def_speed_ms"])
    for outcome, family in OUTCOMES.items():
        data_outcome = data.dropna(subset=[outcome])
        try:
            result, converged = fit(data_outcome, outcome, family, rhs)
        except Exception as error:
            rows.append({"check": name, "outcome": outcome, "note": f"fit failed: {type(error).__name__}"})
            continue
        for term in report:
            rows.append({"check": name, "term": term, "outcome": outcome, "n": len(data_outcome),
                         "share_in_view": data_outcome[term].mean(), "converged": converged,
                         **effect_row(result, term, family)})
    return rows


def other_choices(runs):
    second = runs[runs.rank2_has_pose]
    rows = fit_terms("main: assigned defender, 90°", runs, f"in_view + {CONTROLS}", ["in_view"])
    for threshold in THRESHOLDS_DEG:
        column = f"in_view_{threshold}"
        rows += fit_terms(f"threshold {threshold}°", runs, f"{column} + {CONTROLS}", [column])
    rows += fit_terms("nearest defender at run start", runs[runs.ns_has_pose],
                      f"ns_in_view + {CONTROLS}", ["ns_in_view"])
    rows += fit_terms("both in one model", second,
                      f"in_view + rank2_in_view + rank2_dist_m + {CONTROLS}", ["in_view", "rank2_in_view"])
    return pd.DataFrame(rows)


def by_defender_rank(runs):
    rows = []
    for label, prefix in GRADIENT:
        if prefix is None:
            data, rhs, term, dist = runs, f"in_view + {CONTROLS}", "in_view", "def_runner_dist_m"
        else:
            term, dist = f"{prefix}_in_view", f"{prefix}_dist_m"
            data, rhs = runs[runs[f"{prefix}_has_pose"]], f"{term} + {dist} + {CONTROLS}"
        for row in fit_terms(label, data.dropna(subset=[dist]), rhs, [term]):
            row["mean_dist_m"] = data[dist].mean()
            rows.append(row)
    return pd.DataFrame(rows)


def print_checks(results, extra_columns=()):
    shown = results.copy()
    shown["estimate"] = shown.apply(fmt, axis=1)
    shown["row"] = np.where(shown.check == "both in one model",
                            shown.check + " (" + shown.term.fillna("") + ")", shown.check.str.replace("\n", " "))
    table = shown.pivot_table(index="row", columns="outcome", values="estimate", aggfunc="first", sort=False)
    first = shown.groupby("row", sort=False).first()
    table["n"] = first.n
    table["% in view"] = (first.share_in_view * 100).round(0)
    for column in extra_columns:
        table[column] = first[column].round(1)
    print(table[list(OUTCOMES) + ["n", "% in view", *extra_columns]].to_string())


def plot_rank(gradient, path):
    reference = {"dangerous": 1.0, "separation_gain": 0.0}
    labels = {"dangerous": "Odds ratio, dangerous run", "separation_gain": "Separation gained by runner (m)"}
    fig, axes = plt.subplots(1, len(OUTCOMES), figsize=(10, 4))
    for ax, outcome in zip(np.atleast_1d(axes), OUTCOMES):
        block = gradient[gradient.outcome == outcome].dropna(subset=["effect"])
        x = np.arange(len(block))
        ax.errorbar(x, block.effect, yerr=[block.effect - block.ci_low, block.ci_high - block.effect],
                    fmt="o", color=style.ATTACK, ecolor=style.MUTED, elinewidth=1, capsize=3, markersize=8)
        ax.axhline(reference[outcome], color=style.MUTED, linewidth=0.8, linestyle="--")
        ax.set_xticks(x, [f"{c}\n~{d:.0f} m" for c, d in zip(block.check, block.mean_dist_m)], fontsize=9)
        ax.set_ylabel(labels[outcome])
        style.axis(ax)
    fig.suptitle("Effect of an open body shape, by defender's closeness to the run (95% CI)",
                 fontsize=11, x=0.02, ha="left")
    fig.text(0.02, 0.01, "Below the dashed line = better for the defending team. "
             "Distance = mean to runner at run start.", fontsize=8, color=style.MUTED)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def run():
    runs = load_runs()
    pd.set_option("display.width", 200)
    print(f"{len(runs)} runs, {runs.defender_id.nunique()} defenders. dangerous = odds ratio, "
          "separation_gain = metres.")
    print("in_view = ball and runner both within 90° of the marker's torso facing (below 1 / below 0 = helps "
          "the defence).\nview_cost_30 = per extra 30° of the larger angle (above 1 / above 0 = hurts).")

    print("\n1. Does an open body shape matter once position is accounted for?")
    open_shape = open_shape_effects(runs)
    print_open_shape(open_shape)
    ladder, balance = control_ladder(runs)
    print("\n   Which control moves the separation effect? (in_view, all runs, metres)")
    print(ladder.to_string(index=False))
    print("\n   How in-view (1) and not-in-view (0) runs differ")
    print(balance.to_string())

    print("\n2. Is it the runner or the ball getting behind the marker? (above 1 / above 0 = worse)")
    runs = add_threshold_columns(runs)
    print(f"   Runner behind the marker in {runs.runner_behind.mean():.0%} of runs, "
          f"ball behind in {runs.ball_behind.mean():.0%}.")
    which = runner_or_ball(runs)
    which["estimate"] = which.apply(fmt, axis=1)
    which["row"] = which.model + ": " + which.term
    print(which.pivot_table(index="row", columns="outcome", values="estimate", aggfunc="first",
                            sort=False).to_string())

    print(f"\n3. Effect by angle band, against the {REFERENCE_BAND} degree band")
    for target in ("runner", "ball"):
        runs[f"{target}_band"] = pd.cut(runs[f"ang_torso_to_{target}"], BANDS, labels=BAND_LABELS,
                                        include_lowest=True).astype(str)
    bands = band_effects(runs)
    bands["estimate"] = bands.apply(fmt, axis=1)
    for target in ("runner", "ball"):
        block = bands[bands.target == target]
        table = block.pivot(index="band", columns="outcome", values="estimate").reindex(BAND_LABELS)
        table["n"] = block.groupby("band").n.first().reindex(BAND_LABELS)
        table.loc[table.n < MIN_BAND_RUNS, list(OUTCOMES)] = f"too few runs (< {MIN_BAND_RUNS})"
        print(f"\n   Angle to the {target}:")
        print(table.to_string())
    plot_bands(bands, BANDS_FIG)

    runs = add_check_columns(runs)
    print("\n4. The open body shape result under other choices")
    choices = other_choices(runs)
    print_checks(choices)

    print("\n5. Does the effect fade with distance from the run? (marker, cover, then further defenders)")
    gradient = by_defender_rank(runs)
    print_checks(gradient, extra_columns=["mean_dist_m"])
    plot_rank(gradient, RANK_FIG)

    pd.concat([open_shape.assign(part="open_shape"), which.drop(columns="estimate").assign(part="runner_or_ball"),
               bands.drop(columns="estimate").assign(part="angle_bands"), choices.assign(part="other_choices"),
               gradient.assign(part="defender_rank")]).round(4).to_csv(OUTPUT_CSV, index=False)
    print(f"\nFigures saved to {paths.CHART_DIR}/, results to {OUTPUT_CSV}")


if __name__ == "__main__":
    run()
