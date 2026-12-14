"""Chapter 1: which way is the defender facing, and why tracking data alone is not enough.

Run:  python -m src.facing   (after src.runs)
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import paths, style
from src.study import CONTROLS, OUTCOMES, as_float, effect_row, fit, fmt, load_runs

# Config
OUTPUT_CSV = paths.OUTPUT_DIR / "facing_results.csv"
PROXY_FIG = paths.CHART_DIR / "proxy_error_by_speed.png"
LEVELS_FIG = paths.CHART_DIR / "effect_by_measurement_level.png"

PROXY_SPEED_BANDS = [0, 1, 2, 4, 6, 12]      # defender speed, m/s
PROXY_SPEED_LABELS = ["<1", "1-2", "2-4", "4-6", ">6"]
PROXY_BAD_DEG = 45                           # movement direction counted as "badly wrong"

LEVELS = {                                   # label -> in-view column
    "Movement direction\n(tracking only)": "velocity_in_view",
    "Torso\n(body shape)": "in_view",
    "Head\n(looking)": "head_in_view",
}
FALLBACK_SPEED_MS = 4                        # above this, movement direction matched the torso well
LEVEL_SPEED_BANDS = [0, 2, 4, 12]
LEVEL_SPEED_LABELS = ["<2 m/s", "2-4 m/s", ">4 m/s"]
BASE_COLUMNS = ["def_runner_dist_m", "def_goal_side", "def_speed_ms", "defender_id"]


def proxy_error_table(runs):
    bands = pd.cut(runs.def_speed_ms, PROXY_SPEED_BANDS, labels=PROXY_SPEED_LABELS, include_lowest=True)
    data = runs.assign(speed_band=bands).dropna(subset=["ang_velocity_vs_torso"])
    return data.groupby("speed_band", observed=True).ang_velocity_vs_torso.agg(
        n="size", median_error_deg="median", share_badly_wrong=lambda s: (s > PROXY_BAD_DEG).mean()).round(2)


def plot_proxy_error(table, path):
    fig, ax = plt.subplots(figsize=(7, 4))
    x = np.arange(len(table))
    ax.bar(x, table.median_error_deg, width=0.6, color=style.ATTACK)
    for xi, (err, n) in enumerate(zip(table.median_error_deg, table.n)):
        ax.text(xi, err + 1.5, f"{err:.0f}°\nn={n}", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(x, table.index.astype(str))
    ax.set_xlabel("Defender speed at run start (m/s)")
    ax.set_ylabel("Median error of movement direction (°)")
    ax.set_title("Movement direction against torso facing, by defender speed", fontsize=11, loc="left")
    ax.set_ylim(0, max(table.median_error_deg.max() * 1.3, 10))
    style.axis(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def add_level_columns(runs):
    for column in ["velocity_in_view", "head_in_view", "shoulder_check"]:
        runs[column] = as_float(runs[column])
    runs["speed_band"] = pd.cut(runs.def_speed_ms, LEVEL_SPEED_BANDS, labels=LEVEL_SPEED_LABELS, include_lowest=True)
    return runs


def adjusted_rows(name, data, term):
    rows = []
    data = data.dropna(subset=[term] + BASE_COLUMNS)
    for outcome, family in OUTCOMES.items():
        sample = data.dropna(subset=[outcome])
        try:
            result, converged = fit(sample, outcome, family, f"{term} + {CONTROLS}")
            rows.append({"check": name, "outcome": outcome, "n": len(sample), "share": sample[term].mean(),
                         "converged": converged, **effect_row(result, term, family)})
        except Exception as error:
            rows.append({"check": name, "outcome": outcome, "n": len(sample),
                         "note": f"fit failed: {type(error).__name__}"})
    return rows


def agreement_table(runs):
    rows = []
    for band, sub in [("all", runs)] + list(runs.groupby("speed_band", observed=True)):
        row = {"speed": band, "n": len(sub)}
        for label, column in (("movement", "velocity_in_view"), ("head", "head_in_view")):
            both = sub.dropna(subset=[column, "in_view"])
            row[f"{label}_agrees_with_torso"] = (both[column] == both.in_view).mean()
        rows.append(row)
    return pd.DataFrame(rows).round(2)


def level_effects(runs):
    common = runs.dropna(subset=list(LEVELS.values()))
    rows = []
    for label, column in LEVELS.items():
        rows += adjusted_rows(label, common, column)
    for band, sub in common.assign(fast=common.def_speed_ms >= FALLBACK_SPEED_MS).groupby("fast"):
        name = f"Movement direction, defender {'>=' if band else '<'} {FALLBACK_SPEED_MS} m/s"
        rows += adjusted_rows(name, sub, "velocity_in_view")
        rows += adjusted_rows(name.replace("Movement direction", "Torso"), sub, "in_view")
    return pd.DataFrame(rows)


def plot_levels(effects, path):
    reference = {"dangerous": 1.0, "separation_gain": 0.0}
    labels = {"dangerous": "Odds ratio, dangerous run", "separation_gain": "Separation gained by runner (m)"}
    fig, axes = plt.subplots(1, len(OUTCOMES), figsize=(10, 4))
    for ax, outcome in zip(np.atleast_1d(axes), OUTCOMES):
        block = effects[(effects.outcome == outcome) & effects.check.isin(LEVELS)].dropna(subset=["effect"])
        x = np.arange(len(block))
        ax.errorbar(x, block.effect, yerr=[block.effect - block.ci_low, block.ci_high - block.effect],
                    fmt="o", color=style.ATTACK, ecolor=style.MUTED, elinewidth=1, capsize=3, markersize=8)
        ax.axhline(reference[outcome], color=style.MUTED, linewidth=0.8, linestyle="--")
        ax.set_xticks(x, block.check, fontsize=9)
        ax.set_ylabel(labels[outcome])
        style.axis(ax)
    n = int(effects[effects.check.isin(LEVELS)].n.max())
    fig.suptitle(f"Effect of having ball and runner 'in view', measured three ways (same {n} runs, 95% CI)",
                 fontsize=11, x=0.02, ha="left")
    fig.text(0.02, 0.01, "Below the dashed line = better for the defending team.", fontsize=8, color=style.MUTED)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def shoulder_check_effects(runs):
    behind = runs[(runs.ang_torso_to_runner >= 90) & (runs.n_scan_frames >= 5)]
    return pd.DataFrame(adjusted_rows("Runner behind marker's torso: shoulder check", behind, "shoulder_check"))


def print_effects(effects):
    shown = effects.copy()
    shown["estimate"] = shown.apply(fmt, axis=1)
    shown["check"] = shown.check.str.replace("\n", " ")
    table = shown.pivot_table(index="check", columns="outcome", values="estimate", aggfunc="first", sort=False)
    first = shown.groupby("check", sort=False).first()
    table["n"] = first.n
    table["% in view / checked"] = (first.share * 100).round(0)
    print(table[list(OUTCOMES) + ["n", "% in view / checked"]].to_string())


def run():
    runs = add_level_columns(load_runs())
    pd.set_option("display.width", 160)
    print(f"{len(runs)} usable runs. Adjusted estimates; dangerous = odds ratio, separation_gain = metres.\n")

    print("1. Movement direction (tracking only) against torso facing, by defender speed")
    proxy = proxy_error_table(runs)
    print(proxy, "\n")
    plot_proxy_error(proxy, PROXY_FIG)

    print("2. How often movement and head agree with the torso on 'ball and runner in view'")
    print(agreement_table(runs).to_string(index=False))

    print("\n3. The in-view effect, measured at each level (below 1 / below 0 = helps the defence)")
    levels = level_effects(runs)
    print_effects(levels)
    plot_levels(levels, LEVELS_FIG)

    print("\n4. Does a shoulder check make up for a closed body shape?")
    checks = shoulder_check_effects(runs)
    print_effects(checks)

    pd.concat([levels.assign(part="levels"), checks.assign(part="shoulder_check")]).round(4).to_csv(
        OUTPUT_CSV, index=False)
    print(f"\nFigures saved to {paths.CHART_DIR}/, results to {OUTPUT_CSV}")


if __name__ == "__main__":
    run()
