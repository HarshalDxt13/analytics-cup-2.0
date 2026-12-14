"""Shared pieces of the study: loading runs, adjusted models, and the three states under different choices."""

import warnings

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from src import paths
from src import runs as builder

# Config
FORWARD_RUNS = ["run_ahead_of_the_ball", "behind", "overlap", "underlap",
                "cross_receiver", "pulling_half_space"]
SHORT_RUNS = ["coming_short", "dropping_off", "support", "pulling_wide"]

OUTCOMES = {"dangerous": "logit", "separation_gain": "ols"}
CONTROLS = ("def_runner_dist_m + def_goal_side + def_speed_ms"
            " + C(run_type) + C(third_start) + C(phase) + C(match_id)")
CATEGORICAL = ["run_type", "third_start", "phase"]
MIN_LEVEL_N = 15                  

VIEW_DEG = 90
STATE_TERM = "C(state, Treatment('marker has him'))"
LOW_POSE_ERROR_CM = 10
LINE_SCALE_M = 10


def as_float(series):
    return series.map({True: 1.0, False: 0.0, "True": 1.0, "False": 0.0})


def load_runs(path=paths.RUNS_CSV):
    """Usable runs, booleans as 0/1, run type grouped, category levels tidied for the models."""
    runs = pd.read_csv(path)
    runs = runs[runs.status == "ok"].copy()
    for col in ["targeted", "received", "dangerous", "ball_and_runner_in_view", "def_goal_side",
                "defender_is_nearest_at_start"]:
        runs[col] = as_float(runs[col])
    runs["run_group"] = np.select(
        [runs.run_type.isin(FORWARD_RUNS), runs.run_type.isin(SHORT_RUNS)], ["forward", "short"], default="other")
    runs = runs.rename(columns={"team_out_of_possession_phase_type": "phase"})
    runs["in_view"] = runs.ball_and_runner_in_view
    runs["view_cost_30"] = runs[["ang_torso_to_ball", "ang_torso_to_runner"]].max(axis=1) / 30
    for col in CATEGORICAL:
        runs[col] = runs[col].fillna("unknown").astype(str)
        counts = runs[col].value_counts()
        runs.loc[runs[col].isin(counts[counts < MIN_LEVEL_N].index), col] = "other"
    return runs


def add_events_columns(runs, columns):
    """Bring extra columns from SkillCorner's event file onto each run."""
    extra = []
    for match_id in runs.match_id.unique():
        events, _, _, _ = builder.load_match(int(match_id))
        extra.append(events[["event_id", *columns]].assign(match_id=match_id))
    return runs.merge(pd.concat(extra), on=["match_id", "event_id"], how="left")


def add_context(runs):
    runs = add_events_columns(runs, ["period"])
    runs["rank2_in_view"] = as_float(runs.rank2_in_view)
    runs["rank2_has_pose"] = as_float(runs.rank2_has_pose).fillna(0.0) == 1.0
    return runs


def add_line_height(runs):
    runs = add_events_columns(runs, ["last_defensive_line_height_start"])
    runs["line_height_10m"] = runs.last_defensive_line_height_start / LINE_SCALE_M
    return runs


def add_orientation_error(runs):
    """How far the defender is from the stance that splits ball and runner (0 = ideal)."""
    worst = runs[["ang_torso_to_ball", "ang_torso_to_runner"]].max(axis=1)
    runs["orientation_error"] = (worst - runs.ang_ball_vs_runner / 2).clip(lower=0)
    return runs


def pool_separating_levels(data, outcome):
    data = data.copy()
    for col in CATEGORICAL:
        rates = data.groupby(col)[outcome].mean()
        separating = rates[(rates == 0) | (rates == 1)].index
        if len(separating):
            data.loc[data[col].isin(separating), col] = data[col].value_counts().index[0]
    return data


def fit(data, outcome, family, rhs):
    """Logit or OLS with standard errors clustered by defender. Returns (result, converged)."""
    if family == "ols":
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = smf.ols(f"{outcome} ~ {rhs}", data).fit(
                cov_type="cluster", cov_kwds={"groups": data.defender_id})
        return result, True

    data = pool_separating_levels(data, outcome)
    model = smf.logit(f"{outcome} ~ {rhs}", data)
    options = {"cov_type": "cluster", "cov_kwds": {"groups": data.defender_id}, "disp": 0}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = model.fit(method="newton", maxiter=200, **options)
        if not result.mle_retvals["converged"]:
            result = model.fit(method="bfgs", maxiter=5000, **options)
    return result, bool(result.mle_retvals["converged"])


def effect_row(result, term, family):
    coef = result.params[term]
    low, high = result.conf_int().loc[term]
    if family == "logit":
        coef, low, high = np.exp([coef, low, high])
    return {"effect": coef, "ci_low": low, "ci_high": high, "p": result.pvalues[term]}


def fmt(r, digits=2):
    if pd.isna(r.get("effect")):
        return r.get("note") if isinstance(r.get("note"), str) else "failed"
    p = f" p={r.p:.3f}" if pd.notna(r.get("p")) else ""
    flag = "" if r.get("converged", True) in (True, 1.0) or pd.isna(r.get("converged")) else " NOT CONVERGED"
    return f"{r.effect:.{digits}f} [{r.ci_low:.{digits}f}, {r.ci_high:.{digits}f}]{p}{flag}"


def with_states(runs, marker_angle, cover_prefix, threshold=VIEW_DEG):
    """Runs where marker and cover have pose, labelled marker has him / rescued / unseen."""
    has_pose = as_float(runs[f"{cover_prefix}_has_pose"]).fillna(0.0) == 1.0
    data = runs[has_pose].dropna(subset=[marker_angle, f"{cover_prefix}_ang_torso_to_runner",
                                         f"{cover_prefix}_dist_m", "def_runner_dist_m", "def_speed_ms"]).copy()
    behind = data[marker_angle] >= threshold
    cover_sees = data[f"{cover_prefix}_ang_torso_to_runner"] < threshold
    data["state"] = "marker has him"
    data.loc[behind & cover_sees, "state"] = "rescued"
    data.loc[behind & ~cover_sees, "state"] = "unseen"
    data["cover_dist"] = data[f"{cover_prefix}_dist_m"]
    return data


def state_checks(runs):
    """The three-state result under every alternative choice, as (name, data) pairs."""
    main = with_states(runs, "ang_torso_to_runner", "gscov")
    yield "main: 90 deg, path marker, goal-side cover", main
    for threshold in (75, 105):
        yield f"threshold {threshold} deg", with_states(runs, "ang_torso_to_runner", "gscov", threshold)
    yield "marker = nearest at run start", with_states(runs, "ns_ang_torso_to_runner", "gscov")
    yield "cover = second-closest defender", with_states(runs, "ang_torso_to_runner", "rank2")
    yield "PLACEBO cover = third-closest defender", with_states(runs, "ang_torso_to_runner", "rank3")
    yield f"pose error < {LOW_POSE_ERROR_CM} cm", main[main.pose_err_cm < LOW_POSE_ERROR_CM]
    yield "forward runs only", main[main.run_group == "forward"]
    yield "short runs only", main[main.run_group == "short"]


def fit_states(name, data):
    """Cost of rescued and unseen against marker has him, for both outcomes."""
    rows = []
    for outcome, family in OUTCOMES.items():
        try:
            result, converged = fit(data, outcome, family, f"{STATE_TERM} + cover_dist + {CONTROLS}")
        except Exception as error:
            rows.append({"check": name, "outcome": outcome, "note": f"fit failed: {type(error).__name__}"})
            continue
        for state in ("rescued", "unseen"):
            term = f"{STATE_TERM}[T.{state}]"
            if term not in result.params:
                continue
            rows.append({"check": name, "state": state, "outcome": outcome, "n": len(data),
                         "share": (data.state == state).mean(), "converged": converged,
                         **effect_row(result, term, family)})
    return rows


def add_threshold_columns(runs, behind_deg=VIEW_DEG):
    runs["runner_behind"] = (runs.ang_torso_to_runner >= behind_deg).astype(float)
    runs["ball_behind"] = (runs.ang_torso_to_ball >= behind_deg).astype(float)
    return runs


def runner_or_ball(runs):
    """Is it the runner or the ball getting behind the marker that costs?"""
    data = runs.dropna(subset=["ang_torso_to_runner", "ang_torso_to_ball", "def_runner_dist_m", "def_speed_ms"])
    rows = []
    specs = [("runner behind, alone", "runner_behind", ["runner_behind"]),
             ("ball behind, alone", "ball_behind", ["ball_behind"]),
             ("both in one model", "runner_behind + ball_behind", ["runner_behind", "ball_behind"])]
    for name, terms, report in specs:
        for outcome, family in OUTCOMES.items():
            result, converged = fit(data, outcome, family, f"{terms} + {CONTROLS}")
            for term in report:
                rows.append({"model": name, "term": term, "outcome": outcome, "n": len(data),
                             "share": data[term].mean(), "converged": converged,
                             **effect_row(result, term, family)})
    return pd.DataFrame(rows)
