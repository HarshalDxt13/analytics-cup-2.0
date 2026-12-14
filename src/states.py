"""Label each off-ball run by who has the runner in front of him when it starts."""

import numpy as np
import pandas as pd

# Config
VIEW_DEG = 90
STATES = ("marker has him", "rescued", "unseen")


def as_bool(series):
    """CSV round-trips turn booleans into strings; accept both."""
    return series.map({True: True, False: False, "True": True, "False": False}).fillna(False).astype(bool)


def label_states(runs, view_deg=VIEW_DEG, cover="gscov"):
    """State per run, or NaN where the marker or (when needed) the cover has no pose."""
    marker_ok = (runs.status == "ok") & runs.ang_torso_to_runner.notna()
    behind = runs.ang_torso_to_runner >= view_deg
    cover_known = as_bool(runs[f"{cover}_has_pose"]) & runs[f"{cover}_ang_torso_to_runner"].notna()
    cover_sees = runs[f"{cover}_ang_torso_to_runner"] < view_deg

    state = pd.Series(np.nan, index=runs.index, dtype=object)
    state[marker_ok & ~behind] = STATES[0]
    state[marker_ok & behind & cover_known & cover_sees] = STATES[1]
    state[marker_ok & behind & cover_known & ~cover_sees] = STATES[2]
    return state


def state_shares(runs, **kwargs):
    """Share of runs in each state, among runs where the state is known."""
    return label_states(runs, **kwargs).value_counts(normalize=True).reindex(STATES)
