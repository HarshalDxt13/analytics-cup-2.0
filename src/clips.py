"""Clip list: every run where neither the marker nor the cover had the runner in front of him. 
Run:  python -m src.clips   (after src.runs)"""

import pandas as pd

from src import paths
from src.ratings import player_lookup
from src.states import label_states

# Config
CLIPS_CSV = paths.OUTPUT_DIR / "unseen_runs_clip_list.csv"
STATE = "unseen"            
EVENT_COLUMNS = ["event_id", "period", "time_start", "player_name", "team_shortname", "event_subtype"]
RUN_NAMES = {"cross_receiver": "run into the box for a cross", "run_ahead_of_the_ball": "run beyond the ball",
             "behind": "run in behind", "support": "support run", "coming_short": "coming short",
             "dropping_off": "dropping off", "pulling_wide": "run out wide", "overlap": "overlapping run",
             "underlap": "underlapping run", "pulling_half_space": "run into the half-space"}


def load_events(match_id):
    path = paths.OPENDATA_DIR / "data" / "matches" / str(match_id) / f"{match_id}_dynamic_events.csv"
    events = pd.read_csv(path, usecols=EVENT_COLUMNS, low_memory=False)
    events["event_id"] = events.event_id.astype(str)
    return events.assign(match_id=match_id)


def clip_list(runs, state=STATE):
    runs = runs.assign(state=label_states(runs), event_id=runs.event_id.astype(str))
    picked = runs[runs.state == state]
    events = pd.concat([load_events(m) for m in picked.match_id.unique()])
    names = player_lookup(runs.match_id.unique()).name
    as_name = lambda ids: ids.map(lambda i: names.get(int(i)) if pd.notna(i) else None)

    clips = picked.merge(events, on=["match_id", "event_id"], how="left")
    return pd.DataFrame({
        "match_id": clips.match_id,
        "half": clips.period,
        "clock": clips.time_start.str.split(".").str[0],
        "attacking_team": clips.team_shortname,
        "runner": clips.player_name,
        "run": clips.event_subtype.map(RUN_NAMES).fillna(clips.event_subtype),
        "marker": as_name(clips.defender_id),
        "cover": as_name(clips.gscov_defender_id),
        "space_gained_m": clips.separation_gain.round(1),
        "dangerous": clips.dangerous.astype(str).map({"True": "yes", "False": "no"}),
    }).sort_values(["match_id", "half", "clock"])


def run():
    clips = clip_list(pd.read_csv(paths.RUNS_CSV))
    clips.to_csv(CLIPS_CSV, index=False)
    pd.set_option("display.width", 200)
    print(f"{len(clips)} {STATE} runs, {(clips.dangerous == 'yes').sum()} of them dangerous. First ten:")
    print(clips.head(10).to_string(index=False))
    print(f"\nSaved {CLIPS_CSV}")


if __name__ == "__main__":
    run()
