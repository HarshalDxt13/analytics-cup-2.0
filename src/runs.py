"""Build one row per off-ball run with the nearest defender's body orientation.

Run:  python -m src.runs   (after src.get_data)
"""

import gzip
import json
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from src import orientation as po
from src import paths

# Config
OPENDATA_DIR = paths.OPENDATA_DIR         
POSE_DIR = paths.POSE_DIR                 
MATCH_IDS = [1925299, 1996435]             
OUTPUT_CSV = paths.RUNS_CSV

EVENT_TYPE = "off_ball_run"
POSE_PER_TRACKING_FRAME = 2.5              
POSE_FPS = 25
SMOOTH_HALF_WINDOW = 5                     
VELOCITY_HALF_WINDOW = 10                  
VIEW_HALF_ANGLE_DEG = 90                   
EXCLUDE_GOALKEEPERS = True
ASSIGN_WINDOW = 25                         
ASSIGN_STEP = 5                            
COMPARISON_RANKS = [2, 3, 4]              
SCAN_WINDOW = 50                           
SCAN_STEP = 5                              
HEAD_CHECK_DEG = 45                       
CORRIDOR_HALF_WIDTH_M = 8                  
BACK_LINE_ROLES = {"Central Defender", "Full Back"}   
TRACK_STEP = 5                             
TRACK_MAX = 75                             

OUTCOME_COLUMNS = [
    "separation_start", "separation_end", "separation_gain",
    "targeted", "received", "dangerous",
    "delta_to_last_defensive_line_gain", "duration", "speed_avg",
    "team_out_of_possession_phase_type", "third_start", "channel_start",
]

FRAME_PREFIX = re.compile(rb'\{"frame":\s*(\d+)')


def iter_pose_lines(path):
    """Yield raw JSON lines from a .jsonl, .jsonl.gz or .jsonl.zip pose file."""
    path = Path(path)
    if path.suffix == ".zip":
        with zipfile.ZipFile(path) as archive:
            member = next(n for n in archive.namelist() if n.endswith(".jsonl"))
            with archive.open(member) as handle:
                yield from handle
    elif path.suffix == ".gz":
        with gzip.open(path, "rb") as handle:
            yield from handle
    else:
        with open(path, "rb") as handle:
            yield from handle


def load_match(match_id):
    """Runs for one match plus lookups: player -> team, goalkeepers, pitch length."""
    match_dir = OPENDATA_DIR / "data" / "matches" / str(match_id)
    meta = json.loads((match_dir / f"{match_id}_match.json").read_text())
    events = pd.read_csv(match_dir / f"{match_id}_dynamic_events.csv", low_memory=False)

    runs = events[events.event_type == EVENT_TYPE].copy()
    team_of = {p["id"]: p["team_id"] for p in meta["players"]}
    goalkeepers = {p["id"] for p in meta["players"] if p["player_role"]["acronym"] == "GK"}
    return runs, team_of, goalkeepers, float(meta["pitch_length"])


def load_roles(match_id):
    """Player id -> lineup position group (e.g. Central Defender). Substitutes are listed as Other."""
    path = OPENDATA_DIR / "data" / "matches" / str(match_id) / f"{match_id}_match.json"
    return {p["id"]: p["player_role"]["position_group"] for p in json.loads(path.read_text())["players"]}


def to_pose_frame(tracking_frame):
    return int(round(tracking_frame * POSE_PER_TRACKING_FRAME))


def frames_needed(runs):
    """Every pose frame any run will look at."""
    half = max(SMOOTH_HALF_WINDOW, VELOCITY_HALF_WINDOW)
    needed = set()
    for start, end in zip(runs.frame_start, runs.frame_end):
        centre = to_pose_frame(start)
        needed.update(range(centre - half, centre + half + 1))
        needed.update(range(centre, centre + ASSIGN_WINDOW + 1, ASSIGN_STEP))
        needed.update(range(centre - SCAN_WINDOW, centre + 1, SCAN_STEP))
        needed.update(range(centre, min(to_pose_frame(end), centre + TRACK_MAX) + 1, TRACK_STEP))
        needed.add(to_pose_frame(end))
    return needed


def collect_frames(pose_path, needed):
    """Stream the pose file once and keep a compact copy of the needed frames."""
    last_needed = max(needed)
    kept = {}
    for line in iter_pose_lines(pose_path):
        match = FRAME_PREFIX.match(line[:40])
        if match is None:
            continue
        frame_number = int(match.group(1))
        if frame_number > last_needed:
            break
        if frame_number not in needed:
            continue

        record = json.loads(line)
        ball = record.get("ball_data") or {}
        players = {}
        for p in record["player_data"]:
            joints = p.get("joints")
            if joints:
                joints = {n: joints[n] for n in po.ORIENTATION_JOINTS if joints.get(n)}
            players[p["player_id"]] = (np.array([p["x"], p["y"]], dtype=float), p["is_detected"], joints)
        ball_xy = np.array([ball["x"], ball["y"]], dtype=float) if ball.get("x") is not None else None
        kept[frame_number] = {"ball": ball_xy, "players": players}
    return kept


def position(frames, frame_number, player_id):
    entry = frames.get(frame_number, {}).get("players", {}).get(player_id)
    return None if entry is None else entry[0]


def opponent_distances(frame, runner_id, runner_xy, team_of, goalkeepers):
    """Distance from the runner to every outfield opponent in one frame."""
    runner_team = team_of.get(runner_id)
    distances = {}
    for player_id, (xy, _, _) in frame["players"].items():
        if team_of.get(player_id) in (None, runner_team):
            continue
        if EXCLUDE_GOALKEEPERS and player_id in goalkeepers:
            continue
        distances[player_id] = float(np.linalg.norm(xy - runner_xy))
    return distances


def rank_defenders(frames, start, end, runner_id, team_of, goalkeepers):
    """Opponents ranked by mean distance to the runner over the first second of the run."""
    window_end = min(start + ASSIGN_WINDOW, end)
    per_player = {}
    for f in range(start, window_end + 1, ASSIGN_STEP):
        frame, runner_xy = frames.get(f), position(frames, f, runner_id)
        if frame is None or runner_xy is None:
            continue
        for player_id, dist in opponent_distances(frame, runner_id, runner_xy, team_of, goalkeepers).items():
            per_player.setdefault(player_id, []).append(dist)
    return sorted(per_player, key=lambda p: np.mean(per_player[p]))


def defender_facing(frames, start, defender_id):
    """Torso and head facing averaged over a short window, to damp pose jitter."""
    window = range(start - SMOOTH_HALF_WINDOW, start + SMOOTH_HALF_WINDOW + 1)
    joint_sets = [frames.get(f, {}).get("players", {}).get(defender_id, (None, None, None))[2] for f in window]
    joint_sets = [j for j in joint_sets if j]
    torso = po.mean_direction([po.torso_facing(j) for j in joint_sets])
    head = po.mean_direction([po.head_facing(j) for j in joint_sets])
    pose_err = np.mean([po.pose_error_cm(j) for j in joint_sets]) if joint_sets else np.nan
    return torso, head, len(joint_sets), pose_err


def view_angles(torso, defender_xy, ball_xy, runner_xy):
    """Angles from torso facing to ball and runner, and whether both are in view."""
    to_ball = po.angle_between_deg(torso, None if ball_xy is None else ball_xy - defender_xy)
    to_runner = po.angle_between_deg(torso, runner_xy - defender_xy)
    in_view = (to_ball < VIEW_HALF_ANGLE_DEG and to_runner < VIEW_HALF_ANGLE_DEG) if torso is not None else np.nan
    return to_ball, to_runner, in_view


def shoulder_check(frames, start, defender_id, runner_id):
    """Did the defender's head point at the runner in the 2 s before the run started?"""
    angles = []
    for f in range(start - SCAN_WINDOW, start + 1, SCAN_STEP):
        entry = frames.get(f, {}).get("players", {}).get(defender_id)
        runner_xy = position(frames, f, runner_id)
        if entry is None or entry[2] is None or runner_xy is None:
            continue
        angles.append(po.angle_between_deg(po.head_facing(entry[2]), runner_xy - entry[0]))
    angles = [a for a in angles if not np.isnan(a)]
    if not angles:
        return {"n_scan_frames": 0}
    return {"n_scan_frames": len(angles), "min_head_to_runner_pre": min(angles),
            "shoulder_check": min(angles) < HEAD_CHECK_DEG}


def comparison_defender(frames, start, frame, defender_id, ball_xy, runner_xy, prefix):
    """View features for a defender other than the assigned one (placebo, alternative assignment)."""
    if defender_id is None or defender_id not in frame["players"]:
        return {f"{prefix}_has_pose": False}
    defender_xy = frame["players"][defender_id][0]
    torso, _, _, _ = defender_facing(frames, start, defender_id)
    to_ball, to_runner, in_view = view_angles(torso, defender_xy, ball_xy, runner_xy)
    return {f"{prefix}_defender_id": defender_id, f"{prefix}_has_pose": torso is not None,
            f"{prefix}_dist_m": float(np.linalg.norm(defender_xy - runner_xy)),
            f"{prefix}_ang_torso_to_ball": to_ball, f"{prefix}_ang_torso_to_runner": to_runner,
            f"{prefix}_in_view": in_view}


def is_goal_side(xy, runner_xy, own_goal):
    return np.linalg.norm(own_goal - xy) < np.linalg.norm(own_goal - runner_xy)


def distance_to_path(xy, runner_xy, own_goal):
    """Distance from a point to the straight line segment from the runner to the goal centre."""
    path = own_goal - runner_xy
    t = np.clip(np.dot(xy - runner_xy, path) / np.dot(path, path), 0, 1)
    return float(np.linalg.norm(xy - (runner_xy + t * path)))


def alternative_covers(frames, start, frame, ranked, runner_id, runner_xy, own_goal, at_start, roles):
    """Other reasonable choices of cover, for the robustness check on the cover rule."""
    mates = ranked[1:]
    xy = {p: frame["players"][p][0] for p in mates}
    goal_side = [p for p in mates if is_goal_side(xy[p], runner_xy, own_goal)]
    nearest = lambda players: min(players, key=lambda p: at_start.get(p, np.inf)) if players else None

    corridor = [p for p in goal_side if distance_to_path(xy[p], runner_xy, own_goal) < CORRIDOR_HALF_WIDTH_M]
    back = [p for p in goal_side if roles.get(p) in BACK_LINE_ROLES]
    same_side = [p for p in goal_side if np.sign(xy[p][1]) == np.sign(runner_xy[1])]
    deepest = min(same_side, key=lambda p: np.linalg.norm(own_goal - xy[p])) if same_side else None

    later = start + ASSIGN_WINDOW
    runner_later = position(frames, later, runner_id)
    closing = {}
    for p in mates:
        p_later = position(frames, later, p)
        if runner_later is not None and p_later is not None:
            closing[p] = at_start.get(p, np.inf) - float(np.linalg.norm(p_later - runner_later))
    responder = max(closing, key=closing.get) if closing else None
    return {"corr": nearest(corridor), "back": nearest(back), "last": deepest, "resp": responder}


def track_run(frames, start, end, runner_id, marker_id, team_of, goalkeepers, own_goal):
    """Follow the run every 0.2 s: is the runner in front of the marker or any goal-side defender?"""
    defenders = {p for p, team in team_of.items()
                 if team not in (None, team_of.get(runner_id)) and not (EXCLUDE_GOALKEEPERS and p in goalkeepers)}
    seen_at, known = [], 0
    for f in range(start, min(end, start + TRACK_MAX) + 1, TRACK_STEP):
        frame, runner_xy = frames.get(f), position(frames, f, runner_id)
        if frame is None or runner_xy is None:
            continue
        verdicts = []
        for p, (xy, _, joints) in frame["players"].items():
            if p not in defenders or not joints or (p != marker_id and not is_goal_side(xy, runner_xy, own_goal)):
                continue
            torso = po.torso_facing(joints)
            if torso is not None:
                verdicts.append(po.angle_between_deg(torso, runner_xy - xy) < VIEW_HALF_ANGLE_DEG)
        if not verdicts:
            continue
        known += 1
        seen_at.append(((f - start) / POSE_FPS, any(verdicts)))
    if known < 3:
        return {"track_samples": known}
    first_seen = next((t for t, seen in seen_at if seen), None)
    first_second = [seen for t, seen in seen_at if t <= 1.0]
    return {"track_samples": known,
            "pickup_time_s": first_seen if first_seen is not None else seen_at[-1][0],
            "pickup_censored": first_seen is None,
            "unseen_share_1s": 1 - np.mean(first_second) if first_second else np.nan}


def run_features(run, frames, team_of, goalkeepers, pitch_length, roles=None):
    """Orientation features for the assigned defender at the start of one run."""
    start = to_pose_frame(run.frame_start)
    runner_id = int(run.player_id)
    row = {"event_id": run.event_id, "run_type": run.event_subtype,
           "runner_id": runner_id, "pose_frame_start": start}

    frame = frames.get(start)
    runner_xy = position(frames, start, runner_id)
    if frame is None or runner_xy is None:
        row["status"] = "runner_not_in_pose_file"
        return row

    at_start = opponent_distances(frame, runner_id, runner_xy, team_of, goalkeepers)
    ranked = [p for p in rank_defenders(frames, start, to_pose_frame(run.frame_end), runner_id, team_of, goalkeepers)
              if p in frame["players"]]
    if not ranked:
        row["status"] = "no_defender_found"
        return row
    defender_id = ranked[0]
    nearest_at_start = min(at_start, key=at_start.get)
    defender_xy, defender_detected, _ = frame["players"][defender_id]
    row.update(defender_id=defender_id, def_runner_dist_m=at_start.get(defender_id, np.nan),
               defender_detected=defender_detected,
               defender_is_nearest_at_start=defender_id == nearest_at_start)

    torso, head, n_frames, pose_err = defender_facing(frames, start, defender_id)
    row.update(n_pose_frames=n_frames, pose_err_cm=pose_err)
    if torso is None:
        row["status"] = "defender_has_no_pose"
        return row
    row["status"] = "ok"

    attacks_positive_x = run.attacking_side == "left_to_right"
    own_goal = np.array([pitch_length / 2 if attacks_positive_x else -pitch_length / 2, 0.0])
    ball_xy = frame["ball"]
    runner_end = position(frames, to_pose_frame(run.frame_end), runner_id)
    run_direction = None if runner_end is None else runner_end - runner_xy

    to_ball, to_runner, in_view = view_angles(torso, defender_xy, ball_xy, runner_xy)
    row["ang_torso_to_ball"] = to_ball
    row["ang_torso_to_runner"] = to_runner
    row["ang_ball_vs_runner"] = po.angle_between_deg(None if ball_xy is None else ball_xy - defender_xy,
                                                     runner_xy - defender_xy)
    row["ang_torso_to_own_goal"] = po.angle_between_deg(torso, own_goal - defender_xy)
    row["ang_torso_vs_run_dir"] = po.angle_between_deg(torso, run_direction)
    row["ang_head_vs_torso"] = po.angle_between_deg(head, torso)
    row["ball_and_runner_in_view"] = in_view
    row["def_goal_side"] = np.linalg.norm(own_goal - defender_xy) < np.linalg.norm(own_goal - runner_xy)

    head_to_ball, head_to_runner, head_in_view = view_angles(head, defender_xy, ball_xy, runner_xy)
    row.update(ang_head_to_ball=head_to_ball, ang_head_to_runner=head_to_runner, head_in_view=head_in_view)
    row.update(shoulder_check(frames, start, defender_id, runner_id))

    before = position(frames, start - VELOCITY_HALF_WINDOW, defender_id)
    after = position(frames, start + VELOCITY_HALF_WINDOW, defender_id)
    if before is not None and after is not None:
        velocity = (after - before) / (2 * VELOCITY_HALF_WINDOW / POSE_FPS)
        row["def_speed_ms"] = float(np.linalg.norm(velocity))
        row["ang_velocity_vs_torso"] = po.angle_between_deg(velocity, torso)
        vel_to_ball, vel_to_runner, vel_in_view = view_angles(po.unit(velocity), defender_xy, ball_xy, runner_xy)
        row.update(ang_velocity_to_ball=vel_to_ball, ang_velocity_to_runner=vel_to_runner,
                   velocity_in_view=vel_in_view)

    for rank in COMPARISON_RANKS:
        other = ranked[rank - 1] if len(ranked) >= rank else None
        row.update(comparison_defender(frames, start, frame, other, ball_xy, runner_xy, f"rank{rank}"))
    farthest = ranked[-1] if len(ranked) > max(COMPARISON_RANKS) else None
    row.update(comparison_defender(frames, start, frame, farthest, ball_xy, runner_xy, "far"))
    row.update(comparison_defender(frames, start, frame, nearest_at_start, ball_xy, runner_xy, "ns"))

    goal_side = [p for p in ranked[1:]
                 if np.linalg.norm(own_goal - frame["players"][p][0]) < np.linalg.norm(own_goal - runner_xy)]
    cover = min(goal_side, key=lambda p: at_start.get(p, np.inf)) if goal_side else None
    row.update(comparison_defender(frames, start, frame, cover, ball_xy, runner_xy, "gscov"))
    row["gscov_is_rank2"] = cover is not None and len(ranked) > 1 and cover == ranked[1]

    for prefix, other in alternative_covers(frames, start, frame, ranked, runner_id, runner_xy,
                                            own_goal, at_start, roles or {}).items():
        row.update(comparison_defender(frames, start, frame, other, ball_xy, runner_xy, prefix))
        row[f"{prefix}_is_gscov"] = other is not None and other == cover

    end = to_pose_frame(run.frame_end)
    row.update(track_run(frames, start, end, runner_id, defender_id, team_of, goalkeepers, own_goal))
    end_frame, runner_end_xy = frames.get(end), position(frames, end, runner_id)
    if end_frame is not None and runner_end_xy is not None:
        at_end = opponent_distances(end_frame, runner_id, runner_end_xy, team_of, goalkeepers)
        if at_end:
            row["nearest_at_end_id"] = min(at_end, key=at_end.get)
            row["handover"] = row["nearest_at_end_id"] != defender_id
    return row


def build_match(match_id):
    runs, team_of, goalkeepers, pitch_length = load_match(match_id)
    pose_path = POSE_DIR / f"{match_id}.jsonl.zip"
    print(f"{match_id}: {len(runs)} runs, streaming {pose_path} ...")
    frames = collect_frames(pose_path, frames_needed(runs))

    roles = load_roles(match_id)
    rows = [run_features(run, frames, team_of, goalkeepers, pitch_length, roles) for run in runs.itertuples()]
    features = pd.DataFrame(rows)
    features.insert(0, "match_id", match_id)
    return features.merge(runs[["event_id"] + OUTCOME_COLUMNS], on="event_id", how="left")


def print_coverage(dataset):
    """Go / no-go: how many runs have a usable defender orientation, by run type."""
    print("\nStatus of all runs:")
    print(dataset.status.value_counts().to_string())
    usable = dataset[dataset.status == "ok"]
    print(f"\nUsable runs: {len(usable)} of {len(dataset)} ({len(usable) / len(dataset):.0%})")
    print(usable.groupby("run_type").size().sort_values(ascending=False).to_string())


def build():
    dataset = pd.concat([build_match(m) for m in MATCH_IDS], ignore_index=True)
    dataset.to_csv(OUTPUT_CSV, index=False)
    print(f"\nWrote {len(dataset)} rows to {OUTPUT_CSV}")
    print_coverage(dataset)


if __name__ == "__main__":
    build()
