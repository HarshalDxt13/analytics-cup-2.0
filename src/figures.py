"""The presentation figures: the shoulder, the three states, two real runs, the scouting card's
neighbours, and the robustness chart for the repo.

Run:  python -m src.figures   (after src.runs; the real runs read the pose files)
"""

import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Wedge
from mplsoccer import Pitch

from src import paths, style
from src import runs as builder
from src.ratings import player_lookup
from src.study import (add_context, add_threshold_columns, fit_states, load_runs, runner_or_ball,
                                  state_checks, with_states)

style.apply()

# Config
FIG_DIR = paths.FIG_DIR
ATTACK, DEFEND, RED, TEXT, MUTED, FADED = style.ATTACK, style.DEFEND, style.RED, style.TEXT, style.MUTED, style.FADED
HALO = [pe.withStroke(linewidth=3, foreground="white")]

STATE_NAMES = {"marker has him": "Marker has him", "rescued": "Rescued by the cover", "unseen": "Unseen"}
HEADING_COLORS = {"marker has him": "#7a7a7a", "rescued": "#e07a3a", "unseen": RED}
EXTRA_COVER_RULES = {"corr": "cover in runner's path", "back": "cover = back-line player"}

REAL_RUN_PATH = FIG_DIR / "real_run.png"
SET_UP_PATH = FIG_DIR / "real_run_set_up_right.png"
EVENT_ID = None             # e.g. (1925299, "123_45") to choose the unseen run yourself
SET_UP_EVENT_ID = None      # same, for the set-up-right run
SET_UP_MAX_DEG = 45         # set-up-right example: runner well inside the marker's view
SET_UP_BALL_MAX_DEG = 60    # and the ball in front of him too
EXAMPLE_RUN_TYPES = ["run_ahead_of_the_ball", "behind", "cross_receiver", "underlap", "overlap"]
MAX_MARKER_DIST_M = 6       # the marker is genuinely close
MAX_POSE_ERR_CM = 9         # and the pose is well estimated
BEHIND_DEG = 120            # runner clearly behind the marker
MIN_MARKER_DIST_M = 3       # clear example: marker not on top of the runner
MIN_COVER_GAP_M = 4         # cover this much further from the runner than the marker, so the two are apart
MAX_DURATION_S = 4          # and a run short enough to follow
MIN_SPACE_GAINED_M = 1      # the runner actually got free
N_CANDIDATES = 5
WINDOW_MARGIN_M = 6         # space kept around the players that matter
MIN_HALF_WIDTH_M = 14
START_MARGIN_M = 7          # the start panel is zoomed in on runner, marker and cover
START_MIN_HALF_WIDTH_M = 10
CONE_RADIUS_M = 5
FACING_ARROW_M = 2.5
PATH_STEP = 5               # pose frames between points on the runner's path (0.2 s)


def save(fig, name):
    FIG_DIR.mkdir(exist_ok=True)
    fig.savefig(FIG_DIR / name)
    plt.close(fig)


def behind_cost(runs):
    table = runner_or_ball(add_threshold_columns(runs.copy()))
    row = table[(table.model == "runner behind, alone") & (table.term == "runner_behind")
                & (table.outcome == "separation_gain")].iloc[0]
    return row.effect


def fig_shoulder(runs):
    cost = behind_cost(runs)
    fig, ax = plt.subplots(figsize=(6, 6.6))
    fig.subplots_adjust(left=0.02, right=0.98, top=0.9, bottom=0.02)
    ax.set_xlim(-3.05, 3.05)
    ax.set_ylim(-3.75, 3.05)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.add_patch(Wedge((0, 0), 3, 0, 180, color=DEFEND, alpha=0.16, lw=0))
    ax.add_patch(Wedge((0, 0), 3, 180, 360, color="#9a9a9a", alpha=0.16, lw=0))
    ax.plot([-3, 3], [0, 0], color="#9a9a9a", lw=1, ls="--")
    ax.add_patch(FancyArrowPatch((0, 0), (0, 1.3), arrowstyle="-|>", mutation_scale=16, color=DEFEND, lw=3, zorder=4))
    ax.add_patch(Circle((0, 0), 0.27, color=DEFEND, zorder=5))
    ax.text(0.42, 0.3, "Defender", fontsize=style.LABEL_SIZE, color=TEXT, va="center")
    ax.text(0, 2.1, "He sees this half", ha="center", fontsize=12, color=TEXT)
    ax.add_patch(Circle((1.5, -1.3), 0.27, color=ATTACK, zorder=5))
    ax.text(1.9, -1.3, "Runner", fontsize=style.LABEL_SIZE, color=TEXT, va="center")
    ax.text(0, -2.1, "Blind side", ha="center", fontsize=12, color=TEXT)
    ax.text(0, -3.5, f"Runner on the blind side: +{cost:.1f} m more space", ha="center", fontsize=13, color=RED)
    style.title(fig, "Behind his shoulder, the runner finds space")
    save(fig, "fig_shoulder.png")


def state_numbers(runs):
    main = with_states(runs, "ang_torso_to_runner", "gscov")
    rows = pd.DataFrame(fit_states("main", main))
    shares = main.state.value_counts(normalize=True)
    costs = {"marker has him": "the normal case"}
    for state in ("rescued", "unseen"):
        sep = rows[(rows.state == state) & (rows.outcome == "separation_gain")].iloc[0].effect
        danger = rows[(rows.state == state) & (rows.outcome == "dangerous")].iloc[0]
        danger_text = f"{danger.effect:.1f}x more dangerous" if danger.p < 0.05 else "no more dangerous"
        costs[state] = f"{sep:+.1f} m space  ·  {danger_text}"
    return shares, costs


def draw_picture(ax, state, labels=True, size=9, reference_labels=True):
    cover_xy, cover_deg, runner_xy = {"marker has him": ((1.6, -1.6), 60, (0.9, 1.9)),
                                      "rescued": ((-1.4, -1.7), 30, (0.9, -1.3)),
                                      "unseen": ((1.6, -1.6), 20, (-1.3, -1.2))}[state]
    ax.set_xlim(-3.2, 3.2)
    ax.set_ylim(-3.3, 3.4)
    ax.set_aspect("equal")
    ax.axis("off")
    for xy, deg, name in (((0, 0.4), 95, "Marker"), (cover_xy, cover_deg, "Cover")):
        ax.add_patch(Wedge(xy, 1.5, deg - 90, deg + 90, color=DEFEND, alpha=0.2, lw=0))
        direction = np.array([np.cos(np.radians(deg)), np.sin(np.radians(deg))])
        ax.add_patch(FancyArrowPatch(xy, np.array(xy) + 1.2 * direction, arrowstyle="-|>", mutation_scale=12,
                                     color=DEFEND, lw=2, zorder=4))
        ax.add_patch(Circle(xy, 0.28, color=DEFEND, zorder=5))
        if labels:
            if name == "Marker":
                ax.text(xy[0], xy[1] - 0.45, name, ha="center", va="top", fontsize=size, color=TEXT)
            else:
                ax.text(xy[0] - 0.42, xy[1], name, ha="right", va="center", fontsize=size, color=TEXT)
    ax.add_patch(Circle(runner_xy, 0.28, color=ATTACK, zorder=5))
    ax.add_patch(Circle((-0.8, 3.0), 0.18, color=TEXT, zorder=5))
    if labels:
        side = -1 if runner_xy[0] < cover_xy[0] and abs(runner_xy[1] - cover_xy[1]) < 1 else 1
        ax.text(runner_xy[0] + 0.42 * side, runner_xy[1], "Runner", ha="left" if side > 0 else "right",
                va="center", fontsize=size, color=TEXT)
    if labels and reference_labels:
        ax.text(-0.45, 3.0, "Ball", va="center", fontsize=size, color=TEXT)
        ax.text(0, -3.3, "own goal", ha="center", va="top", fontsize=size - 1, color=MUTED)
    ax.plot([-0.8, 0.8], [-3.15, -3.15], color=MUTED, lw=3, solid_capstyle="butt")


def fig_three_states(runs, path="fig_three_states.png"):
    shares, costs = state_numbers(runs)
    fills = {"marker has him": "#f4f4f4", "rescued": "#fdf0e7", "unseen": "#fce9e6"}
    fig = plt.figure(figsize=(11, 6.6))
    ax = fig.add_axes([style.LEFT, 0.6, 1 - 2 * style.LEFT, 0.33])
    ax.set_xlim(-0.06, 10.08)
    ax.set_ylim(-0.1, 3.1)
    ax.axis("off")

    def box(x, y, w, h, fill="white", edge="#bdbdbd"):
        ax.add_patch(FancyBboxPatch((x, y - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.06",
                                    fc=fill, ec=edge, lw=1.1))

    def line(start, end, text=None):
        ax.annotate("", xy=end, xytext=start, arrowprops={"arrowstyle": "-|>", "color": "#9a9a9a", "lw": 1.1})
        if text:
            mid_x, mid_y = (start[0] + end[0]) / 2, (start[1] + end[1]) / 2
            up = end[1] > start[1]
            ax.text(mid_x - 0.06, mid_y + (0.06 if up else -0.06), text, fontsize=9, color=MUTED,
                    ha="right", va="bottom" if up else "top")

    def ending(x, y, state):
        box(x, y, 10.0 - x, 0.62, fills[state])
        ax.text(x + 0.12, y + 0.13, f"{STATE_NAMES[state]}  ·  {shares.get(state, 0):.0%} of runs", va="center",
                fontsize=10.5, color=HEADING_COLORS[state], fontweight="bold" if state == "unseen" else "normal")
        ax.text(x + 0.12, y - 0.15, costs[state], va="center", fontsize=9,
                color=RED if state == "unseen" else MUTED)

    box(0.0, 1.6, 1.3, 0.5)
    ax.text(0.12, 1.6, "Run starts", va="center", fontsize=10.5, color=TEXT)
    line((1.3, 1.6), (1.6, 1.6))
    box(1.6, 1.6, 1.9, 0.5)
    ax.text(1.72, 1.6, "Marker sees him?", va="center", fontsize=10.5, color=TEXT)
    line((3.5, 1.75), (6.4, 2.6))
    ax.text(4.9, 2.27, "yes", fontsize=9, color=MUTED, ha="center", va="bottom")
    ending(6.4, 2.6, "marker has him")
    line((3.5, 1.45), (4.1, 0.95), "no")
    box(4.1, 0.95, 1.8, 0.5)
    ax.text(4.22, 0.95, "Cover sees him?", va="center", fontsize=10.5, color=TEXT)
    line((5.9, 1.1), (6.4, 1.45), "yes")
    ending(6.4, 1.45, "rescued")
    line((5.9, 0.8), (6.4, 0.32), "no")
    ending(6.4, 0.32, "unseen")

    gap = 0.015
    width = (1 - 2 * style.LEFT - 2 * gap) / 3
    for i, state in enumerate(("marker has him", "rescued", "unseen")):
        x0 = style.LEFT + i * (width + gap)
        panel = fig.add_axes([x0, 0.01, width, 0.55], zorder=0)
        panel.axis("off")
        panel.add_patch(FancyBboxPatch((0.005, 0.005), 0.99, 0.99, boxstyle="round,pad=0,rounding_size=0.03",
                                       transform=panel.transAxes, fc="white", ec="#e3e3e3", lw=1))
        panel.text(0.04, 0.95, STATE_NAMES[state], transform=panel.transAxes, fontsize=11.5, va="top",
                   color=HEADING_COLORS[state], fontweight="bold")
        pic = fig.add_axes([x0 + 0.02, 0.05, width - 0.04, 0.43], zorder=1)
        pic.patch.set_alpha(0)
        draw_picture(pic, state, reference_labels=(i == 0))
    style.title(fig, "When a run starts, who has the runner in front of him?")
    save(fig, path)


def robustness_rows(runs):
    rows = []
    for name, data in state_checks(runs):
        rows += fit_states(name, data)
    for prefix, label in EXTRA_COVER_RULES.items():
        rows += fit_states(label, with_states(runs, "ang_torso_to_runner", prefix))
    table = pd.DataFrame(rows)
    return table[(table.state == "unseen")].dropna(subset=["effect"])


def fig_robustness(runs):
    table = robustness_rows(runs)
    order = list(dict.fromkeys(table.check))
    fig, axes = plt.subplots(1, 2, figsize=(11, 0.45 * len(order) + 1.5), sharey=True)
    for ax, outcome, ref, label in ((axes[0], "dangerous", 1.0, "Odds of a dangerous run (x)"),
                                    (axes[1], "separation_gain", 0.0, "Extra separation for the runner (m)")):
        block = table[table.outcome == outcome].set_index("check").reindex(order)
        y = np.arange(len(order))[::-1]
        colors = [MUTED if "PLACEBO" in c else DEFEND for c in order]
        ax.hlines(y, block.ci_low, block.ci_high, color=colors, lw=1.5)
        ax.scatter(block.effect, y, color=colors, s=40, zorder=3)
        ax.axvline(ref, color=MUTED, lw=0.8, ls="--")
        if outcome == "dangerous":
            ax.set_xscale("log")
            ax.set_xticks([0.5, 1, 2, 4, 8, 16])
            ax.set_xticklabels(["0.5", "1", "2", "4", "8", "16"])
            ax.xaxis.set_minor_formatter(plt.NullFormatter())
        ax.set_xlabel(label)
        style.axis(ax)
        ax.yaxis.grid(False)
        ax.xaxis.grid(True, color="#e6e6e6", lw=0.8)
    axes[0].set_yticks(np.arange(len(order))[::-1], [c.replace("main: ", "Main: ") for c in order], fontsize=9)
    fig.suptitle("Unseen runs against 'marker has him', under every check (95% CI)", x=0.02, ha="left", fontsize=11)
    fig.text(0.02, -0.02, "Right of the dashed line = worse for the defence. Grey = placebo with a defender who is "
             "usually not responsible (for separation it should show no cost).", fontsize=8, color=MUTED)
    fig.tight_layout()
    save(fig, "fig_robustness.png")


def usable(runs):
    ok = runs[(runs.status == "ok") & runs.run_type.isin(EXAMPLE_RUN_TYPES)
              & (runs.def_runner_dist_m <= MAX_MARKER_DIST_M) & (runs.pose_err_cm <= MAX_POSE_ERR_CM)
              & (runs.n_pose_frames >= 9) & (runs.gscov_has_pose.astype(str) == "True")].copy()
    ok["is_dangerous"] = ok.dangerous.astype(str) == "True"
    duration = ok["duration"] if "duration" in ok else pd.Series(0, index=ok.index)
    ok["clear"] = ((ok.def_runner_dist_m >= MIN_MARKER_DIST_M)
                   & (ok.gscov_dist_m - ok.def_runner_dist_m >= MIN_COVER_GAP_M)
                   & (duration <= MAX_DURATION_S))
    ok["got_free"] = ok.separation_gain >= MIN_SPACE_GAINED_M
    return ok


def set_up_candidates(runs):
    ok = usable(runs)
    found = ok[(ok.ang_torso_to_runner <= SET_UP_MAX_DEG) & (ok.ang_torso_to_ball <= SET_UP_BALL_MAX_DEG)
               & ok.is_dangerous].copy()
    found["nobody_faced_him"] = False
    return found.sort_values(["clear", "got_free", "separation_gain"], ascending=False)


def candidates(runs):
    ok = usable(runs)
    unseen = ok[(ok.ang_torso_to_runner >= BEHIND_DEG)
                & (ok.gscov_ang_torso_to_runner >= builder.VIEW_HALF_ANGLE_DEG)].copy()
    unseen["nobody_faced_him"] = unseen.unseen_share_1s >= 1
    return unseen.sort_values(["nobody_faced_him", "got_free", "clear", "is_dangerous", "separation_gain"],
                              ascending=False)


def chosen_run(runs, ranked, event_id):
    if event_id:
        match_id, event = event_id
        return runs[(runs.match_id == match_id) & (runs.event_id.astype(str) == str(event))].iloc[0]
    found = ranked(runs)
    columns = ["match_id", "event_id", "run_type", "nobody_faced_him", "got_free", "clear", "def_runner_dist_m",
               "gscov_dist_m", "separation_gain", "dangerous"]
    print("Candidates:\n", found[columns].head(N_CANDIDATES).round(1).to_string(index=False))
    if found.empty:
        raise SystemExit("No run passes the filters for this example; loosen the CONFIG thresholds.")
    return found.iloc[0]


def load_run(row):
    match_id = int(row.match_id)
    events, team_of, _, _ = builder.load_match(match_id)
    event = events[events.event_id.astype(str) == str(row.event_id)].iloc[0]
    start, end = builder.to_pose_frame(event.frame_start), builder.to_pose_frame(event.frame_end)
    needed = set(range(start, end + 1, PATH_STEP)) | {end}
    needed |= set(range(start - builder.SMOOTH_HALF_WINDOW, start + builder.SMOOTH_HALF_WINDOW + 1))
    print(f"Streaming pose for match {match_id} ...")
    frames = builder.collect_frames(builder.POSE_DIR / f"{match_id}.jsonl.zip", needed)
    if start not in frames:
        raise SystemExit(f"Pose frame {start} is not in the pose file; check data/pose holds the full match files.")
    end = max(f for f in frames if f <= end)
    flip = -1.0 if event.attacking_side == "right_to_left" else 1.0
    return frames, start, end, team_of, flip, event


def place_labels(ax, labels, points, size=10):
    x_span = np.ptp(ax.get_xlim())
    y_span = np.ptp(ax.get_ylim())
    gap = 0.012 * x_span
    taken = [np.asarray(p) for p in points]
    boxes = []
    for xy, text in labels:
        lines = text.split("\n")
        width = 0.0125 * x_span * max(len(line) for line in lines)
        height = 0.045 * y_span * len(lines)
        options = []
        for sx in (-1, 0, 1):
            for sy in (-1, 0, 1):
                if sx == 0 and sy == 0:
                    continue
                dx = sx * (gap + width / 2) if sx else 0
                dy = sy * (gap + height / 2 + (0.01 * y_span if sx == 0 else 0))
                ha = {-1: "right", 0: "center", 1: "left"}[sx]
                va = {-1: "top", 0: "center", 1: "bottom"}[sy]
                options.append(((sx * gap, sy * gap), ha, va, (dx, dy)))

        def clearance(option):
            cx, cy = xy + np.array(option[3])
            def distance(point):
                return np.hypot(max(abs(point[0] - cx) - width / 2, 0), max(abs(point[1] - cy) - height / 2, 0))
            others = [t for t in taken if np.linalg.norm(t - xy) > 1e-6]
            nearest_point = min((distance(t) for t in others), default=np.inf)
            overlap = any(abs(cx - bx) < (width + bw) / 2 and abs(cy - by) < (height + bh) / 2
                          for bx, by, bw, bh in boxes)
            return nearest_point - (1e6 if overlap else 0)

        (dx, dy), ha, va, centre = max(options, key=clearance)
        ax.text(xy[0] + dx, xy[1] + dy, text, ha=ha, va=va, fontsize=size, color=TEXT, fontweight="bold",
                path_effects=HALO, zorder=7)
        boxes.append((xy[0] + centre[0], xy[1] + centre[1], width, height))


def draw_moment(ax, pitch, frames, frame_number, run_start, row, team_of, flip, at_start, names):
    frame = frames[frame_number]
    runner_id, marker_id, cover_id = int(row.runner_id), int(row.defender_id), int(row.gscov_defender_id)
    runner_team = team_of.get(runner_id)
    role = lambda r, i: f"{r}\n{names[i]}" if names.get(i) else r
    key = {runner_id: (ATTACK, role("Runner", runner_id)), marker_id: (DEFEND, role("Marker", marker_id)),
           cover_id: (DEFEND, role("Cover", cover_id))}
    pitch.draw(ax=ax)

    for player_id, (xy, _, joints) in frame["players"].items():
        if player_id in key:
            continue
        ax.scatter(*(xy * flip), s=45, color=FADED, zorder=3)
        if at_start and joints and team_of.get(player_id) not in (None, runner_team):
            torso, _, _, _ = builder.defender_facing(frames, frame_number, player_id)
            if torso is not None:
                ax.annotate("", xy=xy * flip + torso * flip * FACING_ARROW_M * 0.6, xytext=xy * flip,
                            arrowprops={"arrowstyle": "-|>", "color": FADED, "lw": 1.3})

    if frame["ball"] is not None:
        ax.scatter(*(frame["ball"] * flip), s=60, color=TEXT, edgecolors="white", linewidths=1.5, zorder=6)

    arrow_tips = []
    if at_start:
        for defender_id in (marker_id, cover_id):
            torso, _, _, _ = builder.defender_facing(frames, frame_number, defender_id)
            if torso is None or defender_id not in frame["players"]:
                continue
            xy, facing = frame["players"][defender_id][0] * flip, torso * flip
            heading = np.degrees(np.arctan2(facing[1], facing[0]))
            ax.add_patch(Wedge(xy, CONE_RADIUS_M, heading - 90, heading + 90, color=DEFEND, alpha=0.15, lw=0))
            ax.annotate("", xy=xy + facing * FACING_ARROW_M, xytext=xy,
                        arrowprops={"arrowstyle": "-|>", "color": DEFEND, "lw": 2})
            arrow_tips += [xy + facing * FACING_ARROW_M * f for f in (0.5, 1.0)]

    path = [builder.position(frames, f, runner_id) for f in range(run_start, frame_number + 1, PATH_STEP)
            if f in frames]
    path = np.array([p * flip for p in path if p is not None])
    if not at_start and len(path) > 1:
        ax.plot(path[:, 0], path[:, 1], color=ATTACK, lw=2, ls="--", zorder=3)

    labels = []
    for player_id, (color, name) in key.items():
        if player_id in frame["players"]:
            xy = frame["players"][player_id][0] * flip
            ax.scatter(*xy, s=110, color=color, edgecolors="white", linewidths=1.5, zorder=6)
            labels.append((xy, name))
    points = [xy * flip for xy, _, _ in frame["players"].values()] + arrow_tips
    if frame["ball"] is not None:
        points.append(frame["ball"] * flip)
    return labels, points


def window(frames, frame_numbers, row, flip, margin, min_half_width):
    ids = (int(row.runner_id), int(row.defender_id), int(row.gscov_defender_id))
    points = np.array([frames[f]["players"][i][0] * flip for f in frame_numbers for i in ids
                       if i in frames[f]["players"]])
    centre = (points.min(axis=0) + points.max(axis=0)) / 2
    half_x = max(min_half_width, np.ptp(points[:, 0]) / 2 + margin, (np.ptp(points[:, 1]) / 2 + margin) / 0.7)
    return (centre[0] - half_x, centre[0] + half_x), (centre[1] - half_x * 0.7, centre[1] + half_x * 0.7)


def make_figure(row, path, start_title, outcome_word):
    frames, start, end, team_of, flip, event = load_run(row)
    players = player_lookup([int(row.match_id)])
    names = players.name.to_dict()
    attacking, defending = players.team.get(int(row.runner_id)), players.team.get(int(row.defender_id))
    half = {1: "1st half", 2: "2nd half"}.get(int(event.period), f"period {int(event.period)}")
    heading = (f"{names.get(int(row.runner_id))} ({attacking}) vs {defending}  ·  {half}, "
               f"{str(event.time_start).split('.')[0]}")
    pitch = Pitch(pitch_type="skillcorner", pitch_length=105, pitch_width=68,
                  line_color="#c9c9c9", pitch_color="white", linewidth=1)
    windows = [window(frames, [start], row, flip, START_MARGIN_M, START_MIN_HALF_WIDTH_M),
               window(frames, [start, end], row, flip, WINDOW_MARGIN_M, MIN_HALF_WIDTH_M)]
    space = f"+{row.separation_gain:.1f} m of space" if row.separation_gain >= 0 \
        else f"{row.separation_gain:.1f} m of space"
    outcome = f"the run {outcome_word} dangerous" if str(row.dangerous) == "True" else "the run was not dangerous"
    titles = [start_title, f"{(end - start) / builder.POSE_FPS:.1f} s later: {space}, {outcome}"]

    fig, axes = plt.subplots(1, 2, figsize=(14, 6.2))
    for ax, frame_number, title, at_start, (xlim, ylim) in zip(axes, (start, end), titles, (True, False), windows):
        labels, points = draw_moment(ax, pitch, frames, frame_number, start, row, team_of, flip, at_start, names)
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        place_labels(ax, labels, points)
        ax.set_title(title, fontsize=style.SUBTITLE_SIZE + 1, loc="left", color=RED if not at_start else TEXT)
    fig.tight_layout(rect=(0, 0.03, 1, 0.92))
    fig.canvas.draw()
    to_fig = fig.transFigure.inverted()
    title_top = axes[0].title.get_window_extent().transformed(to_fig).y1
    fig.text(axes[0].get_position().x0, title_top + 0.06, heading, ha="left", va="bottom",
             fontsize=style.TITLE_SIZE, color=TEXT)
    last = axes[-1].get_position()
    fig.text(last.x1, last.y0 - 0.02, "attack  \u2192", fontsize=style.NOTE_SIZE + 1, color=style.MUTED,
             ha="right", va="top")
    fig.savefig(path)
    plt.close(fig)
    print(f"Saved {path}\n")


def load():
    """Runs with match context, ready for the figures."""
    return add_context(load_runs())


def real_runs():
    raw = pd.read_csv(paths.RUNS_CSV)
    print("Unseen run")
    row = chosen_run(raw, candidates, EVENT_ID)
    start_title = "Run starts: nobody has him in front" if row.unseen_share_1s >= 1 \
        else "Run starts: behind the marker and the cover"
    make_figure(row, REAL_RUN_PATH, start_title, "became")

    print("Set up right, still dangerous")
    row = chosen_run(raw, set_up_candidates, SET_UP_EVENT_ID)
    make_figure(row, SET_UP_PATH, "Run starts: the marker has him in front", "still became")


def run():
    runs = load()
    fig_shoulder(runs)
    fig_three_states(runs)
    fig_robustness(runs)
    print(f"Saved fig_shoulder, fig_three_states, fig_robustness to {FIG_DIR}/\n")
    real_runs()

if __name__ == "__main__":
    run()
