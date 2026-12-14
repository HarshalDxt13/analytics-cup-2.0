"""Where the data lives and where results go. Everything is relative to the repo root."""

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = Path(os.environ.get("DEFENDING_RUNS_DATA", REPO_ROOT / "data"))
OPENDATA_DIR = DATA_DIR / "opendata"
POSE_DIR = DATA_DIR / "pose"

OUTPUT_DIR = Path(os.environ.get("DEFENDING_RUNS_OUTPUTS", REPO_ROOT / "outputs"))
FIG_DIR = REPO_ROOT / "figs"              
CHART_DIR = OUTPUT_DIR / "charts"          
RUNS_CSV = OUTPUT_DIR / "runs_pose_features.csv"

for folder in (OUTPUT_DIR, FIG_DIR, CHART_DIR):
    folder.mkdir(parents=True, exist_ok=True)
