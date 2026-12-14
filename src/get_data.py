"""Download the SkillCorner open data used in this project (nothing else is used).

Run:  python -m src.get_data
"""

import os
import shutil
import subprocess
import sys
import urllib.request

from src import paths

# Config
OPENDATA_REPO = "https://github.com/SkillCorner/opendata.git"
POSE_BASE_URL = "https://huggingface.co/datasets/SkillCorner/opendata-bodypose/resolve/main/raw"
MATCH_IDS = [1925299, 1996435]
CHUNK = 1 << 20


def get_opendata():
    if (paths.OPENDATA_DIR / "data" / "matches").exists():
        print(f"opendata already in {paths.OPENDATA_DIR}")
        return
    if shutil.which("git") is None:
        sys.exit("git is needed to clone SkillCorner/opendata. Install git, or clone it yourself into "
                 f"{paths.OPENDATA_DIR}.")
    print(f"Cloning {OPENDATA_REPO} ...")
    env = {**os.environ, "GIT_LFS_SKIP_SMUDGE": "1"}
    subprocess.run(["git", "clone", "--depth", "1", OPENDATA_REPO, str(paths.OPENDATA_DIR)], check=True, env=env)


def get_pose():
    paths.POSE_DIR.mkdir(parents=True, exist_ok=True)
    for match_id in MATCH_IDS:
        target = paths.POSE_DIR / f"{match_id}.jsonl.zip"
        if target.exists():
            print(f"pose for {match_id} already in {target}")
            continue
        url = f"{POSE_BASE_URL}/{match_id}.jsonl.zip"
        print(f"Downloading {url} ...")
        partial = target.with_suffix(".part")
        with urllib.request.urlopen(url) as response, open(partial, "wb") as out:
            total, done = int(response.headers.get("Content-Length", 0)), 0
            while chunk := response.read(CHUNK):
                out.write(chunk)
                done += len(chunk)
                if total:
                    print(f"\r  {done / 1e6:,.0f} / {total / 1e6:,.0f} MB", end="", flush=True)
        print()
        if total and done != total:
            sys.exit(f"{url} arrived incomplete ({done} of {total} bytes). Run again.")
        partial.rename(target)


def download():
    get_opendata()
    get_pose()
    print("Data ready.")


if __name__ == "__main__":
    download()
