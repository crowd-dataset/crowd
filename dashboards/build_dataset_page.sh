#!/bin/zsh
# Nightly (cron 04:00): the dataset page (port 8772, README) from the review mapping, unpushed reviews included.
# 1. a copy of ~/repos/crowd (its mapping) with GitHub's main (its code) in
#    ~/dataset-page/work with the GitHub Action's settings (no data or video folders, empty keys),
#    never the review repo itself: analysis.py rewrites README.md and figures/ where it runs
# 2. analysis.py there (its own env "dataset", the Action's package versions; kaleido needs the env on PATH)
# 3. dataset_page.py: the README's dataset sections and the figures as one page in ~/dataset-page/site
# 4. dashboards/added_videos.py: the videos each person added in the last 10 days, for the review hub (/added)
# Log ~/Library/Logs/dataset_page.log. EPS exports fail (no pdftops); the page uses html and png only.
REPO=$(cd "$(dirname "$0")/.." && pwd)
W=$HOME/dataset-page/work; mkdir -p $W
rsync -a --delete --exclude .git --exclude _output --exclude videos --exclude '*.pt' --exclude secret \
  --exclude cookies.txt --exclude config --exclude '__pycache__' --exclude 'mapping-*.csv' "$REPO/" $W/ || exit 1
# the code, README and detection counts (analysis_data/detection_counts.csv.gz: the YOLO tables and figures) from GitHub's main,
# which the review repo does not pull; only the mapping stays the review repo's (the Action ignores mapping-NAME too),
# with who added its videos on the hub when not Pavlo (analysis_data/video_reviewers.csv; 2026-12-25)
git -C "$REPO" fetch -q origin && git -C "$REPO" archive origin/main | \
  tar -xf - -C $W --exclude mapping.csv --exclude 'mapping-*.csv' --exclude '*video_reviewers.csv' || exit 1
# the history, for the credits of new videos (utils/analytics/contributors.py): the copy as a repository at GitHub's
# main, sharing the review repo's objects; only the unpushed reviews in mapping.csv show as changes
[ -d $W/.git ] || { git init -q $W && echo "$REPO/.git/objects" > $W/.git/objects/info/alternates; }
git -C $W fetch -q "$REPO" +refs/remotes/origin/main:refs/heads/crowd-main && git -C $W reset -q crowd-main || exit 1
cd $W || exit 1
export PATH=$HOME/micromamba/envs/dataset/bin:$PATH
REPO=$REPO python - <<'PY'
import json
c = json.load(open("default.config")); c.update(data=[], videos=[], save_eps=False)
json.dump(c, open("config", "w"), indent=2)
# the CARTO key only (from the review repo's secret): without it the maps' tiles come back "API KEY REQUIRED"
# and the map PNGs are empty (2026-12-02); every other secret stays empty
import os
try:
    key = json.load(open(os.path.join(os.environ["REPO"], "secret"))).get("carto_api_key", "")
except (OSError, ValueError):
    key = ""
json.dump({k: key if k == "carto_api_key" else "" for k in json.load(open("default.secret"))}, open("secret", "w"),
          indent=2)
PY
chmod 600 secret
echo "== $(date '+%F %T') analysis"
# at most an hour (it takes ~5 min): on 2026-10-31 a figure export (kaleido) hung and held the build 19 h, so the
# hub's "Videos added per day" stayed a day behind. The exports left behind by a stopped run are stopped too
perl -e 'alarm shift; exec @ARGV' 3600 python analysis.py 2>&1 | grep -vE "EPS format|pdftops" | tail -3
pkill -u "$USER" -f 'kaleido plotly --plotlyjs=.*/envs/dataset/' 2>/dev/null
# a map PNG mini renders blank (macOS kaleido 0.2.1 loses WebGL on a canvas over ~1000 px wide: "Failed to initialize
# WebGL", only the legend is drawn; 2026-12-02) is replaced by the GitHub Action's copy (Linux renders it; at most a week old)
python - <<'PY'
import glob, io, subprocess
from PIL import Image
def blank(data):
    im = Image.open(io.BytesIO(data)).convert('L').resize((200, 150))
    return sum(v < 235 for v in im.get_flattened_data()) < 0.03 * 200 * 150
for path in sorted(glob.glob('figures/*map*.png')):
    if not blank(open(path, 'rb').read()):
        continue
    gh = subprocess.run(['git', 'show', f'crowd-main:{path}'], capture_output=True).stdout
    if gh and not blank(gh):
        open(path, 'wb').write(gh)
        print(f'{path}: blank here, the GitHub copy used')
    else:
        print(f'{path}: blank, and no good GitHub copy')
PY
# the videos each person added in the last 10 days, from the credits analysis.py just updated: the review hub's /added
python "$REPO/dashboards/added_videos.py" $W "$REPO/_output/proposals/added_videos.json"
python "$REPO/dashboards/dataset_page.py"
