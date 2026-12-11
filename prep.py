"""Step 1: build the cleaned scouting report data set.

Loads the ESPN prospect profiles and nflverse draft picks, keeps the pre-draft
scouting reports for the 2016 to 2021 drafts, cleans the text, and joins each
drafted player to his NFL career outcomes.

Usage: python prep.py <data_dir> reports.csv
"""

import html
import re
import sys

import pandas as pd

data_dir = sys.argv[1]
output_path = sys.argv[2]

prospects = pd.read_csv(f"{data_dir}/nfl-draft-data/nfl_draft_prospects.csv")
profiles = pd.read_csv(f"{data_dir}/nfl-draft-data/nfl_draft_profiles.csv")
draft_picks = pd.read_csv(f"{data_dir}/draft_picks.csv")

# Attach each profile's text to the player's draft info.
# I only use the "text1" column: for 2016-2021 it is the pre-draft scouting report.
# Other columns (and earlier years) sometimes describe the player AFTER the draft
# and name the team that picked him, which would leak the outcome.
prospect_cols = [
    "player_id",
    "draft_year",
    "player_name",
    "pos_abbr",
    "school",
    "overall",
    "round",
    "grade",
    "ovr_rk",
]
reports = profiles[["player_id", "text1"]].merge(
    prospects[prospect_cols], on="player_id"
)
reports = reports[
    reports.draft_year.between(2016, 2021) & reports.text1.notna()
].copy()


def clean_text(raw_text):
    """Decode HTML characters, strip HTML tags, and collapse extra whitespace."""
    text = html.unescape(str(raw_text))
    text = re.sub(r"<[^>]+>", " ", text)
    return re.sub(r"\s+", " ", text).strip()


reports["text"] = reports.text1.map(clean_text)

# Many reports end with a byline or time stamp like "-- Steve Muench" or
# "-- March 2020". Save it in its own column, then remove it from the text so the
# model can't use the analyst's name as a shortcut.
byline_pattern = r"--\s*([A-Z][\w\.\' ]{3,30})\s*$"
reports["author"] = reports.text.str.extract(byline_pattern)[0]
reports["text"] = reports.text.str.replace(
    r"--\s*[A-Z][\w\.\' ]{3,30}\s*$", "", regex=True
).str.strip()

# Drop very short reports (fewer than 20 words), which are mostly empty stubs.
reports["n_words"] = reports.text.str.split().str.len()
reports = reports[reports.n_words >= 20]

# Group ESPN's detailed position labels into broader position groups.
position_groups = {
    "QB": "QB",
    "RB": "RB",
    "FB": "RB",
    "WR": "WR",
    "TE": "TE",
    "OT": "OL",
    "OG": "OL",
    "C": "OL",
    "G": "OL",
    "T": "OL",
    "OL": "OL",
    "DE": "DL",
    "DT": "DL",
    "DL": "DL",
    "NT": "DL",
    "EDGE": "DL",
    "OLB": "LB",
    "ILB": "LB",
    "LB": "LB",
    "CB": "DB",
    "S": "DB",
    "DB": "DB",
    "FS": "DB",
    "SS": "DB",
    "PK": "ST",
    "K": "ST",
    "P": "ST",
    "LS": "ST",
}
reports["pos_group"] = reports.pos_abbr.map(position_groups).fillna("OTHER")

# Join career outcomes from nflverse. Draft year + overall pick number identifies
# each drafted player exactly, so I join on those instead of on names (names are
# spelled differently across sources, like "Mo Hurst" vs "Maurice Hurst Jr.").
career_cols = [
    "draft_year",
    "overall",
    "pfr_player_name",
    "seasons_started",
    "w_av",
    "games",
]
draft_picks = draft_picks.rename(columns={"season": "draft_year", "pick": "overall"})[
    career_cols
]
reports = reports.merge(draft_picks, on=["draft_year", "overall"], how="left")
reports["drafted"] = reports.overall.notna()

# Sanity checks: position counts, and a sample of last names that don't match
# between ESPN and nflverse (these should only be spelling differences).
print(reports.pos_group.value_counts().to_dict())
last_name_espn = reports.player_name.str.split().str[-1]
last_name_nflverse = reports.pfr_player_name.str.split().str[-1]
name_mismatches = reports[reports.drafted & (last_name_espn != last_name_nflverse)]
print(
    "name mismatch sample:",
    name_mismatches[["player_name", "pfr_player_name"]].head(8).values.tolist(),
)

reports.drop(columns="text1").to_csv(output_path, index=False)
print(len(reports), reports.drafted.sum(), reports.w_av.notna().sum())
