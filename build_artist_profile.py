from __future__ import annotations

import json
import re
from collections import defaultdict

import numpy as np
import pandas as pd
from tqdm import tqdm

from pathlib import Path

import dimensions


# =========================================================
# CONFIG
# =========================================================
IMAGE_ROOT = "/kaggle/input/datasets/saniyakondkar1/wikiart-2k"

MANIFEST_CSV = "/kaggle/input/datasets/raginimetlapalli/manifest/manifest.csv"

INFLUENCE_CSV = "/kaggle/input/datasets/raginimetlapalli/artist-influence-csv/artist_influences_processed.csv"

OUTPUT_CSV = "/kaggle/working/artists_with_influences_profile.csv"


# =========================================================
# NORMALIZATION
# =========================================================

def normalize_artist_name(name):

    if pd.isna(name):
        return ""

    name = str(name).lower().strip()

    name = re.sub(r"[-_]", " ", name)
    name = re.sub(r"[^\w\s]", "", name)
    name = re.sub(r"\s+", " ", name).strip()

    return name


# =========================================================
# LOAD DATA
# =========================================================

df_manifest = pd.read_csv(MANIFEST_CSV)

df_influence = pd.read_csv(INFLUENCE_CSV)

df_manifest["artist_norm"] = (
    df_manifest["artist"]
    .apply(normalize_artist_name)
)

df_influence["artist_norm"] = (
    df_influence["artist"]
    .apply(normalize_artist_name)
)

target_artists = set(df_influence["artist_norm"])

# keep only target artists
df_manifest = df_manifest[
    df_manifest["artist_norm"].isin(target_artists)
]

print(f"Total paintings selected: {len(df_manifest)}")

# =========================================================
# GROUP IMAGE PATHS PER ARTIST
# =========================================================

artist_to_paths = {}

for artist, group in df_manifest.groupby("artist"):

    paths = []

    for rel_path in group["filepath"]:

        full_path = str(Path(IMAGE_ROOT) / rel_path)

        paths.append(full_path)

    artist_to_paths[artist] = paths

# =========================================================
# BUILD ARTIST PROFILES
# =========================================================

rows = []
failed = []

dimensions.DEBUG_VISUALS = False

for artist, image_paths in tqdm(artist_to_paths.items()):

    try:

        profile = dimensions.build_artist_profile(image_paths)

        rows.append({
            "artist": artist,
            "profile": json.dumps(profile)
        })

    except Exception as exc:

        failed.append({
            "artist": artist,
            "error": str(exc)
        })

# =========================================================
# SAVE
# =========================================================

df_profiles = pd.DataFrame(rows)

df_profiles.to_csv(OUTPUT_CSV, index=False)

print(f"\nSaved profiles: {OUTPUT_CSV}")
print(f"Total profiles: {len(df_profiles)}")

# =========================================================
# FAILED LOG
# =========================================================

if failed:

    failed_csv = "/kaggle/working/failed_profiles.csv"

    pd.DataFrame(failed).to_csv(
        failed_csv,
        index=False
    )

    print(f"Failed profiles: {len(failed)}")