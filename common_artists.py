import pandas as pd
import re

# =========================================================
# LOAD DATASETS
# =========================================================

df_main = pd.read_csv("/home/ragini/Desktop/sem_8/rec_sys/project/code/wikiart_images/manifest.csv")
df_meta = pd.read_csv("/home/ragini/Desktop/sem_8/rec_sys/project/code/PainterPalette.csv")

# =========================================================
# NORMALIZATION FUNCTION
# =========================================================

def normalize_artist_name(name):

    if pd.isna(name):
        return ""

    name = str(name).lower().strip()

    # replace separators with spaces
    name = re.sub(r"[-_]", " ", name)

    # remove special characters
    name = re.sub(r"[^\w\s]", "", name)

    # remove extra spaces
    name = re.sub(r"\s+", " ", name).strip()

    return name

# =========================================================
# GET UNIQUE ARTISTS
# =========================================================

artists_main = set(
    df_main["artist"]
    .dropna()
    .astype(str)
    .apply(normalize_artist_name)
)

artists_meta = set(
    df_meta["artist"]
    .dropna()
    .astype(str)
    .apply(normalize_artist_name)
)

# =========================================================
# UNCOMMON ARTISTS
# Artists present in main dataset but NOT in metadata
# =========================================================

uncommon_artists = sorted(artists_main - artists_meta)

print(f"Artists in main dataset      : {len(artists_main)}")
print(f"Artists in metadata dataset  : {len(artists_meta)}")
print(f"Uncommon artists count       : {len(uncommon_artists)}")

# =========================================================
# SAVE CSV
# =========================================================

uncommon_artists_df = pd.DataFrame({
    "artist": uncommon_artists
})

uncommon_artists_df.to_csv("uncommon_artists.csv", index=False)

# =========================================================
# PRINT FULL LIST
# =========================================================

print("\nUncommon Artists List:\n")

for artist in uncommon_artists:
    print(artist)

print("\nSample uncommon artists:")
print(uncommon_artists_df.head())