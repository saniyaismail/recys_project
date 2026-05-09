import pandas as pd
import ast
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
    """
    Normalize artist names so that:
    
    A.Y. Jackson
    a.y.-jackson
    
    become comparable.
    """

    if pd.isna(name):
        return ""

    name = str(name).lower().strip()

    # replace separators with spaces
    name = re.sub(r"[-_]", " ", name)

    # remove dots/apostrophes/special chars
    name = re.sub(r"[^\w\s]", "", name)

    # remove extra spaces
    name = re.sub(r"\s+", " ", name).strip()

    return name

# =========================================================
# UNIQUE ARTISTS FROM MAIN DATASET
# =========================================================

unique_artists = set(
    df_main["artist"]
    .dropna()
    .astype(str)
    .apply(normalize_artist_name)
)

# =========================================================
# HELPER FUNCTION
# =========================================================

def parse_influence_field(value):

    if pd.isna(value):
        return []

    value = str(value).strip()

    if value == "":
        return []

    # Handle list-like strings
    try:
        parsed = ast.literal_eval(value)

        if isinstance(parsed, list):
            return [str(x).strip() for x in parsed]

    except:
        pass

    # fallback split
    return [x.strip() for x in re.split(r",|;", value) if x.strip()]

# =========================================================
# PROCESS INFLUENCES
# =========================================================

results = []

for _, row in df_meta.iterrows():

    artist_name = str(row["artist"]).strip()

    normalized_artist = normalize_artist_name(artist_name)

    # only artists present in your dataset
    if normalized_artist not in unique_artists:
        continue

    influences = parse_influence_field(row.get("Influencedby"))

    influence_artists = []
    other_influences = []

    for inf in influences:

        normalized_inf = normalize_artist_name(inf)

        # check if influence is another artist
        if normalized_inf in unique_artists:
            influence_artists.append(inf)
        else:
            other_influences.append(inf)

    # KEEP ONLY artists having at least one artist influence
    if len(influence_artists) > 0:

        results.append({
            "artist": artist_name,
            "influence_artists": " | ".join(influence_artists),
            "influence_artists_count": len(influence_artists),
            "other_influences": " | ".join(other_influences),
            "other_influences_count": len(other_influences)
        })

# =========================================================
# SAVE CSV
# =========================================================

df_results = pd.DataFrame(results)

df_results.to_csv("artist_influences_processed.csv", index=False)

print(df_results.head())

print(f"\nTotal artists with artist influences: {len(df_results)}")