import pandas as pd

# Load CSV
df = pd.read_csv("/home/ragini/Desktop/sem_8/rec_sys/project/code/wikiart_images/manifest.csv")

# ---------------------------------------------------
# 1. Unique artist list
# ---------------------------------------------------
unique_artists = pd.DataFrame({
    "artist": sorted(df["artist"].dropna().unique())
})

unique_artists.to_csv("unique_artists.csv", index=False)

# ---------------------------------------------------
# 2. Artist - Genre - Count
# ---------------------------------------------------
artist_genre_count = (
    df.groupby(["artist", "genre"])
      .size()
      .reset_index(name="count")
      .sort_values(["artist", "genre"])
)

artist_genre_count.to_csv("artist_genre_count.csv", index=False)

# ---------------------------------------------------
# 3. Artist - Total Count
# ---------------------------------------------------
artist_count = (
    df.groupby("artist")
      .size()
      .reset_index(name="count")
      .sort_values("count", ascending=False)
)

artist_count.to_csv("artist_count.csv", index=False)

# ---------------------------------------------------
# Print samples
# ---------------------------------------------------
print("Unique artists:")
print(unique_artists.head())

print("\nArtist - Genre - Count:")
print(artist_genre_count.head())

print("\nArtist - Total Count:")
print(artist_count.head())