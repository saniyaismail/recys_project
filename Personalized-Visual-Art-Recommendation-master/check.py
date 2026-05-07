from pathlib import Path
import pandas as pd
import shutil

# Files you want in the subset
selected_filenames = [
    "jan-toorop_landscape-with-canal.jpg",
    "pablo-picasso_a-blue-room-a-tub-1901.jpg",
    "giovanni-domenico-tiepolo_rebecca-at-the-well-1751.jpg",
    "luca-signorelli_holy-family-with-st-catherine-1492.jpg",
    "lucian-freud_wasteground-with-houses-paddington-1972.jpg",
    "robert-campin_virgin-and-child-in-an-interior.jpg",
    "gulacsy-lajos_transcience-1912.jpg",
    "ogata-gekko_nihon-hana-zue-1892.jpg",
    "agnolo-bronzino_galatea-and-pygmalion.jpg",
    "giorgio-vasari_the-studio-of-the-painter.jpg",
]

# Update these paths
manifest_path = "manifest.csv"
source_dataset_root = Path("https://www.kaggle.com/datasets/saniyakondkar1/wikiart-2k")
subset_root = Path("subset_images")

# Read manifest
df = pd.read_csv(manifest_path)

# Keep only requested images
subset_df = df[df["filename"].isin(selected_filenames)].copy()

print(f"Found {len(subset_df)} matching rows")

# Copy images
missing = []
copied = []

for _, row in subset_df.iterrows():
    rel_path = Path(row["filepath"])   # e.g. wikiart_5k/Expressionism/xxx.jpg
    src = source_dataset_root / rel_path
    dst = subset_root / rel_path

    if src.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        copied.append(str(dst))
    else:
        missing.append(str(src))

# Save subset manifest too
subset_root.mkdir(parents=True, exist_ok=True)
subset_df.to_csv(subset_root / "manifest_subset.csv", index=False)

print(f"Copied {len(copied)} images")
if missing:
    print("\nMissing files:")
    for m in missing:
        print(m)
