"""
Extract six visual-dimension feature groups for a folder of images.

Kaggle example:
  python extract_dataset_features.py \
    --image-dir /kaggle/input/your-dataset-name \
    --output-csv /kaggle/working/image_style_features.csv
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
from tqdm import tqdm

import dimensions


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
DIMENSION_NAMES = [
    "color_style",
    "brushwork_style",
    "composition_style",
    "lighting_style",
    "line_character",
    "shading_style",
]


def iter_image_paths(image_dir: str | Path) -> list[Path]:
    image_dir = Path(image_dir)
    return sorted(
        path
        for path in image_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def json_dump(value) -> str:
    return json.dumps(value, ensure_ascii=False)


def extract_row(image_path: Path) -> dict:
    attrs = dimensions.extract_all_attributes(str(image_path))

    row = {
        "image_name": image_path.name,
        "image_path": str(image_path),
    }

    # These six columns preserve the exact structure expected by style_similarity.py.
    for dimension in DIMENSION_NAMES:
        row[dimension] = json_dump(attrs[dimension])

    return row


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--image-dir", required=True)
    parser.add_argument(
        "--output-csv",
        default="/kaggle/working/image_style_features.csv",
    )
    parser.add_argument(
        "--failed-csv",
        default="/kaggle/working/failed_images.csv",
    )
    args = parser.parse_args()

    # Kaggle has no GUI display, so disable cv2.imshow/debug image writes.
    dimensions.DEBUG_VISUALS = False

    image_paths = iter_image_paths(args.image_dir)
    print(f"Found {len(image_paths)} images")

    rows = []
    failed = []

    for image_path in tqdm(image_paths, desc="Extracting features"):
        try:
            rows.append(extract_row(image_path))
        except Exception as exc:
            failed.append({"image_path": str(image_path), "error": str(exc)})

    pd.DataFrame(rows).to_csv(args.output_csv, index=False)
    print(f"Saved features: {args.output_csv}")
    print(f"Successful images: {len(rows)}")
    print(f"Failed images: {len(failed)}")

    if failed:
        pd.DataFrame(failed).to_csv(args.failed_csv, index=False)
        print(f"Saved failed image log: {args.failed_csv}")


if __name__ == "__main__":
    main()
