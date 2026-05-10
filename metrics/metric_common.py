from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DIMENSION_NAMES = [
    "color_style",
    "brushwork_style",
    "composition_style",
    "lighting_style",
    "line_character",
    "shading_style",
]
DEFAULT_WEIGHTS = {dimension: 1.0 / len(DIMENSION_NAMES) for dimension in DIMENSION_NAMES}
FEATURE_CSV_PATH = PROJECT_ROOT / "image_style_features.csv"
FEATURE_STATS_PATH = PROJECT_ROOT / "feature_stats.json"
STRICT_MATCH_TOLERANCE = 0.25
FEATURE_ROWS: list[dict] | None = None
FEATURE_INDEX: dict[str, dict] | None = None


def _load_feature_stats() -> dict:
    if not FEATURE_STATS_PATH.exists():
        return {}
    with FEATURE_STATS_PATH.open("r", encoding="utf-8") as file:
        return json.load(file)


FEATURE_STATS = _load_feature_stats()


def read_export(path: str | Path) -> list[dict]:
    csv_path = Path(path).expanduser()
    with csv_path.open("r", encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    if not rows:
        raise ValueError(f"No rows found in {csv_path}")
    return rows


def recommendation_items(rows: list[dict], recommendation_type: str = "main") -> list[dict]:
    items = []
    for row in rows:
        row_type = (row.get("recommendation_type") or "main").strip().lower()
        if row_type != recommendation_type:
            continue
        items.append(
            {
                "id": row.get("id") or row.get("filename") or row.get("filepath"),
                "filename": row.get("filename", ""),
                "filepath": row.get("filepath", ""),
                "artist": row.get("artist", ""),
                "genre": row.get("genre", ""),
            }
        )
    return items


def profile_attrs(rows: list[dict]) -> dict:
    for row in rows:
        raw_profile = row.get("profile_json")
        if raw_profile:
            return json.loads(raw_profile)
    seed_ids = [
        item.strip()
        for item in str(rows[0].get("seed_ids") or "").split("|")
        if item.strip()
    ]
    seed_attrs = []
    for seed_id in seed_ids:
        row = find_feature_row_by_any_key(seed_id)
        if row is not None:
            seed_attrs.append(attrs_from_feature_row(row))
    if seed_attrs:
        return average_attrs(seed_attrs)
    raise ValueError("No profile_json value or resolvable seed_ids were found in the CSV.")


def json_load_cell(value) -> dict:
    if isinstance(value, dict):
        return value
    if value is None or value == "":
        raise ValueError("Missing feature cell.")
    return json.loads(value)


def row_item_id(row: dict) -> str:
    for column in ("image_name", "filename", "image_path", "filepath"):
        if row.get(column):
            return str(row[column])
    return ""


def row_filepath(row: dict) -> str:
    for column in ("filepath", "image_path", "path"):
        if row.get(column):
            return str(row[column])
    return row_item_id(row)


def local_image_key(path_value: str) -> str:
    path = Path(path_value)
    parts = path.parts
    for marker in ("wikiart_5k", "wikiart_images"):
        if marker in parts:
            index = parts.index(marker)
            return "/".join(parts[index + 1 :])
    if len(parts) >= 2:
        return "/".join(parts[-2:])
    return path.name


def strip_upload_prefix(filename: str) -> str:
    return re.sub(r"^\d+(?:\.\d+)?_", "", str(filename or ""))


def load_feature_rows() -> list[dict]:
    global FEATURE_ROWS
    if FEATURE_ROWS is not None:
        return FEATURE_ROWS
    with FEATURE_CSV_PATH.open("r", encoding="utf-8", newline="") as file:
        FEATURE_ROWS = list(csv.DictReader(file))
    return FEATURE_ROWS


def build_feature_index() -> dict[str, dict]:
    index = {}
    for row in load_feature_rows():
        values = {row_item_id(row), row_filepath(row)}
        values |= {Path(value).name for value in list(values) if value}
        values |= {local_image_key(value) for value in list(values) if value}
        values |= {strip_upload_prefix(value) for value in list(values) if value}
        values |= {strip_upload_prefix(Path(value).name) for value in list(values) if value}
        for value in values:
            if value:
                index.setdefault(value, row)
    return index


def get_feature_index() -> dict[str, dict]:
    global FEATURE_INDEX
    if FEATURE_INDEX is None:
        FEATURE_INDEX = build_feature_index()
    return FEATURE_INDEX


def find_feature_row_by_any_key(item_id: str) -> dict | None:
    lookup = get_feature_index()
    keys = [
        str(item_id or ""),
        Path(str(item_id or "")).name,
        local_image_key(str(item_id or "")),
        strip_upload_prefix(str(item_id or "")),
        strip_upload_prefix(Path(str(item_id or "")).name),
    ]
    return next((lookup[key] for key in keys if key and key in lookup), None)


def average_values(values: list):
    values = [value for value in values if value is not None]
    if not values:
        return None
    first = values[0]
    if isinstance(first, dict):
        return {key: average_values([value.get(key) for value in values]) for key in first.keys()}
    if isinstance(first, list):
        arrays = [np.array(value, dtype=float) for value in values]
        return np.mean(arrays, axis=0).tolist()
    if isinstance(first, (int, float, np.integer, np.floating)):
        return float(np.mean(values))
    if isinstance(first, str):
        return values[0]
    return first


def average_attrs(attrs_list: list[dict]) -> dict:
    return {
        dimension: average_values([attrs[dimension] for attrs in attrs_list])
        for dimension in DIMENSION_NAMES
    }


def attrs_from_feature_row(row: dict) -> dict:
    return {dimension: json_load_cell(row[dimension]) for dimension in DIMENSION_NAMES}


def attrs_for_artwork_item(item: dict) -> dict | None:
    lookup = get_feature_index()
    keys = [
        str(item.get("id") or ""),
        str(item.get("filename") or ""),
        str(item.get("filepath") or ""),
        Path(str(item.get("filepath") or "")).name,
        local_image_key(str(item.get("filepath") or "")),
    ]
    row = next((lookup[key] for key in keys if key and key in lookup), None)
    if row is None:
        return None
    try:
        return attrs_from_feature_row(row)
    except Exception:
        return None


def _stats_bounds(*keys: str, default_low: float, default_high: float) -> tuple[float, float]:
    node = FEATURE_STATS
    for key in keys:
        if not isinstance(node, dict) or key not in node:
            return default_low, default_high
        node = node[key]
    if "scale_min" in node and "scale_max" in node:
        return float(node["scale_min"]), float(node["scale_max"])
    if "p01" in node and "p99" in node:
        return float(node["p01"]), float(node["p99"])
    return default_low, default_high


def _scale_01(value: float, low: float, high: float) -> float:
    value = float(np.clip(value, low, high))
    return (value - low) / (high - low + 1e-12)


def _feature(name: str, value: float, low: float, high: float) -> dict:
    return {"name": name, "scaled": float(_scale_01(value, low, high))}


def _stats_feature(name: str, value: float, *stats_keys: str, default_low: float, default_high: float) -> dict:
    low, high = _stats_bounds(*stats_keys, default_low=default_low, default_high=default_high)
    return _feature(name, value, low, high)


def _palette_features(palette: list[list[int]]) -> list[dict]:
    colors = sorted(palette, key=lambda rgb: (sum(rgb), rgb[0], rgb[1], rgb[2]))
    low, high = _stats_bounds("color_style", "dominant_palette", default_low=0, default_high=255)
    features = []
    for index, (r, g, b) in enumerate(colors, start=1):
        features.extend(
            [
                _feature(f"dominant_palette_{index}_r", r, low, high),
                _feature(f"dominant_palette_{index}_g", g, low, high),
                _feature(f"dominant_palette_{index}_b", b, low, high),
            ]
        )
    return features


def dimension_features(attrs: dict) -> dict[str, list[dict]]:
    color = attrs["color_style"]
    brush = attrs["brushwork_style"]
    comp = attrs["composition_style"]
    light = attrs["lighting_style"]
    line = attrs["line_character"]
    shading = attrs["shading_style"]
    tonal = shading["tonal_distribution"]
    return {
        "color_style": [
            _stats_feature("avg_saturation", color["avg_saturation"], "color_style", "avg_saturation", default_low=0, default_high=255),
            _stats_feature("avg_brightness", color["avg_brightness"], "color_style", "avg_brightness", default_low=0, default_high=255),
            _stats_feature("hue_variance", color["hue_variance"], "color_style", "hue_variance", default_low=0, default_high=1800),
            *_palette_features(color["dominant_palette"]),
        ],
        "brushwork_style": [
            _stats_feature("edge_density", brush["edge_density"], "brushwork_style", "edge_density", default_low=0, default_high=0.16),
            _stats_feature("texture_roughness", brush["texture_roughness"], "brushwork_style", "texture_roughness", default_low=0, default_high=180),
            _stats_feature("stroke_direction_chaos", brush["stroke_direction_chaos"], "brushwork_style", "stroke_direction_chaos", default_low=0, default_high=float(np.pi**2)),
        ],
        "composition_style": [
            _stats_feature("center_offset_x", comp["center_offset_x"], "composition_style", "center_offset_x", default_low=-1, default_high=1),
            _stats_feature("center_offset_y", comp["center_offset_y"], "composition_style", "center_offset_y", default_low=-1, default_high=1),
            _stats_feature("horizontal_balance", comp["horizontal_balance"], "composition_style", "horizontal_balance", default_low=0, default_high=3),
            _stats_feature("vertical_balance", comp["vertical_balance"], "composition_style", "vertical_balance", default_low=0, default_high=3),
        ],
        "lighting_style": [
            _stats_feature("avg_brightness", light["avg_brightness"], "lighting_style", "avg_brightness", default_low=0, default_high=255),
            _stats_feature("contrast", light["contrast"], "lighting_style", "contrast", default_low=0, default_high=128),
            _stats_feature("shadow_ratio", light["shadow_ratio"], "lighting_style", "shadow_ratio", default_low=0, default_high=1),
            _stats_feature("highlight_ratio", light["highlight_ratio"], "lighting_style", "highlight_ratio", default_low=0, default_high=1),
        ],
        "line_character": [
            _stats_feature("contour_regularity", line["contour_regularity"], "line_character", "contour_regularity", default_low=0, default_high=1),
        ],
        "shading_style": [
            _stats_feature("tonal_distribution.shadows", tonal["shadows"], "shading_style", "tonal_distribution", "shadows", default_low=0, default_high=1),
            _stats_feature("tonal_distribution.midtones", tonal["midtones"], "shading_style", "tonal_distribution", "midtones", default_low=0, default_high=1),
            _stats_feature("tonal_distribution.highlights", tonal["highlights"], "shading_style", "tonal_distribution", "highlights", default_low=0, default_high=1),
            _stats_feature("gradient_bimodality", shading["gradient_bimodality"], "shading_style", "gradient_bimodality", default_low=0, default_high=1),
        ],
    }


def dimension_similarity_scores(attrs_a: dict, attrs_b: dict) -> dict[str, float]:
    features_a = dimension_features(attrs_a)
    features_b = dimension_features(attrs_b)
    scores = {}
    for dimension in DIMENSION_NAMES:
        if dimension == "color_style":
            by_name_a = {feature["name"]: feature for feature in features_a[dimension]}
            by_name_b = {feature["name"]: feature for feature in features_b[dimension]}
            component_scores = [
                max(0.0, 1.0 - abs(by_name_a[name]["scaled"] - by_name_b[name]["scaled"]) / STRICT_MATCH_TOLERANCE)
                for name in ("avg_saturation", "avg_brightness", "hue_variance")
            ]
            palette_scores = [
                max(0.0, 1.0 - abs(feature["scaled"] - by_name_b[feature["name"]]["scaled"]) / STRICT_MATCH_TOLERANCE)
                for feature in features_a[dimension]
                if feature["name"].startswith("dominant_palette_")
            ]
            component_scores.append(float(np.mean(palette_scores)) if palette_scores else 0.0)
            scores[dimension] = float(np.mean(component_scores))
            continue
        feature_scores = [
            max(0.0, 1.0 - abs(feature_a["scaled"] - feature_b["scaled"]) / STRICT_MATCH_TOLERANCE)
            for feature_a, feature_b in zip(features_a[dimension], features_b[dimension])
        ]
        scores[dimension] = float(np.mean(feature_scores)) if feature_scores else 0.0
    return scores


def weighted_harmonic_mean(scores: dict[str, float], weights: dict[str, float]) -> float:
    denominator = 0.0
    weighted_total = 0.0
    for dimension in DIMENSION_NAMES:
        weight = weights[dimension]
        score = max(0.0, float(scores.get(dimension, 0.0)))
        if score <= 0.0:
            return 0.0
        weighted_total += weight
        denominator += weight / score
    return float(weighted_total / denominator) if denominator else 0.0


def sim_eval(attrs_a: dict, attrs_b: dict) -> float:
    return weighted_harmonic_mean(dimension_similarity_scores(attrs_a, attrs_b), DEFAULT_WEIGHTS)


def diversity(items: list[dict]) -> float:
    attrs_list = [attrs for attrs in (attrs_for_artwork_item(item) for item in items) if attrs is not None]
    if len(attrs_list) <= 1:
        return 0.0
    total_difference = 0.0
    comparisons = 0
    for i, attrs_i in enumerate(attrs_list):
        for j, attrs_j in enumerate(attrs_list):
            if i == j:
                continue
            total_difference += 1.0 - sim_eval(attrs_i, attrs_j)
            comparisons += 1
    return float(total_difference / comparisons) if comparisons else 0.0


def relevance(profile: dict, items: list[dict]) -> float:
    similarities = []
    for item in items:
        attrs = attrs_for_artwork_item(item)
        if attrs is not None:
            similarities.append(sim_eval(profile, attrs))
    return float(np.mean(similarities)) if similarities else 0.0


def serendipity(profile: dict, main_items: list[dict], influence_items: list[dict]) -> float:
    main_attrs = [attrs for attrs in (attrs_for_artwork_item(item) for item in main_items) if attrs is not None]
    if not main_attrs:
        return 0.0
    item_scores = []
    for item in influence_items:
        influence_attrs = attrs_for_artwork_item(item)
        if influence_attrs is None:
            continue
        rel = sim_eval(profile, influence_attrs)
        nearest_main_similarity = max(sim_eval(influence_attrs, main_attr) for main_attr in main_attrs)
        item_scores.append(rel * (1.0 - nearest_main_similarity))
    return float(np.mean(item_scores)) if item_scores else 0.0


def write_result(path: str | Path | None, row: dict) -> None:
    if not path:
        return
    output_path = Path(path).expanduser()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    should_write_header = not output_path.exists() or output_path.stat().st_size == 0
    with output_path.open("a", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(row.keys()))
        if should_write_header:
            writer.writeheader()
        writer.writerow(row)


def add_output_arg(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--output-csv",
        help="Optional path for appending the metric result as a CSV row.",
    )
