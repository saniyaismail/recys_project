"""
Numeric visual-dimension similarity from dimensions.py.

Important:
  - Categorical labels are NOT used.
  - The vector contains only numeric measurements from the extractor:
    scalar dimensions, tonal distribution, and dominant palette RGB values.
  - Numeric values are min-max scaled so features with large raw ranges do not
    dominate features with small raw ranges.

Examples:
  python3 style_similarity.py image1.jpg image2.jpg
  python3 style_similarity.py --top-k 5 query.jpg /path/to/image_folder
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")

from dimensions import extract_all_attributes


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
DEBUG_OUTPUT_NAMES = {"centroid_debug.png", "contours.png", "edges.png", "heatmap.png"}
STRICT_MATCH_TOLERANCE = 0.25
FEATURE_STATS_PATH = Path(__file__).with_name("feature_stats.json")


def _load_feature_stats() -> dict:
    if not FEATURE_STATS_PATH.exists():
        return {}
    with FEATURE_STATS_PATH.open("r", encoding="utf-8") as file:
        return json.load(file)


FEATURE_STATS = _load_feature_stats()


def _stats_bounds(
    *keys: str,
    default_low: float,
    default_high: float,
) -> tuple[float, float]:
    """
    Return percentile scaling bounds from feature_stats.json.

    p01-p99 keeps scaling dataset-aware while clipping extreme outliers. If the
    stats file is unavailable, the hand-picked fallback ranges keep the script
    runnable.
    """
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
    return {
        "name": name,
        "raw": float(value),
        "scaled": float(_scale_01(value, low, high)),
        "scale_low": float(low),
        "scale_high": float(high),
    }


def _stats_feature(
    name: str,
    value: float,
    *stats_keys: str,
    default_low: float,
    default_high: float,
) -> dict:
    low, high = _stats_bounds(
        *stats_keys,
        default_low=default_low,
        default_high=default_high,
    )
    return _feature(name, value, low, high)


def _palette_features(palette: list[list[int]]) -> list[dict]:
    """
    Convert dominant palette to stable numeric features.

    KMeans cluster order is not semantically meaningful, so colors are sorted by
    brightness and then RGB values before flattening into named RGB components.
    """
    colors = sorted(palette, key=lambda rgb: (sum(rgb), rgb[0], rgb[1], rgb[2]))
    low, high = _stats_bounds(
        "color_style",
        "dominant_palette",
        default_low=0,
        default_high=255,
    )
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
    """Return named numeric features grouped by visual dimension."""
    color = attrs["color_style"]
    brush = attrs["brushwork_style"]
    comp = attrs["composition_style"]
    light = attrs["lighting_style"]
    line = attrs["line_character"]
    shading = attrs["shading_style"]
    tonal = shading["tonal_distribution"]

    return {
        "color_style": [
            _stats_feature(
                "avg_saturation",
                color["avg_saturation"],
                "color_style",
                "avg_saturation",
                default_low=0,
                default_high=255,
            ),
            _stats_feature(
                "avg_brightness",
                color["avg_brightness"],
                "color_style",
                "avg_brightness",
                default_low=0,
                default_high=255,
            ),
            _stats_feature(
                "hue_variance",
                color["hue_variance"],
                "color_style",
                "hue_variance",
                default_low=0,
                default_high=1800,
            ),
            *_palette_features(color["dominant_palette"]),
        ],
        "brushwork_style": [
            _stats_feature(
                "edge_density",
                brush["edge_density"],
                "brushwork_style",
                "edge_density",
                default_low=0,
                default_high=0.16,
            ),
            _stats_feature(
                "texture_roughness",
                brush["texture_roughness"],
                "brushwork_style",
                "texture_roughness",
                default_low=0,
                default_high=180,
            ),
            _stats_feature(
                "stroke_direction_chaos",
                brush["stroke_direction_chaos"],
                "brushwork_style",
                "stroke_direction_chaos",
                default_low=0,
                default_high=np.pi**2,
            ),
        ],
        "composition_style": [
            _stats_feature(
                "center_offset_x",
                comp["center_offset_x"],
                "composition_style",
                "center_offset_x",
                default_low=-1,
                default_high=1,
            ),
            _stats_feature(
                "center_offset_y",
                comp["center_offset_y"],
                "composition_style",
                "center_offset_y",
                default_low=-1,
                default_high=1,
            ),
            _stats_feature(
                "horizontal_balance",
                comp["horizontal_balance"],
                "composition_style",
                "horizontal_balance",
                default_low=0,
                default_high=3,
            ),
            _stats_feature(
                "vertical_balance",
                comp["vertical_balance"],
                "composition_style",
                "vertical_balance",
                default_low=0,
                default_high=3,
            ),
        ],
        "lighting_style": [
            _stats_feature(
                "avg_brightness",
                light["avg_brightness"],
                "lighting_style",
                "avg_brightness",
                default_low=0,
                default_high=255,
            ),
            _stats_feature(
                "contrast",
                light["contrast"],
                "lighting_style",
                "contrast",
                default_low=0,
                default_high=128,
            ),
            _stats_feature(
                "shadow_ratio",
                light["shadow_ratio"],
                "lighting_style",
                "shadow_ratio",
                default_low=0,
                default_high=1,
            ),
            _stats_feature(
                "highlight_ratio",
                light["highlight_ratio"],
                "lighting_style",
                "highlight_ratio",
                default_low=0,
                default_high=1,
            ),
        ],
        "line_character": [
            _stats_feature(
                "contour_regularity",
                line["contour_regularity"],
                "line_character",
                "contour_regularity",
                default_low=0,
                default_high=1,
            ),
        ],
        "shading_style": [
            _stats_feature(
                "tonal_distribution.shadows",
                tonal["shadows"],
                "shading_style",
                "tonal_distribution",
                "shadows",
                default_low=0,
                default_high=1,
            ),
            _stats_feature(
                "tonal_distribution.midtones",
                tonal["midtones"],
                "shading_style",
                "tonal_distribution",
                "midtones",
                default_low=0,
                default_high=1,
            ),
            _stats_feature(
                "tonal_distribution.highlights",
                tonal["highlights"],
                "shading_style",
                "tonal_distribution",
                "highlights",
                default_low=0,
                default_high=1,
            ),
            _stats_feature(
                "gradient_bimodality",
                shading["gradient_bimodality"],
                "shading_style",
                "gradient_bimodality",
                default_low=0,
                default_high=1,
            ),
        ],
    }


def _features_to_vector(features: list[dict]) -> np.ndarray:
    return np.array([feature["scaled"] for feature in features], dtype=np.float32)


def dimension_vectors(attrs: dict) -> dict[str, np.ndarray]:
    """Return one numeric vector per visual dimension."""
    return {
        name: _features_to_vector(features)
        for name, features in dimension_features(attrs).items()
    }


def _ordered_dimension_names() -> list[str]:
    return [
        "color_style",
        "brushwork_style",
        "composition_style",
        "lighting_style",
        "line_character",
        "shading_style",
    ]


def _flatten_vectors(vectors: dict[str, np.ndarray]) -> np.ndarray:
    return np.concatenate([vectors[name] for name in _ordered_dimension_names()])


def _flatten_features(features: dict[str, list[dict]]) -> list[dict]:
    flattened = []
    for dimension in _ordered_dimension_names():
        for feature in features[dimension]:
            flattened.append({"dimension": dimension, **feature})
    return flattened


def attributes_to_vector(attrs: dict) -> np.ndarray:
    """
    Convert dimensions.py output into one numeric-only vector.

    String labels are intentionally ignored because they are for explainability:
      color_mood, rendering_style, composition_type, light_source_quadrant,
      lighting_type, line_type, art_style_hint, shading_style.
    """
    return _flatten_vectors(dimension_vectors(attrs))


def image_to_dimension_vector(image_path: str | Path) -> np.ndarray:
    return attributes_to_vector(extract_all_attributes(str(image_path)))


def cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    norm_a = float(np.linalg.norm(vec_a))
    norm_b = float(np.linalg.norm(vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return float(np.dot(vec_a, vec_b) / (norm_a * norm_b))


def image_similarity(image_a: str | Path, image_b: str | Path) -> float:
    return dimension_balanced_similarity(
        extract_all_attributes(str(image_a)),
        extract_all_attributes(str(image_b)),
    )


def _component_contributions(vec_a: np.ndarray, vec_b: np.ndarray) -> np.ndarray:
    norm_a = float(np.linalg.norm(vec_a))
    norm_b = float(np.linalg.norm(vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return np.zeros_like(vec_a, dtype=np.float32)
    return (vec_a * vec_b) / (norm_a * norm_b)


def _strict_feature_similarity(scaled_abs_diff: float) -> float:
    """A stricter closeness score: 0 once the scaled difference reaches 0.25."""
    return max(0.0, 1.0 - (scaled_abs_diff / STRICT_MATCH_TOLERANCE))


def _feature_pair_score(feature_a: dict, feature_b: dict) -> float:
    return _strict_feature_similarity(abs(feature_a["scaled"] - feature_b["scaled"]))


def _color_component_scores(
    color_features_a: list[dict],
    color_features_b: list[dict],
) -> dict[str, float]:
    """
    Score color as four equal components:
      1. saturation
      2. brightness
      3. hue variance
      4. dominant palette

    The palette still uses all 15 RGB values internally, but they are averaged
    into one palette_score so palette does not dominate the color dimension.
    """
    by_name_a = {feature["name"]: feature for feature in color_features_a}
    by_name_b = {feature["name"]: feature for feature in color_features_b}

    saturation_score = _feature_pair_score(
        by_name_a["avg_saturation"],
        by_name_b["avg_saturation"],
    )
    brightness_score = _feature_pair_score(
        by_name_a["avg_brightness"],
        by_name_b["avg_brightness"],
    )
    hue_score = _feature_pair_score(
        by_name_a["hue_variance"],
        by_name_b["hue_variance"],
    )

    palette_scores = [
        _feature_pair_score(feature_a, by_name_b[feature_a["name"]])
        for feature_a in color_features_a
        if feature_a["name"].startswith("dominant_palette_")
    ]
    palette_score = float(np.mean(palette_scores)) if palette_scores else 0.0

    global_color_score = float(
        np.mean(
            [
                saturation_score,
                brightness_score,
                hue_score,
                palette_score,
            ]
        )
    )

    return {
        "saturation_score": saturation_score,
        "brightness_score": brightness_score,
        "hue_score": hue_score,
        "palette_score": palette_score,
        "global_color_score": global_color_score,
    }


def _mismatch_severity(scaled_abs_diff: float) -> str:
    if scaled_abs_diff >= 0.25:
        return "high"
    if scaled_abs_diff >= 0.15:
        return "medium"
    if scaled_abs_diff >= 0.08:
        return "mild"
    return "low"


def _dimension_feature_scores(
    features_a: dict[str, list[dict]],
    features_b: dict[str, list[dict]],
) -> dict[str, list[float]]:
    scores = {}
    for name in _ordered_dimension_names():
        if name == "color_style":
            color_scores = _color_component_scores(features_a[name], features_b[name])
            scores[name] = [
                color_scores["saturation_score"],
                color_scores["brightness_score"],
                color_scores["hue_score"],
                color_scores["palette_score"],
            ]
            continue

        scores[name] = [
            _feature_pair_score(feature_a, feature_b)
            for feature_a, feature_b in zip(features_a[name], features_b[name])
        ]
    return scores


def _harmonic_mean(values: list[float], epsilon: float = 1e-6) -> float:
    if not values:
        return 0.0
    if any(value <= 0.0 for value in values):
        return 0.0
    return float(len(values) / sum(1.0 / max(value, epsilon) for value in values))


def dimension_balanced_similarity(attrs_a: dict, attrs_b: dict) -> float:
    """
    Final ranking score.

    This intentionally does not use cosine over the concatenated positive vector,
    because that makes almost every pair look similar. Instead:
      1. Compare matching numeric features with strict distance similarity.
      2. Average feature scores within each dimension.
      3. Combine dimensions with harmonic mean, so one weak dimension strongly
         lowers the final score.
    """
    features_a = dimension_features(attrs_a)
    features_b = dimension_features(attrs_b)
    feature_scores = _dimension_feature_scores(features_a, features_b)
    dimension_scores = [
        float(np.mean(feature_scores[name]))
        for name in _ordered_dimension_names()
    ]
    return _harmonic_mean(dimension_scores)


def similarity_breakdown(image_a: str | Path, image_b: str | Path) -> dict:
    attrs_a = extract_all_attributes(str(image_a))
    attrs_b = extract_all_attributes(str(image_b))

    features_a = dimension_features(attrs_a)
    features_b = dimension_features(attrs_b)
    vectors_a = {
        name: _features_to_vector(features)
        for name, features in features_a.items()
    }
    vectors_b = {
        name: _features_to_vector(features)
        for name, features in features_b.items()
    }

    total_vec_a = _flatten_vectors(vectors_a)
    total_vec_b = _flatten_vectors(vectors_b)
    total_contributions = _component_contributions(total_vec_a, total_vec_b)
    flat_features_a = _flatten_features(features_a)
    flat_features_b = _flatten_features(features_b)

    contribution_by_key = {}
    for feature_a, feature_b, contribution in zip(
        flat_features_a,
        flat_features_b,
        total_contributions,
    ):
        key = (feature_a["dimension"], feature_a["name"])
        scaled_abs_diff = abs(feature_a["scaled"] - feature_b["scaled"])
        contribution_by_key[key] = {
            "image_1_raw": feature_a["raw"],
            "image_2_raw": feature_b["raw"],
            "image_1_scaled": feature_a["scaled"],
            "image_2_scaled": feature_b["scaled"],
            "scaled_abs_diff": scaled_abs_diff,
            "feature_similarity": 1.0 - scaled_abs_diff,
            "strict_feature_similarity": _strict_feature_similarity(scaled_abs_diff),
            "mismatch_severity": _mismatch_severity(scaled_abs_diff),
            "total_cosine_contribution": float(contribution),
        }

    dimensions = {}
    for name in _ordered_dimension_names():
        dim_vec_a = vectors_a[name]
        dim_vec_b = vectors_b[name]
        dim_contributions = _component_contributions(dim_vec_a, dim_vec_b)
        dim_similarity = cosine_similarity(dim_vec_a, dim_vec_b)
        feature_rows = []

        for feature_a, feature_b, dim_contribution in zip(
            features_a[name],
            features_b[name],
            dim_contributions,
        ):
            details = contribution_by_key[(name, feature_a["name"])]
            feature_rows.append(
                {
                    "feature": feature_a["name"],
                    "image_1_raw": details["image_1_raw"],
                    "image_2_raw": details["image_2_raw"],
                    "image_1_scaled": details["image_1_scaled"],
                    "image_2_scaled": details["image_2_scaled"],
                    "scaled_abs_diff": details["scaled_abs_diff"],
                    "feature_similarity": details["feature_similarity"],
                    "strict_feature_similarity": details["strict_feature_similarity"],
                    "mismatch_severity": details["mismatch_severity"],
                    "dimension_cosine_contribution": float(dim_contribution),
                    "total_cosine_contribution": details["total_cosine_contribution"],
                }
            )

        dimensions[name] = {
            "cosine_similarity": dim_similarity,
            "mean_feature_similarity": float(
                np.mean([row["feature_similarity"] for row in feature_rows])
            ),
            "mean_strict_feature_similarity": float(
                np.mean([row["strict_feature_similarity"] for row in feature_rows])
            ),
            "features": feature_rows,
        }

        if name == "color_style":
            color_scores = _color_component_scores(features_a[name], features_b[name])
            dimensions[name]["color_component_scores"] = color_scores
            dimensions[name]["mean_strict_feature_similarity"] = color_scores[
                "global_color_score"
            ]

    largest_mismatches = sorted(
        [
            {
                "dimension": dimension_name,
                "feature": row["feature"],
                "image_1_raw": row["image_1_raw"],
                "image_2_raw": row["image_2_raw"],
                "scaled_abs_diff": row["scaled_abs_diff"],
                "feature_similarity": row["feature_similarity"],
                "strict_feature_similarity": row["strict_feature_similarity"],
                "mismatch_severity": row["mismatch_severity"],
                "total_cosine_contribution": row["total_cosine_contribution"],
            }
            for dimension_name, dimension in dimensions.items()
            for row in dimension["features"]
        ],
        key=lambda row: row["scaled_abs_diff"],
        reverse=True,
    )

    feature_scores = _dimension_feature_scores(features_a, features_b)
    dimension_scores = [
        float(np.mean(feature_scores[name]))
        for name in _ordered_dimension_names()
    ]

    return {
        "similarity_score": _harmonic_mean(dimension_scores),
        "diagnostic_cosine_similarity": cosine_similarity(total_vec_a, total_vec_b),
        "dimension_aggregation": "harmonic_mean_of_mean_strict_feature_similarity",
        "largest_feature_mismatches": largest_mismatches[:10],
        "dimensions": dimensions,
    }


def iter_image_paths(folder: str | Path) -> list[Path]:
    folder = Path(folder)
    return sorted(
        path
        for path in folder.rglob("*")
        if path.is_file()
        and path.suffix.lower() in IMAGE_EXTENSIONS
        and path.name not in DEBUG_OUTPUT_NAMES
    )


def top_k_similar(
    query_image: str | Path,
    candidate_images: list[str | Path],
    k: int = 5,
) -> list[tuple[str, float]]:
    query_path = Path(query_image).resolve()
    query_attrs = extract_all_attributes(str(query_image))
    results = []

    for image_path in candidate_images:
        image_path = Path(image_path)
        if image_path.resolve() == query_path:
            continue
        candidate_attrs = extract_all_attributes(str(image_path))
        score = dimension_balanced_similarity(query_attrs, candidate_attrs)
        results.append((str(image_path), score))

    results.sort(key=lambda item: item[1], reverse=True)
    return results[:k]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("query_image")
    parser.add_argument("target", help="Second image path, or folder for --top-k")
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument(
        "--breakdown",
        action="store_true",
        help="For pairwise comparison, include per-dimension cosine similarities.",
    )
    args = parser.parse_args()

    if args.top_k is None:
        score = image_similarity(args.query_image, args.target)
        output = {"similarity_score": score}
        if args.breakdown:
            output = similarity_breakdown(args.query_image, args.target)
        print(json.dumps(output, indent=2))
        return

    candidates = iter_image_paths(args.target)
    results = top_k_similar(args.query_image, candidates, args.top_k)
    print(
        json.dumps(
            [{"image": image_path, "similarity_score": score} for image_path, score in results],
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
