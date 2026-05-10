from __future__ import annotations

import json
import os
import sqlite3
import csv
import re
import copy
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
from flask import Flask, jsonify, request, send_file, send_from_directory
from werkzeug.utils import secure_filename

import dimensions
from style_similarity import dimension_balanced_similarity, dimension_features


app = Flask(__name__, static_folder="static")

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
UPLOAD_DIR = DATA_DIR / "uploads"
EXPORT_DIR = DATA_DIR / "recommendation_exports"
DB_PATH = DATA_DIR / "artref_profiles.sqlite3"
FEEDBACK_PATH = DATA_DIR / "user_feedback.json"

FEATURE_CSV_PATH = Path(
    os.environ.get("ARTREF_FEATURE_CSV", BASE_DIR / "image_style_features.csv")
).expanduser()
COLD_START_CSV_PATH = Path(
    os.environ.get("ARTREF_COLD_START_CSV", BASE_DIR / "cold_start_images.csv")
).expanduser()
COLD_START_DIR = Path(
    os.environ.get("ARTREF_COLD_START_DIR", BASE_DIR / "cold_start_images")
).expanduser()
ARTIST_PROFILE_CSV_PATH = Path(
    os.environ.get("ARTREF_ARTIST_PROFILE_CSV", BASE_DIR / "artists_with_influences_profile.csv")
).expanduser()
INFLUENCE_CSV_PATH = Path(
    os.environ.get("ARTREF_INFLUENCE_CSV", BASE_DIR / "artist_influences_processed.csv")
).expanduser()

WIKI_ART_ROOT = Path(
    os.environ.get(
        "WIKI_ART_ROOT",
        BASE_DIR / "wikiart_images",
    )
).expanduser()

# Optional baseline files from the previous LDA page. These are kept separate
# from user profiles, because the baseline is a global model, not a user's taste.
PROJECT_DIR = Path(
    os.environ.get(
        "ARTREF_BASELINE_PROJECT_DIR",
        "Personalized-Visual-Art-Recommendation-master",
    )
).expanduser()
MANIFEST_PATH = Path(os.environ.get("ARTREF_MANIFEST", PROJECT_DIR / "manifest.csv"))
COS_MAT_PATH = Path(
    os.environ.get("ARTREF_COS_MAT", PROJECT_DIR / "resources/matrices/lda/cosine-mat.npy")
)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
DIMENSION_NAMES = [
    "color_style",
    "brushwork_style",
    "composition_style",
    "lighting_style",
    "line_character",
    "shading_style",
]

FEATURE_ROWS: list[dict] | None = None
MANIFEST_ROWS: list[dict] | None = None
ARTIST_PROFILE_ROWS: list[dict] | None = None
INFLUENCE_ROWS: list[dict] | None = None
IMAGE_INDEX: dict[str, Path] | None = None
METADATA_INDEX: dict[str, dict] | None = None
ALPHA = 0.2
INFLUENCE_FEEDBACK_STRENGTH = 0.2
TOP_INFLUENTIAL_ARTISTS = 3
TOP_INFLUENCE_IMAGES = 10
DEFAULT_WEIGHTS = {dimension: 1.0 / len(DIMENSION_NAMES) for dimension in DIMENSION_NAMES}


def utc_now() -> str:
    return datetime.utcnow().isoformat(timespec="seconds")


def init_storage() -> None:
    DATA_DIR.mkdir(exist_ok=True)
    UPLOAD_DIR.mkdir(exist_ok=True)
    EXPORT_DIR.mkdir(exist_ok=True)
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT NOT NULL UNIQUE,
                created_at TEXT NOT NULL,
                last_login_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS profiles (
                user_id INTEGER PRIMARY KEY,
                attrs_json TEXT NOT NULL,
                num_items INTEGER NOT NULL,
                creation_method TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                FOREIGN KEY(user_id) REFERENCES users(id)
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS profile_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                event_type TEXT NOT NULL,
                item_id TEXT,
                created_at TEXT NOT NULL,
                FOREIGN KEY(user_id) REFERENCES users(id)
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS saved_artworks (
                user_id INTEGER NOT NULL,
                item_id TEXT NOT NULL,
                artwork_json TEXT NOT NULL,
                saved_at TEXT NOT NULL,
                PRIMARY KEY(user_id, item_id),
                FOREIGN KEY(user_id) REFERENCES users(id)
            )
            """
        )


def db_row_to_user(row: sqlite3.Row) -> dict:
    return {
        "id": row["id"],
        "username": row["username"],
        "created_at": row["created_at"],
        "last_login_at": row["last_login_at"],
    }


def get_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def get_or_create_user(username: str) -> dict:
    username = username.strip()
    if not username:
        raise ValueError("Username is required.")

    now = utc_now()
    with get_conn() as conn:
        row = conn.execute(
            "SELECT * FROM users WHERE username = ?",
            (username,),
        ).fetchone()
        if row is None:
            conn.execute(
                "INSERT INTO users (username, created_at, last_login_at) VALUES (?, ?, ?)",
                (username, now, now),
            )
        else:
            conn.execute(
                "UPDATE users SET last_login_at = ? WHERE username = ?",
                (now, username),
            )
        row = conn.execute(
            "SELECT * FROM users WHERE username = ?",
            (username,),
        ).fetchone()
    return db_row_to_user(row)


def get_user(username: str) -> dict | None:
    with get_conn() as conn:
        row = conn.execute(
            "SELECT * FROM users WHERE username = ?",
            (username.strip(),),
        ).fetchone()
    return db_row_to_user(row) if row else None


def get_profile(user_id: int) -> dict | None:
    with get_conn() as conn:
        row = conn.execute(
            "SELECT * FROM profiles WHERE user_id = ?",
            (user_id,),
        ).fetchone()
    if row is None:
        return None
    return {
        "attrs": json.loads(row["attrs_json"]),
        "num_items": row["num_items"],
        "creation_method": row["creation_method"],
        "updated_at": row["updated_at"],
    }


def save_profile(
    user_id: int,
    attrs: dict,
    num_items: int,
    creation_method: str,
) -> None:
    with get_conn() as conn:
        conn.execute(
            """
            INSERT INTO profiles (user_id, attrs_json, num_items, creation_method, updated_at)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(user_id) DO UPDATE SET
                attrs_json = excluded.attrs_json,
                num_items = excluded.num_items,
                creation_method = excluded.creation_method,
                updated_at = excluded.updated_at
            """,
            (user_id, json.dumps(attrs), num_items, creation_method, utc_now()),
        )


def log_profile_event(user_id: int, event_type: str, item_id: str | None = None) -> None:
    with get_conn() as conn:
        conn.execute(
            """
            INSERT INTO profile_events (user_id, event_type, item_id, created_at)
            VALUES (?, ?, ?, ?)
            """,
            (user_id, event_type, item_id, utc_now()),
        )


def normalize_weights(weights: dict[str, float]) -> dict[str, float]:
    cleaned = {
        dimension: max(0.0, float(weights.get(dimension, DEFAULT_WEIGHTS[dimension])))
        for dimension in DIMENSION_NAMES
    }
    total = sum(cleaned.values())
    if total <= 0:
        return dict(DEFAULT_WEIGHTS)
    return {dimension: cleaned[dimension] / total for dimension in DIMENSION_NAMES}


def load_feedback() -> dict:
    if not FEEDBACK_PATH.exists():
        return {}
    with FEEDBACK_PATH.open("r", encoding="utf-8") as file:
        return json.load(file)


def save_feedback(feedback: dict) -> None:
    DATA_DIR.mkdir(exist_ok=True)
    temp_path = FEEDBACK_PATH.with_suffix(".tmp")
    with temp_path.open("w", encoding="utf-8") as file:
        json.dump(feedback, file, indent=2)
    temp_path.replace(FEEDBACK_PATH)


def get_user_feedback(username: str) -> dict:
    feedback = load_feedback()
    entry = feedback.get(username, {})
    return {
        "weights": normalize_weights(entry.get("weights", DEFAULT_WEIGHTS)),
        "saved_images": entry.get("saved_images", []),
    }


def set_user_feedback(username: str, entry: dict) -> None:
    feedback = load_feedback()
    feedback[username] = entry
    save_feedback(feedback)


def dimension_similarity_scores(attrs_a: dict, attrs_b: dict) -> dict[str, float]:
    features_a = dimension_features(attrs_a)
    features_b = dimension_features(attrs_b)
    # features_a = dimension_features(complete_attrs_for_similarity(attrs_a))
    # features_b = dimension_features(complete_attrs_for_similarity(attrs_b))
    scores = {}
    for dimension in DIMENSION_NAMES:
        if dimension == "color_style":
            by_name_a = {feature["name"]: feature for feature in features_a[dimension]}
            by_name_b = {feature["name"]: feature for feature in features_b[dimension]}
            component_scores = []
            for feature_name in ("avg_saturation", "avg_brightness", "hue_variance"):
                component_scores.append(
                    max(0.0, 1.0 - abs(by_name_a[feature_name]["scaled"] - by_name_b[feature_name]["scaled"]) / 0.25)
                )
            palette_scores = [
                max(0.0, 1.0 - abs(feature["scaled"] - by_name_b[feature["name"]]["scaled"]) / 0.25)
                for feature in features_a[dimension]
                if feature["name"].startswith("dominant_palette_")
            ]
            component_scores.append(float(np.mean(palette_scores)) if palette_scores else 0.0)
            scores[dimension] = float(np.mean(component_scores))
            continue

        feature_scores = [
            max(0.0, 1.0 - abs(feature_a["scaled"] - feature_b["scaled"]) / 0.25)
            for feature_a, feature_b in zip(features_a[dimension], features_b[dimension])
        ]
        scores[dimension] = float(np.mean(feature_scores)) if feature_scores else 0.0
    return scores

def weighted_harmonic_mean(scores: dict[str, float], weights: dict[str, float]) -> float:
    weights = normalize_weights(weights)
    weighted_total = 0.0
    denominator = 0.0
    for dimension in DIMENSION_NAMES:
        weight = weights[dimension]
        score = max(0.0, float(scores.get(dimension, 0.0)))
        if score <= 0.0:
            return 0.0
        weighted_total += weight
        denominator += weight / score
    return float(weighted_total / denominator) if denominator else 0.0


def sim_eval(attrs_a: dict, attrs_b: dict) -> float:
    """
    Fixed evaluation similarity from the metrics spec.

    Retrieval may use personalized weights, but evaluation always uses uniform
    dimension weights with the same harmonic aggregation framework.
    """
    return weighted_harmonic_mean(
        dimension_similarity_scores(attrs_a, attrs_b),
        DEFAULT_WEIGHTS,
    )


def find_feature_row_by_id(item_id: str) -> dict | None:
    for row in load_feature_rows():
        if row_item_id(row) == item_id:
            return row
    return None


def find_feature_row_by_any_key(item_id: str) -> dict | None:
    keys = {
        str(item_id or ""),
        Path(str(item_id or "")).name,
        local_image_key(str(item_id or "")),
    }
    for row in load_feature_rows():
        row_values = {
            row_item_id(row),
            row_filepath(row),
            Path(row_filepath(row)).name,
            local_image_key(row_filepath(row)),
        }
        if keys & {value for value in row_values if value}:
            return row
    return None


def attrs_for_artwork_item(item: dict) -> dict | None:
    row = find_feature_row_by_id(str(item.get("id", "")))
    if row is None:
        return None
    try:
        return attrs_from_feature_row(row)
    except Exception:
        return None


def save_user_artworks(user_id: int, artworks: list[dict]) -> None:
    with get_conn() as conn:
        for artwork in artworks:
            item_id = str(artwork.get("id", ""))
            if not item_id:
                continue
            conn.execute(
                """
                INSERT INTO saved_artworks (user_id, item_id, artwork_json, saved_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(user_id, item_id) DO UPDATE SET
                    artwork_json = excluded.artwork_json,
                    saved_at = excluded.saved_at
                """,
                (user_id, item_id, json.dumps(artwork), utc_now()),
            )


def get_saved_artworks(user_id: int) -> list[dict]:
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT artwork_json FROM saved_artworks WHERE user_id = ? ORDER BY saved_at DESC",
            (user_id,),
        ).fetchall()
    return [json.loads(row["artwork_json"]) for row in rows]


def get_saved_artwork_ids(user_id: int) -> set[str]:
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT item_id FROM saved_artworks WHERE user_id = ?",
            (user_id,),
        ).fetchall()
    return {str(row["item_id"]) for row in rows}


def get_event_item_ids(user_id: int, event_type: str) -> set[str]:
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT item_id FROM profile_events WHERE user_id = ? AND event_type = ? AND item_id IS NOT NULL",
            (user_id, event_type),
        ).fetchall()
    return {str(row["item_id"]) for row in rows}


def get_profile_source_item_ids(user_id: int) -> set[str]:
    return (
        get_event_item_ids(user_id, "upload")
        | get_event_item_ids(user_id, "cold_start_like")
    )


def normalize_artist_name(name: str) -> str:
    value = str(name or "").lower().strip()
    value = re.sub(r"[-_]", " ", value)
    value = re.sub(r"[^\w\s]", "", value)
    value = re.sub(r"\s+", " ", value).strip()
    return value


def load_csv_rows(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def load_feature_rows() -> list[dict]:
    global FEATURE_ROWS
    if FEATURE_ROWS is not None:
        return FEATURE_ROWS
    if not FEATURE_CSV_PATH.exists():
        raise FileNotFoundError(
            f"Feature CSV not found at {FEATURE_CSV_PATH}. "
            "Set ARTREF_FEATURE_CSV to your image_style_features.csv path."
        )
    FEATURE_ROWS = load_csv_rows(FEATURE_CSV_PATH)
    return FEATURE_ROWS


def load_cold_start_rows() -> list[dict]:
    if COLD_START_CSV_PATH.exists():
        rows = load_csv_rows(COLD_START_CSV_PATH)
        if rows:
            return rows
    return load_feature_rows()[:135]


def load_artist_profile_rows() -> list[dict]:
    global ARTIST_PROFILE_ROWS
    if ARTIST_PROFILE_ROWS is not None:
        return ARTIST_PROFILE_ROWS
    if not ARTIST_PROFILE_CSV_PATH.exists():
        return []
    ARTIST_PROFILE_ROWS = load_csv_rows(ARTIST_PROFILE_CSV_PATH)
    return ARTIST_PROFILE_ROWS


def load_influence_rows() -> list[dict]:
    global INFLUENCE_ROWS
    if INFLUENCE_ROWS is not None:
        return INFLUENCE_ROWS
    if not INFLUENCE_CSV_PATH.exists():
        return []
    INFLUENCE_ROWS = load_csv_rows(INFLUENCE_CSV_PATH)
    return INFLUENCE_ROWS


def load_manifest_rows() -> list[dict] | None:
    global MANIFEST_ROWS
    if MANIFEST_ROWS is not None:
        return MANIFEST_ROWS
    if not MANIFEST_PATH.exists():
        return None
    MANIFEST_ROWS = load_csv_rows(MANIFEST_PATH)
    return MANIFEST_ROWS


def build_metadata_index() -> dict[str, dict]:
    rows = load_manifest_rows() or []
    index: dict[str, dict] = {}
    for row in rows:
        filename = str(row.get("filename") or Path(str(row.get("filepath") or "")).name)
        filepath = str(row.get("filepath") or "")
        if filename:
            index.setdefault(filename, row)
        if filepath:
            index.setdefault(filepath, row)
            index.setdefault(local_image_key(filepath), row)
    return index


def get_metadata_index() -> dict[str, dict]:
    global METADATA_INDEX
    if METADATA_INDEX is None:
        METADATA_INDEX = build_metadata_index()
    return METADATA_INDEX


def metadata_for_row(row: dict, filepath: str) -> dict:
    index = get_metadata_index()
    filename = str(row.get("image_name") or row.get("filename") or Path(filepath).name)
    return (
        index.get(filename)
        or index.get(filepath)
        or index.get(local_image_key(filepath))
        or {}
    )


def manifest_rows_by_artist() -> dict[str, list[dict]]:
    grouped: dict[str, list[dict]] = {}
    for row in load_manifest_rows() or []:
        artist_key = normalize_artist_name(str(row.get("artist") or ""))
        if artist_key:
            grouped.setdefault(artist_key, []).append(row)
    return grouped


def feature_rows_by_artist() -> dict[str, list[dict]]:
    grouped: dict[str, list[dict]] = {}
    for row in load_feature_rows():
        filepath = row_filepath(row)
        metadata = metadata_for_row(row, filepath)
        artist_key = normalize_artist_name(str(metadata.get("artist") or row.get("artist") or ""))
        if artist_key:
            grouped.setdefault(artist_key, []).append(row)
    return grouped


def influence_map() -> dict[str, list[str]]:
    mapping: dict[str, list[str]] = {}
    for row in load_influence_rows():
        artist_key = normalize_artist_name(str(row.get("artist") or ""))
        influences = [
            item.strip()
            for item in str(row.get("influence_artists") or "").split("|")
            if item.strip()
        ]
        if artist_key and influences:
            mapping[artist_key] = influences
    return mapping


def json_load_cell(value) -> dict:
    if isinstance(value, dict):
        return value
    if value is None or value == "":
        raise ValueError("Missing feature cell.")
    return json.loads(value)


def attrs_from_feature_row(row: dict) -> dict:
    return {dimension: json_load_cell(row[dimension]) for dimension in DIMENSION_NAMES}


def attrs_from_artist_profile_row(row: dict) -> dict:
    for column in ("attrs_json", "profile_json", "artist_profile", "profile"):
        if row.get(column):
            data = json_load_cell(row[column])
            if all(dimension in data for dimension in DIMENSION_NAMES):
                return data
    return {dimension: json_load_cell(row[dimension]) for dimension in DIMENSION_NAMES}


def artist_from_profile_row(row: dict) -> str:
    for column in ("artist", "artist_name", "name"):
        if row.get(column):
            return str(row[column])
    return ""


def row_item_id(row: dict) -> str:
    for column in ("image_name", "filename", "image_path", "filepath"):
        if row.get(column):
            return str(row[column])
    return ""


def row_filepath(row: dict) -> str:
    for column in ("filepath", "image_path", "path"):
        if row.get(column):
            return str(row[column])
    if row.get("image_name"):
        return str(row["image_name"])
    if row.get("filename"):
        return str(row["filename"])
    return row_item_id(row)


def local_image_key(path_value: str) -> str:
    path = Path(path_value)
    parts = path.parts
    if "wikiart_5k" in parts:
        index = parts.index("wikiart_5k")
        return "/".join(parts[index + 1 :])
    if "wikiart_images" in parts:
        index = parts.index("wikiart_images")
        return "/".join(parts[index + 1 :])
    if len(parts) >= 2:
        return "/".join(parts[-2:])
    return path.name


def strip_upload_prefix(filename: str) -> str:
    return re.sub(r"^\d+(?:\.\d+)?_", "", str(filename or ""))


def exclusion_keys_for_value(value: str) -> set[str]:
    raw = str(value or "").strip()
    if not raw:
        return set()
    base_keys = {
        raw,
        Path(raw).name,
        local_image_key(raw),
    }
    keys = set()
    for key in base_keys:
        if not key:
            continue
        keys.add(key)
        keys.add(strip_upload_prefix(key))
        keys.add(strip_upload_prefix(Path(key).name))
    return keys - {""}


def exclusion_keys_for_row(row: dict) -> set[str]:
    keys = set()
    for value in (row_item_id(row), row_filepath(row), row.get("filename"), row.get("image_name")):
        keys.update(exclusion_keys_for_value(str(value or "")))
    return keys


def normalize_excluded_ids(excluded_ids: set[str] | None) -> set[str]:
    keys = set()
    for item_id in excluded_ids or set():
        keys.update(exclusion_keys_for_value(str(item_id)))
    return keys


def build_image_index() -> dict[str, Path]:
    index: dict[str, Path] = {}
    if not WIKI_ART_ROOT.exists():
        return index
    for image_path in WIKI_ART_ROOT.rglob("*"):
        if not image_path.is_file() or image_path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        relative = image_path.relative_to(WIKI_ART_ROOT).as_posix()
        index.setdefault(relative, image_path)
        index.setdefault(image_path.name, image_path)
    return index


def get_image_index() -> dict[str, Path]:
    global IMAGE_INDEX
    if IMAGE_INDEX is None:
        IMAGE_INDEX = build_image_index()
    return IMAGE_INDEX


def row_to_artwork(row: dict, score: float | None = None) -> dict:
    filepath = row_filepath(row)
    metadata = metadata_for_row(row, filepath)
    item = {
        "id": row_item_id(row),
        "filename": str(metadata.get("filename") or row.get("image_name") or row.get("filename") or Path(filepath).name),
        "filepath": str(metadata.get("filepath") or filepath),
        "genre": str(metadata.get("genre") or row.get("genre") or ""),
        "artist": str(metadata.get("artist") or row.get("artist") or ""),
    }
    if score is not None:
        item["score"] = float(score)
    return item


def average_values(values: list):
    values = [value for value in values if value is not None]
    if not values:
        return None
    first = values[0]
    if isinstance(first, dict):
        keys = first.keys()
        return {key: average_values([value.get(key) for value in values]) for key in keys}
    if isinstance(first, list):
        arrays = [np.array(value, dtype=float) for value in values]
        return np.mean(arrays, axis=0).tolist()
    if isinstance(first, (int, float, np.integer, np.floating)):
        return float(np.mean(values))
    if isinstance(first, str):
        return Counter(values).most_common(1)[0][0]
    return first


def average_attrs(attrs_list: list[dict]) -> dict:
    if not attrs_list:
        raise ValueError("Cannot create a profile without at least one artwork.")
    return {
        dimension: average_values([attrs[dimension] for attrs in attrs_list])
        for dimension in DIMENSION_NAMES
    }


def weighted_average_values(old_value, old_count: int, new_value, new_count: int):
    if isinstance(old_value, dict) and isinstance(new_value, dict):
        return {
            key: weighted_average_values(
                old_value[key],
                old_count,
                new_value[key],
                new_count,
            )
            for key in old_value.keys()
        }
    if isinstance(old_value, list) and isinstance(new_value, list):
        old_arr = np.array(old_value, dtype=float)
        new_arr = np.array(new_value, dtype=float)
        return ((old_arr * old_count + new_arr * new_count) / (old_count + new_count)).tolist()
    if isinstance(old_value, (int, float)) and isinstance(new_value, (int, float)):
        return float((old_value * old_count + new_value * new_count) / (old_count + new_count))
    return old_value


def update_profile_with_attrs(
    user_id: int,
    new_attrs_list: list[dict],
    creation_method: str,
) -> dict:
    new_profile_attrs = average_attrs(new_attrs_list)
    new_count = len(new_attrs_list)
    current = get_profile(user_id)

    if current is None:
        profile_attrs = new_profile_attrs
        total_count = new_count
    else:
        old_attrs = current["attrs"]
        old_count = int(current["num_items"])
        profile_attrs = {
            dimension: weighted_average_values(
                old_attrs[dimension],
                old_count,
                new_profile_attrs[dimension],
                new_count,
            )
            for dimension in DIMENSION_NAMES
        }
        total_count = old_count + new_count

    save_profile(user_id, profile_attrs, total_count, creation_method)
    return {
        "attrs": profile_attrs,
        "num_items": total_count,
        "creation_method": creation_method,
    }


def recommend_from_profile(
    profile_attrs: dict,
    top_n: int,
    excluded_ids: set[str] | None = None,
    weights: dict[str, float] | None = None,
) -> list[dict]:
    excluded_keys = normalize_excluded_ids(excluded_ids)
    weights = normalize_weights(weights or DEFAULT_WEIGHTS)
    rows = load_feature_rows()
    scored = []
    for row in rows:
        if exclusion_keys_for_row(row) & excluded_keys:
            continue
        try:
            candidate_attrs = attrs_from_feature_row(row)
            dimension_scores = dimension_similarity_scores(profile_attrs, candidate_attrs)
            score = weighted_harmonic_mean(dimension_scores, weights)
        except Exception:
            continue
        scored.append((score, row))

    scored.sort(key=lambda item: item[0], reverse=True)
    return [row_to_artwork(row, score) for score, row in scored[:top_n]]


def evaluation_relevance(profile_attrs: dict, recommendations: list[dict]) -> float:
    similarities = []
    for item in recommendations:
        attrs = attrs_for_artwork_item(item)
        if attrs is None:
            continue
        similarities.append(sim_eval(profile_attrs, attrs))
    return float(np.mean(similarities)) if similarities else 0.0


def diversity_score(recommendations: list[dict]) -> float:
    attrs_list = [
        attrs
        for attrs in (attrs_for_artwork_item(item) for item in recommendations)
        if attrs is not None
    ]
    k = len(attrs_list)
    if k <= 1:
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


def serendipity_score(
    profile_attrs: dict,
    main_recommendations: list[dict],
    influence_recommendations: list[dict],
) -> float:
    main_attrs = [
        attrs
        for attrs in (attrs_for_artwork_item(item) for item in main_recommendations)
        if attrs is not None
    ]
    if not main_attrs:
        return 0.0

    item_scores = []
    for item in influence_recommendations:
        influence_attrs = attrs_for_artwork_item(item)
        if influence_attrs is None:
            continue
        relevance = sim_eval(profile_attrs, influence_attrs)
        nearest_main_similarity = max(
            sim_eval(influence_attrs, main_attrs_item)
            for main_attrs_item in main_attrs
        )
        unexpectedness = 1.0 - nearest_main_similarity
        item_scores.append(relevance * unexpectedness)
    return float(np.mean(item_scores)) if item_scores else 0.0


def evaluation_metrics(
    profile_attrs: dict,
    main_recommendations: list[dict],
    influence_recommendations: list[dict],
    before_recommendations: list[dict],
) -> dict:
    rel_before = evaluation_relevance(profile_attrs, before_recommendations)
    rel_after = evaluation_relevance(profile_attrs, main_recommendations)
    return {
        "diversity": diversity_score(main_recommendations),
        "serendipity": serendipity_score(
            profile_attrs,
            main_recommendations,
            influence_recommendations,
        ),
        "personalization_gain": rel_after - rel_before,
        "relevance_before": rel_before,
        "relevance_after": rel_after,
        "evaluation_weights": dict(DEFAULT_WEIGHTS),
    }


def top_influential_artists(
    profile_attrs: dict,
    weights: dict[str, float],
    top_k: int = TOP_INFLUENTIAL_ARTISTS,
) -> list[dict]:
    influence_lookup = influence_map()
    dataset_artist_keys = set(manifest_rows_by_artist().keys())
    scored = []
    for row in load_artist_profile_rows():
        artist = artist_from_profile_row(row)
        artist_key = normalize_artist_name(artist)
        if not artist_key or artist_key not in influence_lookup or artist_key not in dataset_artist_keys:
            continue
        try:
            artist_attrs = attrs_from_artist_profile_row(row)
            dimension_scores = dimension_similarity_scores(profile_attrs, artist_attrs)
            score = weighted_harmonic_mean(dimension_scores, weights)
        except Exception:
            continue
        scored.append(
            {
                "artist": artist,
                "artist_key": artist_key,
                "score": score,
                "influences": influence_lookup.get(artist_key, []),
            }
        )
    scored.sort(key=lambda item: item["score"], reverse=True)
    return scored[:top_k]


def influence_recommendations_from_profile(
    profile_attrs: dict,
    weights: dict[str, float],
    excluded_ids: set[str] | None = None,
    top_n: int = TOP_INFLUENCE_IMAGES,
) -> list[dict]:
    excluded_keys = normalize_excluded_ids(excluded_ids)
    feature_groups = feature_rows_by_artist()
    dataset_artist_keys = set(feature_groups.keys())
    direct_matches = top_influential_artists(profile_attrs, weights)
    direct_keys = {match["artist_key"] for match in direct_matches}
    scored = []
    seen_ids = set()

    for match in direct_matches:
        for influence_artist in match["influences"]:
            influence_key = normalize_artist_name(influence_artist)
            if (
                not influence_key
                or influence_key in direct_keys
                or influence_key not in dataset_artist_keys
            ):
                continue
            for row in feature_groups[influence_key]:
                item_id = row_item_id(row)
                if exclusion_keys_for_row(row) & excluded_keys or item_id in seen_ids:
                    continue
                try:
                    candidate_attrs = attrs_from_feature_row(row)
                    dimension_scores = dimension_similarity_scores(profile_attrs, candidate_attrs)
                    score = weighted_harmonic_mean(dimension_scores, weights)
                except Exception:
                    continue
                artwork = row_to_artwork(row, score)
                artwork["source"] = "influence"
                artwork["matched_artist"] = match["artist"]
                artwork["influence_artist"] = influence_artist
                artwork["explanation"] = (
                    f"You resemble {match['artist']}, who was influenced by {influence_artist}."
                )
                scored.append((score, artwork))
                seen_ids.add(item_id)

    scored.sort(key=lambda item: item[0], reverse=True)
    return [artwork for _, artwork in scored[:top_n]]


def extract_uploaded_attrs(files) -> list[dict]:
    dimensions.DEBUG_VISUALS = False
    attrs_list = []
    for file in files:
        if not file or not file.filename:
            continue
        suffix = Path(file.filename).suffix.lower()
        if suffix not in IMAGE_EXTENSIONS:
            continue
        safe_name = secure_filename(file.filename)
        save_path = UPLOAD_DIR / f"{datetime.utcnow().timestamp()}_{safe_name}"
        file.save(save_path)
        try:
            attrs_list.append(dimensions.extract_all_attributes(str(save_path)))
        except Exception:
            save_path.unlink(missing_ok=True)
            raise
    return attrs_list


def baseline_recommend(liked_ids: list[str], top_n: int) -> list[dict]:
    manifest_rows = load_manifest_rows()
    if manifest_rows is None or not COS_MAT_PATH.exists():
        raise FileNotFoundError("Baseline manifest/cosine matrix is not configured.")

    id_col = next(
        (
            column
            for column in ("painting_id", "filename", "filepath")
            if manifest_rows and column in manifest_rows[0]
        ),
        None,
    )
    if id_col is None:
        raise ValueError("No supported id column found in manifest.")

    cos_mat = np.load(COS_MAT_PATH)
    indices = []
    excluded_keys = set()
    for liked_id in liked_ids:
        matches = [
            index
            for index, row in enumerate(manifest_rows)
            if row.get(id_col) == liked_id
        ]
        if not matches:
            raise ValueError(f"Painting not found in manifest: {liked_id}")
        match_index = matches[0]
        indices.append(match_index)
        matched_row = manifest_rows[match_index]
        excluded_keys.update(exclusion_keys_for_value(liked_id))
        excluded_keys.update(exclusion_keys_for_value(str(matched_row.get("filename") or "")))
        excluded_keys.update(exclusion_keys_for_value(str(matched_row.get("filepath") or "")))

    scores = []
    for index in indices:
        score = cos_mat[index].copy()
        score[index] = 0
        scores.append(score)
    avg_score = np.mean(scores, axis=0)
    ranked_indices = np.argsort(avg_score)[::-1]

    results = []
    for index in ranked_indices:
        row = manifest_rows[int(index)]
        row_keys = set()
        row_keys.update(exclusion_keys_for_value(str(row.get(id_col, index))))
        row_keys.update(exclusion_keys_for_value(str(row.get("filename") or "")))
        row_keys.update(exclusion_keys_for_value(str(row.get("filepath") or "")))
        if row_keys & excluded_keys:
            continue
        results.append(
            {
                "id": str(row.get(id_col, index)),
                "filename": row.get("filename", ""),
                "filepath": row.get("filepath", ""),
                "genre": row.get("genre", ""),
                "artist": row.get("artist", ""),
                "caption": row.get("caption", ""),
                "score": float(avg_score[index]),
            }
        )
        if len(results) >= top_n:
            break
    return results


init_storage()


@app.route("/")
def index():
    return send_from_directory("static", "index.html")


@app.route("/baseline")
def baseline_index():
    return send_from_directory("static", "index_baseline.html")


@app.route("/api/paintings", methods=["GET"])
def list_paintings():
    manifest_rows = load_manifest_rows()
    if manifest_rows is None:
        return jsonify({"filenames": []})
    filenames = [row.get("filename", "") for row in manifest_rows if row.get("filename")]
    return jsonify({"filenames": filenames})


@app.route("/api/login", methods=["POST"])
def api_login():
    data = request.get_json(force=True)
    try:
        user = get_or_create_user(data.get("username", ""))
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    profile = get_profile(user["id"])
    feedback = get_user_feedback(user["username"])
    return jsonify(
        {
            "user": user,
            "profile_exists": profile is not None,
            "profile": None
            if profile is None
            else {
                "num_items": profile["num_items"],
                "creation_method": profile["creation_method"],
                "updated_at": profile["updated_at"],
            },
            "feedback": {
                "weights": feedback["weights"],
                "saved_count": len(feedback["saved_images"]),
            },
        }
    )


@app.route("/api/profile/<username>", methods=["GET"])
def api_profile(username: str):
    user = get_user(username)
    if user is None:
        return jsonify({"error": "User not found."}), 404
    profile = get_profile(user["id"])
    feedback = get_user_feedback(user["username"])
    return jsonify(
        {
            "user": user,
            "profile_exists": profile is not None,
            "profile": profile,
            "feedback": {
                "weights": feedback["weights"],
                "saved_count": len(feedback["saved_images"]),
            },
            "saved_artworks": get_saved_artworks(user["id"]),
        }
    )


@app.route("/api/profile/upload", methods=["POST"])
def api_profile_upload():
    username = request.form.get("username", "")
    top_n = int(request.form.get("top_n", 10))
    user = get_user(username)
    if user is None:
        return jsonify({"error": "Please login before uploading artworks."}), 401

    try:
        files = request.files.getlist("images")
        attrs_list = extract_uploaded_attrs(files)
        if not attrs_list:
            return jsonify({"error": "No valid image files were uploaded."}), 400
    except Exception as exc:
        return jsonify({"error": f"Could not extract uploaded image features: {exc}"}), 500

    profile = update_profile_with_attrs(user["id"], attrs_list, "upload")
    for file in files:
        if file and file.filename:
            log_profile_event(user["id"], "upload", file.filename)

    feedback = get_user_feedback(user["username"])
    uploaded_ids = {
        str(file.filename)
        for file in files
        if file and file.filename
    }
    profile_source_ids = get_profile_source_item_ids(user["id"]) | uploaded_ids
    excluded_ids = get_saved_artwork_ids(user["id"]) | profile_source_ids
    recommendations = recommend_from_profile(
        profile["attrs"],
        top_n,
        excluded_ids=excluded_ids,
        weights=feedback["weights"],
    )
    before_recommendations = recommend_from_profile(
        profile["attrs"],
        top_n,
        excluded_ids=excluded_ids,
        weights=DEFAULT_WEIGHTS,
    )
    main_ids = {item["id"] for item in recommendations}
    influence_recommendations = influence_recommendations_from_profile(
        profile["attrs"],
        feedback["weights"],
        excluded_ids=excluded_ids | main_ids,
    )
    return jsonify(
        {
            "profile_exists": True,
            "profile": {
                "num_items": profile["num_items"],
                "creation_method": profile["creation_method"],
            },
            "recommendations": recommendations,
            "influence_recommendations": influence_recommendations,
            "evaluation_metrics": evaluation_metrics(
                profile["attrs"],
                recommendations,
                influence_recommendations,
                before_recommendations,
            ),
            "feedback": {
                "weights": feedback["weights"],
                "saved_count": len(feedback["saved_images"]),
            },
        }
    )


@app.route("/api/cold-start", methods=["GET"])
def api_cold_start():
    count = int(request.args.get("count", 135))
    try:
        rows = load_cold_start_rows()
    except FileNotFoundError as exc:
        return jsonify({"error": str(exc)}), 404
    sample = rows[:count]
    return jsonify(
        {
            "source": str(COLD_START_CSV_PATH)
            if COLD_START_CSV_PATH.exists()
            else str(FEATURE_CSV_PATH),
            "artworks": [row_to_artwork(row) for row in sample],
        }
    )


@app.route("/api/profile/cold-start", methods=["POST"])
def api_profile_cold_start():
    data = request.get_json(force=True)
    username = data.get("username", "")
    liked_ids = [str(item) for item in data.get("liked_ids", [])]
    top_n = int(data.get("top_n", 10))

    user = get_user(username)
    if user is None:
        return jsonify({"error": "Please login before creating a profile."}), 401
    if get_profile(user["id"]) is not None:
        return jsonify({"error": "Cold start is only available before a profile exists."}), 400
    if not liked_ids:
        return jsonify({"error": "Select at least one artwork."}), 400

    # Build a lookup from image_name → feature row, checking cold-start CSV first,
    # then falling back to the main feature CSV.
    cold_start_lookup: dict[str, dict] = {}
    if COLD_START_CSV_PATH.exists():
        for row in load_csv_rows(COLD_START_CSV_PATH):
            item_id = row_item_id(row)
            if item_id:
                cold_start_lookup[item_id] = row

    try:
        feature_lookup: dict[str, dict] = {
            row_item_id(row): row for row in load_feature_rows()
        }
    except FileNotFoundError:
        feature_lookup = {}

    attrs_list = []
    found_ids: set[str] = set()
    for item_id in liked_ids:
        row = cold_start_lookup.get(item_id) or feature_lookup.get(item_id)
        if row is None:
            continue
        # If the row already has pre-computed feature columns, use them.
        # Otherwise fall back to extracting features from the image file on disk.
        try:
            attrs_list.append(attrs_from_feature_row(row))
            found_ids.add(item_id)
        except Exception:
            image_path = Path(row_filepath(row))
            if not image_path.is_absolute():
                image_path = COLD_START_DIR / image_path
            if image_path.exists():
                try:
                    dimensions.DEBUG_VISUALS = False
                    attrs_list.append(dimensions.extract_all_attributes(str(image_path)))
                    found_ids.add(item_id)
                except Exception:
                    pass

    missing = sorted(set(liked_ids) - found_ids)
    if missing:
        return jsonify({"error": f"Liked image(s) not found: {missing}"}), 404

    profile = update_profile_with_attrs(user["id"], attrs_list, "cold_start")
    for item_id in liked_ids:
        log_profile_event(user["id"], "cold_start_like", item_id)

    # Exclude the seed artworks from the recommendation list.
    feedback = get_user_feedback(user["username"])
    profile_source_ids = get_profile_source_item_ids(user["id"]) | set(liked_ids)
    excluded_ids = get_saved_artwork_ids(user["id"]) | profile_source_ids
    recommendations = recommend_from_profile(
        profile["attrs"],
        top_n,
        excluded_ids=excluded_ids,
        weights=feedback["weights"],
    )
    before_recommendations = recommend_from_profile(
        profile["attrs"],
        top_n,
        excluded_ids=excluded_ids,
        weights=DEFAULT_WEIGHTS,
    )
    main_ids = {item["id"] for item in recommendations}
    influence_recommendations = influence_recommendations_from_profile(
        profile["attrs"],
        feedback["weights"],
        excluded_ids=excluded_ids | main_ids,
    )
    return jsonify(
        {
            "profile_exists": True,
            "profile": {
                "num_items": profile["num_items"],
                "creation_method": profile["creation_method"],
            },
            "recommendations": recommendations,
            "influence_recommendations": influence_recommendations,
            "evaluation_metrics": evaluation_metrics(
                profile["attrs"],
                recommendations,
                influence_recommendations,
                before_recommendations,
            ),
            "feedback": {
                "weights": feedback["weights"],
                "saved_count": len(feedback["saved_images"]),
            },
        }
    )


@app.route("/api/recommend/profile", methods=["POST"])
def api_recommend_profile():
    data = request.get_json(force=True)
    username = data.get("username", "")
    top_n = int(data.get("top_n", 10))

    user = get_user(username)
    if user is None:
        return jsonify({"error": "Please login first."}), 401
    profile = get_profile(user["id"])
    if profile is None:
        return jsonify({"error": "No profile exists for this user yet."}), 404

    feedback = get_user_feedback(user["username"])
    profile_source_ids = get_profile_source_item_ids(user["id"])
    excluded_ids = get_saved_artwork_ids(user["id"]) | profile_source_ids
    recommendations = recommend_from_profile(
        profile["attrs"],
        top_n,
        excluded_ids=excluded_ids,
        weights=feedback["weights"],
    )
    before_recommendations = recommend_from_profile(
        profile["attrs"],
        top_n,
        excluded_ids=excluded_ids,
        weights=DEFAULT_WEIGHTS,
    )
    main_ids = {item["id"] for item in recommendations}
    influence_recommendations = influence_recommendations_from_profile(
        profile["attrs"],
        feedback["weights"],
        excluded_ids=excluded_ids | main_ids,
    )
    return jsonify(
        {
            "recommendations": recommendations,
            "influence_recommendations": influence_recommendations,
            "evaluation_metrics": evaluation_metrics(
                profile["attrs"],
                recommendations,
                influence_recommendations,
                before_recommendations,
            ),
            "feedback": {
                "weights": feedback["weights"],
                "saved_count": len(feedback["saved_images"]),
            },
        }
    )


@app.route("/api/feedback/save", methods=["POST"])
def api_feedback_save():
    data = request.get_json(force=True)
    username = data.get("username", "")
    shown_items = data.get("shown_items", [])
    saved_ids = {str(item_id) for item_id in data.get("saved_ids", [])}

    user = get_user(username)
    if user is None:
        return jsonify({"error": "Please login first."}), 401
    profile = get_profile(user["id"])
    if profile is None:
        return jsonify({"error": "Create a profile before saving recommendations."}), 400
    if not saved_ids:
        return jsonify({"error": "Select at least one recommendation to save."}), 400

    shown_by_id = {
        str(item.get("id")): item
        for item in shown_items
        if item.get("id")
    }
    missing_saved = sorted(saved_ids - set(shown_by_id.keys()))
    if missing_saved:
        return jsonify({"error": f"Saved image(s) were not in the current recommendation set: {missing_saved}"}), 400

    saved_items = [shown_by_id[item_id] for item_id in sorted(saved_ids)]
    ignored_ids = set(shown_by_id.keys()) - saved_ids

    source_scores = {
        "main": {
            "saved": {dimension: [] for dimension in DIMENSION_NAMES},
            "ignored": {dimension: [] for dimension in DIMENSION_NAMES},
        },
        "influence": {
            "saved": {dimension: [] for dimension in DIMENSION_NAMES},
            "ignored": {dimension: [] for dimension in DIMENSION_NAMES},
        },
    }

    try:
        for item_id, item in shown_by_id.items():
            row = find_feature_row_by_id(item_id)
            if row is None:
                continue
            scores = dimension_similarity_scores(profile["attrs"], attrs_from_feature_row(row))
            source = "influence" if item.get("source") == "influence" else "main"
            target_name = "saved" if item_id in saved_ids else "ignored"
            for dimension in DIMENSION_NAMES:
                source_scores[source][target_name][dimension].append(scores[dimension])
    except Exception as exc:
        return jsonify({"error": f"Could not update feedback weights: {exc}"}), 500

    feedback = get_user_feedback(user["username"])
    old_weights = feedback["weights"]
    preference = {}
    main_preference = {}
    influence_preference = {}
    for dimension in DIMENSION_NAMES:
        main_saved = source_scores["main"]["saved"][dimension]
        main_ignored = source_scores["main"]["ignored"][dimension]
        influence_saved = source_scores["influence"]["saved"][dimension]
        influence_ignored = source_scores["influence"]["ignored"][dimension]

        main_signal = (
            max(0.0, float(np.mean(main_saved) - np.mean(main_ignored)))
            if main_saved and main_ignored
            else 0.0
        )
        influence_signal = (
            max(0.0, float(np.mean(influence_saved) - np.mean(influence_ignored)))
            if influence_saved and influence_ignored
            else 0.0
        )
        main_preference[dimension] = main_signal
        influence_preference[dimension] = influence_signal
        preference[dimension] = main_signal + INFLUENCE_FEEDBACK_STRENGTH * influence_signal

    updated_weights = normalize_weights(
        {
            dimension: (1.0 - ALPHA) * old_weights[dimension] + ALPHA * (1.0 + preference[dimension])
            for dimension in DIMENSION_NAMES
        }
    )

    saved_images_by_id = {
        str(item.get("id")): item
        for item in feedback.get("saved_images", [])
        if item.get("id")
    }
    for item in saved_items:
        saved_images_by_id[str(item["id"])] = item

    saved_images = list(saved_images_by_id.values())
    set_user_feedback(
        user["username"],
        {
            "weights": updated_weights,
            "saved_images": saved_images,
            "updated_at": utc_now(),
        },
    )
    save_user_artworks(user["id"], saved_items)
    for item_id in saved_ids:
        log_profile_event(user["id"], "save_recommendation", item_id)

    return jsonify(
        {
            "weights": updated_weights,
            "preference_signal": preference,
            "main_preference_signal": main_preference,
            "influence_preference_signal": influence_preference,
            "saved_count": len(saved_images),
            "saved_artworks": get_saved_artworks(user["id"]),
        }
    )


@app.route("/api/saved/<username>", methods=["GET"])
def api_saved_artworks(username: str):
    user = get_user(username)
    if user is None:
        return jsonify({"error": "User not found."}), 404
    feedback = get_user_feedback(user["username"])
    return jsonify(
        {
            "saved_artworks": get_saved_artworks(user["id"]),
            "feedback": {
                "weights": feedback["weights"],
                "saved_count": len(feedback["saved_images"]),
            },
        }
    )


@app.route("/api/recommendations/export", methods=["POST"])
def api_export_recommendations():
    data = request.get_json(force=True)
    username = str(data.get("username") or "anonymous").strip() or "anonymous"
    shown_items = data.get("shown_items", [])
    system_type = str(data.get("system_type") or "proposed").strip() or "proposed"
    seed_ids = data.get("seed_ids", [])

    if not shown_items:
        return jsonify({"error": "No recommendations are currently shown."}), 400

    exported_at = utc_now()
    profile = None
    feedback = None
    user = get_user(username)
    if user is not None:
        profile = get_profile(user["id"])
        feedback = get_user_feedback(user["username"])
    if profile is None and seed_ids:
        seed_attrs = []
        for seed_id in seed_ids:
            row = find_feature_row_by_any_key(str(seed_id))
            if row is not None:
                try:
                    seed_attrs.append(attrs_from_feature_row(row))
                except Exception:
                    pass
        if seed_attrs:
            profile = {
                "attrs": average_attrs(seed_attrs),
                "num_items": len(seed_attrs),
                "creation_method": "seed_image",
                "updated_at": exported_at,
            }

    safe_username = secure_filename(username) or "anonymous"
    timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    safe_system_type = secure_filename(system_type) or "recommendations"
    export_path = EXPORT_DIR / f"{safe_username}_{safe_system_type}_recommendations_{timestamp}.csv"
    profile_json = json.dumps(profile["attrs"], sort_keys=True) if profile else ""

    fieldnames = [
        "exported_at",
        "username",
        "system_type",
        "seed_ids",
        "profile_num_items",
        "profile_creation_method",
        "profile_updated_at",
        "profile_json",
        "feedback_weights_json",
        "rank",
        "recommendation_type",
        "id",
        "filename",
        "artist",
        "genre",
        "filepath",
        "matched_artist",
        "influence_artist",
        "explanation",
    ]

    main_rank = 0
    influence_rank = 0
    with export_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        for item in shown_items:
            source = "influence" if item.get("source") == "influence" else "main"
            if source == "influence":
                influence_rank += 1
                rank = influence_rank
            else:
                main_rank += 1
                rank = main_rank
            writer.writerow(
                {
                    "exported_at": exported_at,
                    "username": username,
                    "system_type": system_type,
                    "seed_ids": "|".join(str(item) for item in seed_ids),
                    "profile_num_items": profile["num_items"] if profile else "",
                    "profile_creation_method": profile["creation_method"] if profile else "",
                    "profile_updated_at": profile["updated_at"] if profile else "",
                    "profile_json": profile_json,
                    "feedback_weights_json": json.dumps(feedback["weights"], sort_keys=True) if feedback else "",
                    "rank": rank,
                    "recommendation_type": source,
                    "id": item.get("id", ""),
                    "filename": item.get("filename", ""),
                    "artist": item.get("artist", ""),
                    "genre": item.get("genre", ""),
                    "filepath": item.get("filepath") or item.get("image_path", ""),
                    "matched_artist": item.get("matched_artist", ""),
                    "influence_artist": item.get("influence_artist", ""),
                    "explanation": item.get("explanation", ""),
                }
            )

    return send_file(
        export_path,
        mimetype="text/csv",
        as_attachment=True,
        download_name=export_path.name,
    )


@app.route("/api/recommend", methods=["POST"])
def api_baseline_recommend():
    data = request.get_json(force=True)
    liked = data.get("liked", [])
    top_n = int(data.get("top_n", 10))
    if not liked:
        return jsonify({"error": "No painting ids provided."}), 400
    try:
        recommendations = baseline_recommend(liked, top_n)
    except Exception as exc:
        return jsonify({"error": str(exc)}), 404
    return jsonify({"recommendations": recommendations})


@app.route("/api/image")
def serve_image():
    path_value = request.args.get("path", "")
    if not path_value:
        return "No path provided", 400

    path = Path(path_value).expanduser()
    candidates = []
    if path.is_absolute():
        candidates.append(path)
        local_key = local_image_key(path_value)
        candidates.append(WIKI_ART_ROOT / local_key)
        candidates.append(WIKI_ART_ROOT / Path(local_key).name)
    else:
        candidates.extend(
            [
                WIKI_ART_ROOT / path,
                WIKI_ART_ROOT / path.name,
                PROJECT_DIR / path,
                PROJECT_DIR.parent / path,
                BASE_DIR / path,
                BASE_DIR / "wikiart_5k" / path.name,
                BASE_DIR / "wikiart_images" / path,
                DATA_DIR / path,
            ]
        )

    for candidate in candidates:
        if candidate.is_file():
            return send_file(candidate)

    # Also search inside the cold-start images folder (genre sub-directories)
    if COLD_START_DIR.exists():
        filename = Path(path_value).name
        for cold_img in COLD_START_DIR.rglob(filename):
            if cold_img.is_file():
                return send_file(cold_img)

    image_index = get_image_index()
    for key in (local_image_key(path_value), path.name):
        indexed = image_index.get(key)
        if indexed and indexed.is_file():
            return send_file(indexed)
    return f"Image not found: {path_value}", 404


if __name__ == "__main__":
    print(f"DB_PATH        : {DB_PATH}")
    print(f"FEATURE_CSV    : {FEATURE_CSV_PATH}")
    print(f"COLD_START_CSV : {COLD_START_CSV_PATH}")
    print(f"WIKI_ART_ROOT  : {WIKI_ART_ROOT}")
    app.run(debug=True, port=5000)
