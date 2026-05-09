"""
Artist Reference Recommendation System
Layer 1: Visual Style Attribute Extractor

Decomposes an image into 6 measurable visual dimensions:
  1. Color Style
  2. Brushwork / Texture Style
  3. Composition Style
  4. Lighting Style
  5. Line Character
  6. Shading Style
"""

import cv2
import numpy as np
import os

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")

from sklearn.cluster import KMeans
from PIL import Image
import warnings
warnings.filterwarnings("ignore")

DEBUG_VISUALS = False


# ─────────────────────────────────────────────
# 1. COLOR STYLE
# ─────────────────────────────────────────────

def extract_color_style(img_bgr: np.ndarray) -> dict:
    """
    Extracts:
      - avg_saturation       : float  [0–255]
      - avg_brightness       : float  [0–255]
      - hue_variance         : float
      - dominant_palette     : list of [R, G, B] (5 colors)
      - color_mood           : str  {vivid, muted, dark, balanced}
    """
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

    avg_saturation = float(np.mean(s))
    avg_brightness = float(np.mean(v))
    hue_variance   = float(np.var(h))

    # Dominant palette via K-Means on RGB pixels
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    pixels = rgb.reshape(-1, 3).astype(np.float32)
    # Subsample for speed
    rng = np.random.default_rng(42)
    sample = pixels[rng.choice(len(pixels), min(3000, len(pixels)), replace=False)]
    kmeans = KMeans(n_clusters=5, n_init=5, random_state=42)
    kmeans.fit(sample)
    palette = kmeans.cluster_centers_.astype(int).tolist()

    # Color mood classification
    if avg_saturation > 150 and avg_brightness > 120:
        mood = "vivid"
    elif avg_saturation < 60 and avg_brightness > 100:
        mood = "muted"
    elif avg_brightness < 80:
        mood = "dark"
    else:
        mood = "balanced"

    return {
        "avg_saturation":   avg_saturation,
        "avg_brightness":   avg_brightness,
        "hue_variance":     hue_variance,
        "dominant_palette": palette,
        "color_mood":       mood,
    }


# ─────────────────────────────────────────────
# 2. BRUSHWORK / TEXTURE STYLE
# ─────────────────────────────────────────────

def extract_brushwork_style(img_bgr: np.ndarray) -> dict:
    """
    Extracts:
      - edge_density         : float  (fraction of edge pixels via Canny)
      - texture_roughness    : float  (Laplacian variance)
      - stroke_direction_chaos: float (Sobel gradient angle variance)
      - rendering_style      : str   {painterly, detailed, expressive}
    """
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    # Edge density
    edges = cv2.Canny(gray, 50, 150)
    if DEBUG_VISUALS:
        cv2.imshow("Edges", edges)
        cv2.imwrite("edges.png", edges)
    edge_density = float(np.sum(edges > 0) / edges.size)

    # Texture roughness
    laplacian = cv2.Laplacian(gray, cv2.CV_64F)
    texture_roughness = float(laplacian.var())

    # Stroke direction chaos
    sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    angles = np.arctan2(sobely, sobelx)
    stroke_direction_chaos = float(np.var(angles))

    # Rendering style classification
    if edge_density > 0.15 and texture_roughness > 500:
        style = "expressive"
    elif edge_density > 0.08:
        style = "detailed"
    else:
        style = "painterly"

    return {
        "edge_density":           edge_density,
        "texture_roughness":      texture_roughness,
        "stroke_direction_chaos": stroke_direction_chaos,
        "rendering_style":        style,
    }


# ─────────────────────────────────────────────
# 3. COMPOSITION STYLE
# ─────────────────────────────────────────────

def extract_composition_style(img_bgr: np.ndarray) -> dict:
    """
    Extracts:
      - center_offset_x      : float  (normalized -1 to 1)
      - center_offset_y      : float  (normalized -1 to 1)
      - horizontal_balance   : float  (ratio of left/right edge mass)
      - vertical_balance     : float  (ratio of top/bottom edge mass)
      - composition_type     : str   {centered, rule-of-thirds, dynamic}
    """
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape

    # Image moments for centroid
    # M = cv2.moments(gray)
    
    edges = cv2.Canny(gray, 50, 150)
    M = cv2.moments(edges)
    
    if M["m00"] != 0:
        cx = M["m10"] / M["m00"]
        cy = M["m01"] / M["m00"]
    else:
        cx, cy = w / 2, h / 2

    # Normalize to [-1, 1]
    center_offset_x = float((cx - w / 2) / (w / 2))
    center_offset_y = float((cy - h / 2) / (h / 2))

    # Balance: edge map split into halves
    edges = cv2.Canny(gray, 50, 150).astype(np.float32)
    left_mass  = np.sum(edges[:, :w // 2])
    right_mass = np.sum(edges[:, w // 2:])
    top_mass   = np.sum(edges[:h // 2, :])
    bot_mass   = np.sum(edges[h // 2:, :])

    horiz_bal = float(left_mass / (right_mass + 1e-6))
    vert_bal  = float(top_mass  / (bot_mass  + 1e-6))

    # Composition type
    abs_x, abs_y = abs(center_offset_x), abs(center_offset_y)
    if abs_x < 0.15 and abs_y < 0.15:
        comp_type = "centered"
    elif 0.15 <= abs_x <= 0.45 or 0.15 <= abs_y <= 0.45:
        comp_type = "rule-of-thirds"
    else:
        comp_type = "dynamic"

    if DEBUG_VISUALS:
        debug_img = img_bgr.copy()
        cv2.circle(debug_img, (int(cx), int(cy)), 5, (0,0,255), -1)
        cv2.imwrite("centroid_debug.png", debug_img)

    return {
        "center_offset_x":    center_offset_x,
        "center_offset_y":    center_offset_y,
        "horizontal_balance": horiz_bal,
        "vertical_balance":   vert_bal,
        "composition_type":   comp_type,
    }


# ─────────────────────────────────────────────
# 4. LIGHTING STYLE
# ─────────────────────────────────────────────

def extract_lighting_style(img_bgr: np.ndarray) -> dict:
    """
    Extracts:
      - avg_brightness       : float  [0–255]
      - contrast             : float  (std dev of grayscale)
      - shadow_ratio         : float  (fraction of dark pixels)
      - highlight_ratio      : float  (fraction of bright pixels)
      - light_source_quadrant: str   {top-left, top-right, bottom-left, bottom-right, diffuse}
      - lighting_type        : str   {dramatic, flat, soft, dark-moody}
    """
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    h, w = gray.shape

    avg_brightness  = float(np.mean(gray))
    contrast        = float(np.std(gray))
    shadow_ratio    = float(np.sum(gray < 60)  / gray.size)
    highlight_ratio = float(np.sum(gray > 200) / gray.size)

    # Light source quadrant: find brightest quadrant
    quads = {
        "top-left":     np.mean(gray[:h//2,  :w//2]),
        "top-right":    np.mean(gray[:h//2,  w//2:]),
        "bottom-left":  np.mean(gray[h//2:,  :w//2]),
        "bottom-right": np.mean(gray[h//2:,  w//2:]),
    }
    brightest = max(quads, key=quads.get)
    quad_vals = np.array(list(quads.values()))
    # If all quadrants are close, light is diffuse
    if quad_vals.max() - quad_vals.min() < 15:
        light_quadrant = "diffuse"
    else:
        light_quadrant = brightest

    # Lighting type
    if contrast > 70 and shadow_ratio > 0.25:
        lighting = "dramatic"
    elif avg_brightness < 70:
        lighting = "dark-moody"
    elif contrast < 35:
        lighting = "flat"
    else:
        lighting = "soft"
    if DEBUG_VISUALS:
        heat = cv2.applyColorMap(gray.astype(np.uint8), cv2.COLORMAP_JET)
        cv2.imshow("Lighting Heatmap", heat)
        cv2.imwrite("heatmap.png", heat)
    return {
        "avg_brightness":        avg_brightness,
        "contrast":              contrast,
        "shadow_ratio":          shadow_ratio,
        "highlight_ratio":       highlight_ratio,
        "light_source_quadrant": light_quadrant,
        "lighting_type":         lighting,
    }


# ─────────────────────────────────────────────
# 5. LINE CHARACTER
# ─────────────────────────────────────────────

def extract_line_character(img_bgr: np.ndarray) -> dict:
    """
    Extracts:
      - contour_regularity   : float  (mean circularity of detected contours)
      - line_type            : str   {geometric, organic}
      - art_style_hint       : str   {cartoon, realistic}
    """
    gray    = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges   = cv2.Canny(blurred, 30, 100)

    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    circularities = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        perim = cv2.arcLength(cnt, True)
        if perim > 0 and area > 20:
            circularity = 4 * np.pi * area / (perim ** 2)
            circularities.append(min(circularity, 1.0))

    if circularities:
        contour_regularity = float(np.mean(circularities))
    else:
        contour_regularity = 0.5

    # Line type: high regularity → geometric; low → organic
    line_type = "geometric" if contour_regularity > 0.55 else "organic"

    # Art style hint: cartoon lines are bold + uniform thickness
    edge_density = float(np.sum(edges > 0) / edges.size)
    art_style = "cartoon" if (edge_density > 0.12 and contour_regularity > 0.5) else "realistic"
    if DEBUG_VISUALS:
        debug_img = img_bgr.copy()
        cv2.drawContours(debug_img, contours, -1, (0,255,0), 1)
        cv2.imwrite("contours.png", debug_img)
    return {
        "contour_regularity": contour_regularity,
        "line_type":          line_type,
        "art_style_hint":     art_style,
    }


# ─────────────────────────────────────────────
# 6. SHADING STYLE
# ─────────────────────────────────────────────

def extract_shading_style(img_bgr: np.ndarray) -> dict:
    """
    Extracts:
      - tonal_distribution   : dict  {shadows, midtones, highlights} as fractions
      - gradient_bimodality  : float (bimodality coefficient of grayscale histogram)
      - shading_style        : str   {cel-shaded, flat, semi-realistic, realistic}
    """
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)

    # Tonal distribution
    total = gray.size
    tonal = {
        "shadows":    float(np.sum(gray < 85)               / total),
        "midtones":   float(np.sum((gray >= 85) & (gray < 170)) / total),
        "highlights": float(np.sum(gray >= 170)             / total),
    }

    # Gradient bimodality: measures how bimodal the histogram is
    # Bimodality coefficient = (skewness² + 1) / kurtosis
    flat_pixels = gray.flatten()
    mean   = np.mean(flat_pixels)
    std    = np.std(flat_pixels)  + 1e-6
    skew   = float(np.mean(((flat_pixels - mean) / std) ** 3))
    kurt   = float(np.mean(((flat_pixels - mean) / std) ** 4))
    bimod  = (skew ** 2 + 1) / (kurt + 1e-6)

    # Shading classification
    # Cel-shading: very bimodal (hard transitions), low midtone ratio
    # Flat: mostly one tone, low contrast
    # Realistic: smooth gradient, low bimodality
    contrast = float(np.std(gray))
    if bimod > 0.5 and tonal["midtones"] < 0.3:
        shading = "cel-shaded"
    elif contrast < 30:
        shading = "flat"
    elif bimod < 0.3 and tonal["midtones"] > 0.45:
        shading = "realistic"
    else:
        shading = "semi-realistic"

    return {
        "tonal_distribution":  tonal,
        "gradient_bimodality": bimod,
        "shading_style":       shading,
    }


# ─────────────────────────────────────────────
# MASTER EXTRACTOR
# ─────────────────────────────────────────────

def extract_all_attributes(image_input) -> dict:
    """
    Main entry point. Accepts:
      - file path (str)
      - PIL Image
      - numpy array (BGR, as returned by cv2.imread)

    Returns a dict with all 6 dimension results.
    """
    if isinstance(image_input, str):
        img_bgr = cv2.imread(image_input)
        if img_bgr is None:
            raise ValueError(f"Could not read image at: {image_input}")
    elif isinstance(image_input, Image.Image):
        img_bgr = cv2.cvtColor(np.array(image_input.convert("RGB")), cv2.COLOR_RGB2BGR)
    elif isinstance(image_input, np.ndarray):
        img_bgr = image_input
    else:
        raise TypeError(f"Unsupported image type: {type(image_input)}")

    return {
        "color_style":       extract_color_style(img_bgr),
        "brushwork_style":   extract_brushwork_style(img_bgr),
        "composition_style": extract_composition_style(img_bgr),
        "lighting_style":    extract_lighting_style(img_bgr),
        "line_character":    extract_line_character(img_bgr),
        "shading_style":     extract_shading_style(img_bgr),
    }


# ─────────────────────────────────────────────
# PROFILE BUILDER (for multiple past artworks)
# ─────────────────────────────────────────────

def build_artist_profile(image_paths: list[str]) -> dict:
    """
    Given a list of 5–10 artwork image paths, extracts attributes from
    each and averages numeric values / majority-votes categorical labels
    to produce a single artist style fingerprint.
    """
    all_attrs = [extract_all_attributes(p) for p in image_paths]

    def avg_numeric(key_chain):
        """Navigate nested keys and average float values."""
        vals = []
        for a in all_attrs:
            node = a
            for k in key_chain:
                node = node[k]
            if isinstance(node, (int, float)):
                vals.append(node)
        return float(np.mean(vals)) if vals else 0.0

    def majority_vote(key_chain):
        labels = []
        for a in all_attrs:
            node = a
            for k in key_chain:
                node = node[k]
            if isinstance(node, str):
                labels.append(node)
        if not labels:
            return "unknown"
        return max(set(labels), key=labels.count)

    def avg_palette(all_attrs):
        """Average the dominant palettes across artworks."""
        palettes = [a["color_style"]["dominant_palette"] for a in all_attrs]
        all_colors = np.vstack(palettes)
        kmeans = KMeans(n_clusters=5, n_init=5, random_state=42).fit(all_colors)
        return kmeans.cluster_centers_.astype(int).tolist()

    def avg_tonal(all_attrs):
        keys = ["shadows", "midtones", "highlights"]
        return {
            k: float(np.mean([a["shading_style"]["tonal_distribution"][k] for a in all_attrs]))
            for k in keys
        }

    profile = {
        "color_style": {
            "avg_saturation":   avg_numeric(["color_style", "avg_saturation"]),
            "avg_brightness":   avg_numeric(["color_style", "avg_brightness"]),
            "hue_variance":     avg_numeric(["color_style", "hue_variance"]),
            "dominant_palette": avg_palette(all_attrs),
            "color_mood":       majority_vote(["color_style", "color_mood"]),
        },
        "brushwork_style": {
            "edge_density":           avg_numeric(["brushwork_style", "edge_density"]),
            "texture_roughness":      avg_numeric(["brushwork_style", "texture_roughness"]),
            "stroke_direction_chaos": avg_numeric(["brushwork_style", "stroke_direction_chaos"]),
            "rendering_style":        majority_vote(["brushwork_style", "rendering_style"]),
        },
        "composition_style": {
            "center_offset_x":    avg_numeric(["composition_style", "center_offset_x"]),
            "center_offset_y":    avg_numeric(["composition_style", "center_offset_y"]),
            "horizontal_balance": avg_numeric(["composition_style", "horizontal_balance"]),
            "vertical_balance":   avg_numeric(["composition_style", "vertical_balance"]),
            "composition_type":   majority_vote(["composition_style", "composition_type"]),
        },
        "lighting_style": {
            "avg_brightness":        avg_numeric(["lighting_style", "avg_brightness"]),
            "contrast":              avg_numeric(["lighting_style", "contrast"]),
            "shadow_ratio":          avg_numeric(["lighting_style", "shadow_ratio"]),
            "highlight_ratio":       avg_numeric(["lighting_style", "highlight_ratio"]),
            "light_source_quadrant": majority_vote(["lighting_style", "light_source_quadrant"]),
            "lighting_type":         majority_vote(["lighting_style", "lighting_type"]),
        },
        "line_character": {
            "contour_regularity": avg_numeric(["line_character", "contour_regularity"]),
            "line_type":          majority_vote(["line_character", "line_type"]),
            "art_style_hint":     majority_vote(["line_character", "art_style_hint"]),
        },
        "shading_style": {
            "tonal_distribution":  avg_tonal(all_attrs),
            "gradient_bimodality": avg_numeric(["shading_style", "gradient_bimodality"]),
            "shading_style":       majority_vote(["shading_style", "shading_style"]),
        },
        "num_artworks": len(image_paths),
        "profile_type": "artist_uploaded",
    }
    return profile


# ─────────────────────────────────────────────
# QUICK TEST
# ─────────────────────────────────────────────

if __name__ == "__main__":
    import json, sys

    if len(sys.argv) < 2:
        print("Usage: python dimensions.py <image_path> [image_path2 ...]")
        sys.exit(1)

    paths = sys.argv[1:]

    if len(paths) == 1:
        print("\n── Single Image Attributes ──")
        attrs = extract_all_attributes(paths[0])
        print(json.dumps(attrs, indent=2))
    else:
        print(f"\n── Artist Profile from {len(paths)} artworks ──")
        profile = build_artist_profile(paths)
        print(json.dumps(profile, indent=2))
