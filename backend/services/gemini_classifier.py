"""
Vision-based feature extraction from aerial orthomosaic imagery.

Supports two backends:
  1. llama.cpp with Gemma4 (local, default) — no upload limits
  2. Gemini API (cloud) — requires API key

Strategy for massive orthomosaics (5+ GB TIF):
  1. Open with rasterio (memory-mapped, doesn't load entire file)
  2. Downsample to ~4000×4000 max using windowed reads
  3. Tile into a grid (e.g., 5×5 = 25 tiles, each ~800×800)
  4. Compress each tile to JPEG (~50–150 KB)
  5. Send to vision model for classification
  6. Map classifications back to geo-coordinates
  7. Combine with nDSM height data for refinement
"""

import base64
import io
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
from rasterio.enums import Resampling
from PIL import Image
from shapely.geometry import Polygon, MultiPolygon, mapping
from shapely.ops import unary_union

from backend.core.config import settings

logger = logging.getLogger(__name__)

# ── Feature categories matching the reference survey map ─────────────────
FEATURE_CATEGORIES = [
    "BUILDINGS", "STRUCTURES", "ROADS_PAVED", "ROADS_DIRT",
    "WATER_BODY", "VEGETATION", "FOREST", "GREENHOUSE",
    "FENCED_LAND", "CULVERT", "BARE_GROUND",
]

FEATURE_COLORS = {
    "BUILDINGS":     "#FF0000",
    "STRUCTURES":    "#CC0000",
    "ROADS_PAVED":   "#FF00FF",
    "ROADS_DIRT":    "#8B4513",
    "WATER_BODY":    "#00CED1",
    "VEGETATION":    "#32CD32",
    "FOREST":        "#006400",
    "GREENHOUSE":    "#00FF7F",
    "FENCED_LAND":   "#FFD700",
    "CULVERT":       "#4169E1",
    "BARE_GROUND":   "#D2B48C",
}

CLASSIFICATION_PROMPT = """You are an expert GIS analyst examining a drone/aerial survey image tile.
Identify ALL land features visible in this image tile.

For each distinct feature, return a JSON object:
- "type": EXACTLY one of: BUILDINGS, STRUCTURES, ROADS_PAVED, ROADS_DIRT, WATER_BODY, VEGETATION, FOREST, GREENHOUSE, FENCED_LAND, CULVERT, BARE_GROUND
- "coverage_percent": approximate percentage of the tile (1-100)
- "location": one of "top-left", "top-right", "bottom-left", "bottom-right", "center", "top", "bottom", "left", "right", "full"
- "confidence": 0.0 to 1.0

Return ONLY a valid JSON array. No markdown fences, no explanation.
Example: [{"type": "VEGETATION", "coverage_percent": 60, "location": "full", "confidence": 0.9}, {"type": "BUILDINGS", "coverage_percent": 15, "location": "center", "confidence": 0.8}]
"""


def extract_features_with_vision(
    ortho_path: str,
    ndsm_path: str | None = None,
    output_dir: str | None = None,
    progress_callback=None,
) -> list[dict[str, Any]]:
    """
    Extract and classify features from an orthomosaic using a vision model.

    Handles massive files (5+ GB) through windowed rasterio reads.
    """
    ortho_file = Path(ortho_path)
    if not ortho_file.exists():
        raise FileNotFoundError(f"Orthomosaic not found: {ortho_path}")

    provider = settings.VISION_PROVIDER
    grid_rows = settings.VISION_TILE_GRID_ROWS
    grid_cols = settings.VISION_TILE_GRID_COLS
    max_res = settings.VISION_MAX_RESOLUTION

    logger.info("Feature extraction: provider=%s, grid=%dx%d, max_res=%d",
                provider, grid_rows, grid_cols, max_res)

    # ── Step 1: Tile the orthomosaic (memory-efficient) ──────────────────
    if progress_callback:
        progress_callback("Tiling orthomosaic for vision analysis...")

    tiles, tile_bounds, crs = _tile_orthomosaic_efficient(
        ortho_path, grid_rows, grid_cols, max_res
    )
    logger.info("Created %d tiles (%dx%d grid)", len(tiles), grid_rows, grid_cols)

    # ── Step 2: Classify each tile ───────────────────────────────────────
    tile_classifications = []
    total = len(tiles)

    for i, (tile_img, bounds) in enumerate(zip(tiles, tile_bounds)):
        if progress_callback:
            progress_callback(f"Classifying tile {i+1}/{total} with {provider}...")

        try:
            if provider == "llamacpp":
                classification = _classify_tile_llamacpp(tile_img, i)
            elif provider == "gemini":
                classification = _classify_tile_gemini(tile_img, i)
            else:
                classification = _classify_tile_llamacpp(tile_img, i)

            tile_classifications.append({
                "tile_index": i,
                "bounds": bounds,
                "classifications": classification,
            })
            logger.info("Tile %d/%d: %d features", i + 1, total, len(classification))

        except Exception as e:
            logger.error("Tile %d failed: %s", i, e)
            tile_classifications.append({
                "tile_index": i, "bounds": bounds, "classifications": [],
            })

    # ── Step 3: Convert to geo-referenced polygons ───────────────────────
    if progress_callback:
        progress_callback("Building geo-referenced feature polygons...")

    feature_sets = _build_feature_polygons(tile_classifications, crs)

    # ── Step 4: Refine with nDSM ─────────────────────────────────────────
    if ndsm_path and Path(ndsm_path).exists():
        if progress_callback:
            progress_callback("Refining with height data...")
        _add_height_stats(feature_sets, ndsm_path)

    total_f = sum(len(fs.get("features", [])) for fs in feature_sets)
    logger.info("Extraction complete: %d features in %d categories", total_f, len(feature_sets))
    return feature_sets


# ═════════════════════════════════════════════════════════════════════════
# TILING — memory-efficient for massive orthomosaics
# ═════════════════════════════════════════════════════════════════════════

def _tile_orthomosaic_efficient(
    ortho_path: str, rows: int, cols: int, max_resolution: int,
) -> tuple[list[Image.Image], list[dict], Any]:
    """
    Read an orthomosaic tile-by-tile.
    - GeoTIFF: uses rasterio windowed reads (memory-efficient for 5+ GB)
    - JPG/PNG: uses PIL (no geo-reference, uses pixel coords as bounds)
    """
    ext = Path(ortho_path).suffix.lower()

    if ext in (".jpg", ".jpeg", ".png"):
        return _tile_with_pil(ortho_path, rows, cols, max_resolution)
    else:
        return _tile_with_rasterio(ortho_path, rows, cols, max_resolution)


def _tile_with_rasterio(
    ortho_path: str, rows: int, cols: int, max_resolution: int,
) -> tuple[list[Image.Image], list[dict], Any]:
    """Tile a GeoTIFF using rasterio windowed reads."""
    with rasterio.open(ortho_path) as ds:
        scale = max(1, max(ds.width, ds.height) // max_resolution)
        band_count = min(ds.count, 3)

        full_bounds = ds.bounds
        x_range = full_bounds.right - full_bounds.left
        y_range = full_bounds.top - full_bounds.bottom
        crs = ds.crs

        tiles = []
        tile_bounds = []

        for r in range(rows):
            for c in range(cols):
                src_row_start = r * (ds.height // rows)
                src_col_start = c * (ds.width // cols)
                src_row_end = min((r + 1) * (ds.height // rows), ds.height)
                src_col_end = min((c + 1) * (ds.width // cols), ds.width)

                window = rasterio.windows.Window.from_slices(
                    (src_row_start, src_row_end),
                    (src_col_start, src_col_end),
                )

                out_h = max(1, (src_row_end - src_row_start) // scale)
                out_w = max(1, (src_col_end - src_col_start) // scale)

                data = ds.read(
                    list(range(1, band_count + 1)),
                    window=window,
                    out_shape=(band_count, out_h, out_w),
                    resampling=Resampling.average,
                )

                img_array = _to_uint8_rgb(data, band_count)
                tiles.append(Image.fromarray(img_array))

                geo_left = full_bounds.left + (c / cols) * x_range
                geo_right = full_bounds.left + ((c + 1) / cols) * x_range
                geo_top = full_bounds.top - (r / rows) * y_range
                geo_bottom = full_bounds.top - ((r + 1) / rows) * y_range
                tile_bounds.append({
                    "left": geo_left, "right": geo_right,
                    "top": geo_top, "bottom": geo_bottom,
                })

    return tiles, tile_bounds, crs


def _tile_with_pil(
    ortho_path: str, rows: int, cols: int, max_resolution: int,
) -> tuple[list[Image.Image], list[dict], None]:
    """Tile a JPG/PNG using PIL. Uses pixel coordinates as bounds (no CRS)."""
    img = Image.open(ortho_path)
    orig_w, orig_h = img.size

    # Downsample if needed
    scale = max(1, max(orig_w, orig_h) // max_resolution)
    if scale > 1:
        new_w = orig_w // scale
        new_h = orig_h // scale
        img = img.resize((new_w, new_h), Image.LANCZOS)
    else:
        new_w, new_h = orig_w, orig_h

    tile_w = new_w // cols
    tile_h = new_h // rows

    tiles = []
    tile_bounds = []

    for r in range(rows):
        for c in range(cols):
            x0 = c * tile_w
            y0 = r * tile_h
            x1 = min(x0 + tile_w, new_w)
            y1 = min(y0 + tile_h, new_h)

            tile_img = img.crop((x0, y0, x1, y1))
            tiles.append(tile_img)

            # Use pixel coordinates as synthetic bounds
            tile_bounds.append({
                "left": float(c * (orig_w // cols)),
                "right": float((c + 1) * (orig_w // cols)),
                "top": float(orig_h - r * (orig_h // rows)),
                "bottom": float(orig_h - (r + 1) * (orig_h // rows)),
            })

    img.close()
    logger.info("Tiled JPG/PNG (%dx%d) into %d tiles (no CRS)", orig_w, orig_h, len(tiles))
    return tiles, tile_bounds, None


def _to_uint8_rgb(data: np.ndarray, band_count: int) -> np.ndarray:
    """Convert rasterio band data to uint8 RGB array."""
    if data.dtype == np.uint8:
        bands = data
    else:
        bands = np.empty_like(data, dtype=np.uint8)
        for b in range(data.shape[0]):
            band = data[b].astype(np.float32)
            valid = band[band > 0]
            if valid.size > 0:
                p2, p98 = np.percentile(valid, [2, 98])
                if p98 > p2:
                    band = np.clip((band - p2) / (p98 - p2) * 255, 0, 255)
                else:
                    band = np.clip(band, 0, 255)
            bands[b] = band.astype(np.uint8)
        data = bands

    if band_count == 1:
        return np.stack([data[0]] * 3, axis=-1)
    elif band_count == 2:
        return np.stack([data[0], data[1], data[0]], axis=-1)
    else:
        return np.transpose(data[:3], (1, 2, 0))


# ═════════════════════════════════════════════════════════════════════════
# CLASSIFICATION BACKENDS
# ═════════════════════════════════════════════════════════════════════════

def _classify_tile_llamacpp(tile_img: Image.Image, tile_index: int) -> list[dict]:
    """Classify a tile using local llama.cpp server with Gemma4 vision."""
    import httpx

    # Encode tile as base64 JPEG
    buf = io.BytesIO()
    tile_img.save(buf, format="JPEG", quality=80)
    img_b64 = base64.b64encode(buf.getvalue()).decode("utf-8")

    payload = {
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"},
                    },
                    {
                        "type": "text",
                        "text": CLASSIFICATION_PROMPT,
                    },
                ],
            }
        ],
        "temperature": 0.1,
        "max_tokens": 1024,
    }

    url = f"{settings.LLAMACPP_BASE_URL}/v1/chat/completions"

    try:
        resp = httpx.post(url, json=payload, timeout=120.0)
        resp.raise_for_status()
        result = resp.json()

        text = result["choices"][0]["message"]["content"].strip()
        return _parse_classification_json(text, tile_index)

    except httpx.ConnectError:
        logger.error("Cannot connect to llama.cpp at %s", settings.LLAMACPP_BASE_URL)
        raise RuntimeError(
            f"llama.cpp server not reachable at {settings.LLAMACPP_BASE_URL}. "
            "Make sure it's running with: llama-server -m gemma4.gguf --port 8080"
        )
    except Exception as e:
        logger.warning("llama.cpp tile %d failed: %s", tile_index, e)
        return []


def _classify_tile_gemini(tile_img: Image.Image, tile_index: int) -> list[dict]:
    """Classify a tile using Gemini API."""
    from google import genai

    api_key = settings.GEMINI_API_KEY
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY not set in .env")

    client = genai.Client(api_key=api_key)

    buf = io.BytesIO()
    tile_img.save(buf, format="JPEG", quality=80)
    buf.seek(0)

    try:
        response = client.models.generate_content(
            model="gemini-2.0-flash",
            contents=[
                {
                    "parts": [
                        {"inline_data": {"mime_type": "image/jpeg", "data": buf.getvalue()}},
                        {"text": CLASSIFICATION_PROMPT},
                    ]
                }
            ],
        )
        text = response.text.strip()
        return _parse_classification_json(text, tile_index)

    except Exception as e:
        logger.warning("Gemini tile %d failed: %s", tile_index, e)
        return []


def _parse_classification_json(text: str, tile_index: int) -> list[dict]:
    """Parse the LLM's JSON response, handling markdown fences and junk."""
    # Strip markdown code fences
    if "```" in text:
        lines = text.split("\n")
        clean = []
        inside = False
        for line in lines:
            if line.strip().startswith("```"):
                inside = not inside
                continue
            if inside or not any(line.strip().startswith(c) for c in ["```"]):
                clean.append(line)
        text = "\n".join(clean).strip()

    # Try to find JSON array
    start = text.find("[")
    end = text.rfind("]")
    if start == -1 or end == -1:
        logger.warning("Tile %d: no JSON array found in response", tile_index)
        return []

    json_str = text[start:end + 1]

    try:
        classifications = json.loads(json_str)
    except json.JSONDecodeError as e:
        logger.warning("Tile %d: JSON parse error: %s", tile_index, e)
        return []

    if not isinstance(classifications, list):
        classifications = [classifications]

    valid = []
    for c in classifications:
        if not isinstance(c, dict) or "type" not in c:
            continue
        c["type"] = c["type"].upper().replace(" ", "_")
        # Normalize common variations
        type_aliases = {
            "BUILDING": "BUILDINGS",
            "ROAD_PAVED": "ROADS_PAVED", "PAVED_ROAD": "ROADS_PAVED",
            "ROAD_DIRT": "ROADS_DIRT", "DIRT_ROAD": "ROADS_DIRT",
            "ROAD": "ROADS_DIRT",
            "WATER": "WATER_BODY", "RESERVOIR": "WATER_BODY",
            "TREES": "FOREST", "TREE": "VEGETATION",
            "GRASS": "VEGETATION", "GRASSLAND": "VEGETATION",
            "FENCE": "FENCED_LAND", "FENCED": "FENCED_LAND",
            "STRUCTURE": "STRUCTURES",
            "GROUND": "BARE_GROUND", "SOIL": "BARE_GROUND",
        }
        c["type"] = type_aliases.get(c["type"], c["type"])

        if c["type"] in FEATURE_CATEGORIES:
            valid.append(c)

    return valid


# ═════════════════════════════════════════════════════════════════════════
# POLYGON BUILDING
# ═════════════════════════════════════════════════════════════════════════

def _build_feature_polygons(
    tile_classifications: list[dict], crs,
) -> list[dict[str, Any]]:
    """Convert tile classifications to merged geo-referenced polygons."""
    features_by_type: dict[str, list[Polygon]] = {}

    for tc in tile_classifications:
        bounds = tc["bounds"]
        for cls in tc["classifications"]:
            feat_type = cls["type"]
            confidence = cls.get("confidence", 0.5)
            location = cls.get("location", "full")

            if confidence < 0.3:
                continue

            sub = _location_to_bounds(bounds, location)
            poly = Polygon([
                (sub["left"], sub["bottom"]),
                (sub["right"], sub["bottom"]),
                (sub["right"], sub["top"]),
                (sub["left"], sub["top"]),
            ])

            if poly.is_empty or not poly.is_valid:
                continue

            features_by_type.setdefault(feat_type, []).append(poly)

    epsg = None
    try:
        epsg = crs.to_epsg()
    except Exception:
        pass

    feature_sets = []
    for feat_type, polygons in features_by_type.items():
        # Merge adjacent polygons of the same type
        try:
            merged = unary_union(polygons)
            if merged.geom_type == "Polygon":
                merged_geoms = [merged]
            elif merged.geom_type == "MultiPolygon":
                merged_geoms = list(merged.geoms)
            else:
                merged_geoms = polygons
        except Exception:
            merged_geoms = polygons

        features = []
        for geom in merged_geoms:
            if geom.is_empty or geom.area < 1:
                continue
            features.append({
                "geometry": mapping(geom),
                "area": round(geom.area, 2),
                "perimeter": round(geom.length, 2),
                "centroid": {
                    "x": round(geom.centroid.x, 6),
                    "y": round(geom.centroid.y, 6),
                },
                "height_mean": 0.0,
                "height_max": 0.0,
                "height_min": 0.0,
            })

        if features:
            feature_sets.append({
                "feature_label": feat_type,
                "features": features,
                "feature_count": len(features),
                "crs_epsg": epsg,
                "color": FEATURE_COLORS.get(feat_type, "#FFFFFF"),
            })

    return feature_sets


def _location_to_bounds(tile_bounds: dict, location: str) -> dict:
    """Convert a location keyword to sub-bounds within a tile."""
    l, r = tile_bounds["left"], tile_bounds["right"]
    t, b = tile_bounds["top"], tile_bounds["bottom"]
    cx, cy = (l + r) / 2, (t + b) / 2

    locations = {
        "full":         {"left": l, "right": r, "top": t, "bottom": b},
        "top-left":     {"left": l, "right": cx, "top": t, "bottom": cy},
        "top-right":    {"left": cx, "right": r, "top": t, "bottom": cy},
        "bottom-left":  {"left": l, "right": cx, "top": cy, "bottom": b},
        "bottom-right": {"left": cx, "right": r, "top": cy, "bottom": b},
        "center":       {"left": l + (r-l)*0.25, "right": r - (r-l)*0.25,
                         "top": t - (t-b)*0.25, "bottom": b + (t-b)*0.25},
        "top":          {"left": l, "right": r, "top": t, "bottom": cy},
        "bottom":       {"left": l, "right": r, "top": cy, "bottom": b},
        "left":         {"left": l, "right": cx, "top": t, "bottom": b},
        "right":        {"left": cx, "right": r, "top": t, "bottom": b},
    }
    return locations.get(location, locations["full"])


# ═════════════════════════════════════════════════════════════════════════
# HEIGHT REFINEMENT
# ═════════════════════════════════════════════════════════════════════════

def _add_height_stats(feature_sets: list[dict], ndsm_path: str):
    """Sample nDSM heights at feature centroids."""
    try:
        with rasterio.open(ndsm_path) as ds:
            inv = ~ds.transform
            ndsm = ds.read(1).astype(np.float32)
            nodata = ds.nodata

            for fset in feature_sets:
                for feat in fset.get("features", []):
                    cx = feat["centroid"]["x"]
                    cy = feat["centroid"]["y"]
                    col, row = inv * (cx, cy)
                    col, row = int(col), int(row)

                    if 0 <= row < ndsm.shape[0] and 0 <= col < ndsm.shape[1]:
                        h = float(ndsm[row, col])
                        if nodata and np.isclose(h, nodata):
                            h = 0.0
                        if not np.isfinite(h):
                            h = 0.0
                        feat["height_mean"] = round(h, 2)
                        feat["height_max"] = round(h, 2)
    except Exception as e:
        logger.warning("Height refinement failed: %s", e)


# ═════════════════════════════════════════════════════════════════════════
# FALLBACK (no vision model)
# ═════════════════════════════════════════════════════════════════════════

def fallback_height_extraction(ndsm_path: str | None) -> list[dict[str, Any]]:
    """Simple height-only extraction when no vision model is available."""
    if not ndsm_path or not Path(ndsm_path).exists():
        return []

    from backend.services.vector_export import extract_features_from_ndsm

    buildings = extract_features_from_ndsm(
        ndsm_path=ndsm_path, height_threshold=2.5,
        min_area=10.0, feature_label="BUILDINGS",
    )
    buildings["color"] = FEATURE_COLORS["BUILDINGS"]

    veg = extract_features_from_ndsm(
        ndsm_path=ndsm_path, height_threshold=1.0,
        min_area=10.0, feature_label="VEGETATION",
    )
    veg["color"] = FEATURE_COLORS["VEGETATION"]

    return [buildings, veg]
