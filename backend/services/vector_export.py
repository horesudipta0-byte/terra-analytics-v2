# =============================================================================
# backend/services/vector_export.py
# =============================================================================
# Vector processing and CAD export service using shapely and ezdxf.
#
# Implements:
#   1. Contour generation from nDSM/CHM rasters for feature delineation.
#   2. Zonal height extraction: overlay vector polygons on rasters to compute
#      per-feature absolute elevation statistics.
#   3. Multi-layered CAD DXF export with features assigned to separate layers
#      and Z-coordinates embedded as structural properties.
#
# Upstream:  Called by backend.tasks.processing_tasks via Celery workers.
# Downstream: Outputs land in settings.STORAGE_DELIVERABLES_DIR, served to
#             the frontend or downloaded by the client.
# =============================================================================

import logging
from pathlib import Path
from typing import Any

import ezdxf
import numpy as np
import rasterio
from rasterio.features import shapes as rasterio_shapes
from shapely.geometry import Polygon, MultiPolygon, mapping, shape
from shapely.ops import unary_union

from backend.core.config import settings

logger = logging.getLogger(__name__)

# Default minimum area in square map units for filtering noise polygons.
MIN_POLYGON_AREA = 5.0

# DXF layer color codes (AutoCAD Color Index).
LAYER_COLORS = {
    "BUILDINGS": 1,      # Red
    "CANOPY": 3,         # Green
    "GROUND": 8,         # Dark grey
    "CONTOURS": 5,       # Blue
    "BOUNDARIES": 7,     # White/Black
    "ANNOTATIONS": 2,    # Yellow
}


def extract_features_from_ndsm(
    ndsm_path: str,
    height_threshold: float = 2.0,
    min_area: float = MIN_POLYGON_AREA,
    feature_label: str = "BUILDINGS",
) -> dict[str, Any]:
    """
    Extract above-ground feature polygons from a normalized height model.

    Applies a height threshold to the nDSM raster to binarize pixels into
    feature (above threshold) and non-feature (below threshold) classes,
    then vectorizes the result into shapely polygons.

    Args:
        ndsm_path: Absolute path to the nDSM/CHM GeoTIFF.
        height_threshold: Minimum height in meters to classify as a feature.
                          Default: 2.0m (filters ground noise).
        min_area: Minimum polygon area in map units. Polygons smaller than
                  this are discarded as noise. Default: 5.0.
        feature_label: Label for the feature class (e.g., 'BUILDINGS',
                       'CANOPY'). Used as the DXF layer name.

    Returns:
        A dictionary containing:
            - features: List of dicts with 'geometry' (GeoJSON), 'area',
              'height_mean', 'height_max', 'height_min' per polygon.
            - feature_count: Number of features extracted.
            - crs_epsg: EPSG code of the source raster.
            - bounds: Geographic bounds of the source raster.
            - feature_label: The classification label applied.

    Raises:
        FileNotFoundError: If the nDSM file does not exist.
        RuntimeError: If rasterio cannot process the file.
    """
    ndsm_file = Path(ndsm_path)
    if not ndsm_file.exists():
        raise FileNotFoundError(f"nDSM raster not found: {ndsm_path}")

    logger.info(
        "Extracting features from nDSM: %s (threshold=%.1fm, label=%s)",
        ndsm_file.name,
        height_threshold,
        feature_label,
    )

    features = []

    with rasterio.open(ndsm_path) as ds:
        ndsm_data = ds.read(1).astype(np.float32)
        transform = ds.transform
        crs = ds.crs
        nodata = ds.nodata

        # ── Binarize: above threshold = feature ─────────────────────────
        valid_mask = np.ones(ndsm_data.shape, dtype=bool)
        if nodata is not None:
            valid_mask &= ~np.isclose(ndsm_data, nodata)
        valid_mask &= ~np.isnan(ndsm_data)

        feature_mask = (ndsm_data >= height_threshold) & valid_mask
        feature_binary = feature_mask.astype(np.uint8)

        # ── Vectorize binary mask into polygons ──────────────────────────
        for geom, value in rasterio_shapes(
            feature_binary, mask=feature_binary, transform=transform
        ):
            if value == 0:
                continue

            polygon = shape(geom)

            # Filter out tiny noise polygons.
            if polygon.area < min_area:
                continue

            # Ensure we have a valid polygon.
            if not polygon.is_valid:
                polygon = polygon.buffer(0)
            if polygon.is_empty:
                continue

            # ── Extract height statistics for this polygon ───────────────
            height_stats = _compute_zonal_heights(
                ndsm_data, polygon, transform, nodata
            )

            features.append({
                "geometry": mapping(polygon),
                "area": round(polygon.area, 2),
                "perimeter": round(polygon.length, 2),
                "centroid": {
                    "x": round(polygon.centroid.x, 6),
                    "y": round(polygon.centroid.y, 6),
                },
                **height_stats,
            })

    # Sort by area descending (largest features first).
    features.sort(key=lambda f: f["area"], reverse=True)

    epsg = None
    try:
        epsg = crs.to_epsg()
    except Exception:
        pass

    result = {
        "features": features,
        "feature_count": len(features),
        "feature_label": feature_label,
        "crs_epsg": epsg,
        "height_threshold": height_threshold,
        "min_area": min_area,
    }

    logger.info(
        "Feature extraction complete: %d %s features found.",
        len(features),
        feature_label,
    )

    return result


def generate_cad_drawing(
    feature_sets: list[dict[str, Any]],
    output_dir: str | None = None,
    output_filename: str = "output_drawing.dxf",
    title_text: str = "Terra Analytics V2 - Feature Export",
    contours: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Generate a multi-layered CAD DXF drawing from extracted feature sets.

    Each feature set is assigned to a dedicated DXF layer with distinct colors.
    Feature polygons are drawn as LWPOLYLINE entities with Z-coordinates
    stored as XDATA (extended entity data) for downstream CAD compatibility.

    Height annotations are placed at each feature's centroid showing the
    maximum height value.

    Args:
        feature_sets: List of feature extraction results from
                      extract_features_from_ndsm(). Each dict must contain
                      'features' and 'feature_label' keys.
        output_filename: Name for the output DXF file.
        title_text: Title block annotation text.

    Returns:
        A dictionary containing:
            - output_path: Absolute path to the generated DXF file.
            - layers: List of layer names and feature counts.
            - total_entities: Total number of DXF entities created.

    Raises:
        ValueError: If feature_sets is empty.
    """
    if not feature_sets:
        raise ValueError("No feature sets provided for CAD export.")

    _out_dir = Path(output_dir) if output_dir else settings.STORAGE_DELIVERABLES_DIR
    _out_dir.mkdir(parents=True, exist_ok=True)
    output_path = _out_dir / output_filename

    logger.info("Generating CAD drawing: %s", output_filename)

    # ── Create DXF Document (AutoCAD 2018 compatible) ────────────────────
    doc = ezdxf.new(dxfversion="R2018")
    msp = doc.modelspace()

    # Register application ID for extended data.
    doc.appids.new("TERRA_ANALYTICS")

    layer_info = []
    total_entities = 0

    for feature_set in feature_sets:
        label = feature_set.get("feature_label", "FEATURES")
        features = feature_set.get("features", [])

        # ── Create layer ─────────────────────────────────────────────────
        color = LAYER_COLORS.get(label.upper(), 7)
        if label not in doc.layers:
            doc.layers.add(
                name=label,
                color=color,
                linetype="Continuous",
            )

        # ── Create annotation layer ──────────────────────────────────────
        anno_layer = f"{label}_ANNO"
        if anno_layer not in doc.layers:
            doc.layers.add(
                name=anno_layer,
                color=LAYER_COLORS.get("ANNOTATIONS", 2),
                linetype="Continuous",
            )

        entity_count = 0

        for feature in features:
            geom = shape(feature["geometry"])
            height_max = feature.get("height_max", 0.0)
            height_mean = feature.get("height_mean", 0.0)

            # ── Draw polygon outlines ────────────────────────────────────
            polygons = []
            if isinstance(geom, Polygon):
                polygons = [geom]
            elif isinstance(geom, MultiPolygon):
                polygons = list(geom.geoms)

            for poly in polygons:
                if poly.is_empty or not poly.is_valid:
                    continue

                # Draw exterior ring as LWPOLYLINE.
                coords = list(poly.exterior.coords)
                if len(coords) < 3:
                    continue

                # Convert to 2D points for LWPOLYLINE.
                points_2d = [(c[0], c[1]) for c in coords]

                polyline = msp.add_lwpolyline(
                    points_2d,
                    close=True,
                    dxfattribs={
                        "layer": label,
                        "color": color,
                    },
                )

                # Attach height data as XDATA.
                polyline.set_xdata(
                    "TERRA_ANALYTICS",
                    [
                        (1000, f"height_max={height_max:.2f}"),
                        (1000, f"height_mean={height_mean:.2f}"),
                        (1000, f"area={feature.get('area', 0):.2f}"),
                        (1040, height_max),  # Real value for programmatic access.
                    ],
                )

                entity_count += 1

                # Draw interior rings (holes) if present.
                for interior in poly.interiors:
                    hole_coords = [(c[0], c[1]) for c in interior.coords]
                    if len(hole_coords) >= 3:
                        msp.add_lwpolyline(
                            hole_coords,
                            close=True,
                            dxfattribs={
                                "layer": label,
                                "linetype": "DASHED",
                            },
                        )
                        entity_count += 1

            # ── Add height annotation at centroid ────────────────────────
            centroid = feature.get("centroid", {})
            cx = centroid.get("x", 0)
            cy = centroid.get("y", 0)

            if cx != 0 and cy != 0 and height_max > 0:
                msp.add_text(
                    f"H={height_max:.1f}m",
                    dxfattribs={
                        "layer": anno_layer,
                        "height": max(0.5, height_max * 0.1),
                        "insert": (cx, cy),
                        "color": LAYER_COLORS.get("ANNOTATIONS", 2),
                    },
                )
                entity_count += 1

        layer_info.append({
            "layer_name": label,
            "feature_count": len(features),
            "entity_count": entity_count,
            "color_index": color,
        })
        total_entities += entity_count

    # ── Draw contour lines if provided ───────────────────────────────────
    if contours:
        contour_layer = "CONTOURS"
        if contour_layer not in doc.layers:
            doc.layers.add(
                name=contour_layer,
                color=LAYER_COLORS.get("CONTOURS", 5),
                linetype="Continuous",
            )

        contour_major_layer = "CONTOURS_MAJOR"
        if contour_major_layer not in doc.layers:
            doc.layers.add(
                name=contour_major_layer,
                color=LAYER_COLORS.get("CONTOURS", 5),
                linetype="Continuous",
            )

        contour_count = 0
        for c in contours.get("minor_contours", []):
            from shapely.geometry import shape as shp
            geom = shp(c["geometry"])
            coords = list(geom.coords)
            if len(coords) < 2:
                continue
            points_2d = [(pt[0], pt[1]) for pt in coords]
            layer_name = contour_major_layer if c.get("is_major") else contour_layer
            lw = 0.5 if c.get("is_major") else 0.15
            msp.add_lwpolyline(
                points_2d,
                close=False,
                dxfattribs={"layer": layer_name, "const_width": lw},
            )
            contour_count += 1

        layer_info.append({
            "layer_name": "CONTOURS",
            "feature_count": contour_count,
            "entity_count": contour_count,
            "color_index": LAYER_COLORS.get("CONTOURS", 5),
        })
        total_entities += contour_count

    # ── Save DXF File ────────────────────────────────────────────────────
    doc.saveas(str(output_path))

    result = {
        "output_path": str(output_path),
        "output_filename": output_filename,
        "layers": layer_info,
        "total_entities": total_entities,
    }

    logger.info(
        "CAD drawing generated: %s | %d layers, %d entities",
        output_filename,
        len(layer_info),
        total_entities,
    )

    return result


def _compute_zonal_heights(
    raster_data: np.ndarray,
    polygon: Polygon,
    transform: rasterio.transform.Affine,
    nodata: float | None,
) -> dict[str, float]:
    """
    Compute zonal height statistics for a polygon overlay on a raster.

    Extracts the pixel values within the polygon's bounding box and
    computes min, max, and mean heights for the overlapping pixels.

    This is an approximation using the bounding box — for production
    accuracy with complex polygon shapes, a rasterized mask approach
    would be used (future enhancement).

    Args:
        raster_data: The full nDSM raster as a 2D numpy array.
        polygon: Shapely polygon defining the zone.
        transform: Rasterio affine transform for the raster.
        nodata: Nodata value for the raster.

    Returns:
        Dict with height_min, height_max, height_mean.
    """
    try:
        # Get bounding box in pixel coordinates.
        bounds = polygon.bounds  # (minx, miny, maxx, maxy)
        inv_transform = ~transform

        # Convert geographic bounds to pixel indices.
        col_min, row_max = inv_transform * (bounds[0], bounds[1])
        col_max, row_min = inv_transform * (bounds[2], bounds[3])

        # Clamp to raster dimensions.
        row_min = max(0, int(row_min))
        row_max = min(raster_data.shape[0], int(row_max) + 1)
        col_min = max(0, int(col_min))
        col_max = min(raster_data.shape[1], int(col_max) + 1)

        if row_min >= row_max or col_min >= col_max:
            return {"height_min": 0.0, "height_max": 0.0, "height_mean": 0.0}

        # Extract the window of data.
        window_data = raster_data[row_min:row_max, col_min:col_max]

        # Mask out nodata and NaN values.
        valid_mask = np.ones(window_data.shape, dtype=bool)
        if nodata is not None:
            valid_mask &= ~np.isclose(window_data, nodata)
        valid_mask &= ~np.isnan(window_data)
        valid_mask &= window_data > 0  # Only positive heights.

        valid_values = window_data[valid_mask]

        if valid_values.size == 0:
            return {"height_min": 0.0, "height_max": 0.0, "height_mean": 0.0}

        return {
            "height_min": round(float(np.min(valid_values)), 2),
            "height_max": round(float(np.max(valid_values)), 2),
            "height_mean": round(float(np.mean(valid_values)), 2),
        }

    except Exception as exc:
        logger.debug("Zonal height computation failed: %s", exc)
        return {"height_min": 0.0, "height_max": 0.0, "height_mean": 0.0}
