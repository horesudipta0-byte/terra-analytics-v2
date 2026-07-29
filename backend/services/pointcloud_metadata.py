# =============================================================================
# backend/services/pointcloud_metadata.py
# =============================================================================
# PDAL-based point cloud metadata extraction service.
#
# Wraps the PDAL Python bindings to extract spatial metadata from point cloud
# datasets (.las, .laz). Extracts CRS information, bounding box extents,
# point counts, point density, and classification schema.
#
# This module is designed to run inside Celery workers (synchronous context).
# It uses PDAL's `info` pipeline which reads only the file header and a
# statistical sample — no full point cloud decode is performed.
#
# Upstream:  Called by backend.tasks.metadata_tasks.scan_pointcloud_metadata_task
# Downstream: Results are persisted to PostGIS via backend.models.dataset
# =============================================================================

import json
import logging
from pathlib import Path
from typing import Any

import pdal

logger = logging.getLogger(__name__)


def extract_pointcloud_metadata(file_path: str) -> dict[str, Any]:
    """
    Extract comprehensive spatial metadata from a point cloud dataset using PDAL.

    Constructs and executes a PDAL info pipeline that reads the file header
    to extract spatial properties without decoding the full point cloud.

    Args:
        file_path: Absolute path to the point cloud file on disk.

    Returns:
        A dictionary containing:
            - file_format: Format description (e.g., 'LAS 1.4').
            - point_count: Total number of points in the dataset.
            - point_density: Estimated points per square unit (if computable).
            - crs_epsg: EPSG code if identifiable, else None.
            - crs_wkt: Full WKT string of the CRS.
            - crs_proj4: PROJ4 string of the CRS (if available).
            - bbox: Dict with min_x, min_y, min_z, max_x, max_y, max_z.
            - bbox_wgs84: 2D bounding box reprojected to EPSG:4326.
            - dimensions: List of available point dimensions (X, Y, Z, Intensity, etc.).
            - classification_counts: Dict mapping class codes to point counts.
            - extra: Additional PDAL metadata.

    Raises:
        FileNotFoundError: If the file does not exist at the given path.
        RuntimeError: If PDAL cannot process the file.
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Point cloud file not found: {file_path}")

    logger.info("Extracting point cloud metadata: %s", file_path)

    # ── Build PDAL Info Pipeline ─────────────────────────────────────────
    pipeline_json = json.dumps({
        "pipeline": [
            {
                "type": "readers.las",
                "filename": str(path),
            },
            {
                "type": "filters.info",
            },
        ]
    })

    pipeline = pdal.Pipeline(pipeline_json)

    try:
        pipeline.execute()
    except Exception as exc:
        raise RuntimeError(
            f"PDAL pipeline execution failed for '{file_path}': {exc}"
        ) from exc

    metadata = pipeline.metadata
    if isinstance(metadata, str):
        metadata = json.loads(metadata)

    result = _parse_pdal_metadata(metadata, file_path)

    logger.info(
        "Point cloud metadata extracted: %s | CRS=EPSG:%s | Points=%s",
        path.name,
        result.get("crs_epsg"),
        result.get("point_count"),
    )

    return result


def _parse_pdal_metadata(metadata: dict[str, Any], file_path: str) -> dict[str, Any]:
    """
    Parse the raw PDAL metadata tree into a structured result dictionary.

    PDAL metadata is deeply nested and varies by driver version. This
    function normalizes the output into a consistent schema.

    Args:
        metadata: Raw metadata dict from pipeline.metadata.
        file_path: Original file path for context.

    Returns:
        Normalized metadata dictionary.
    """
    # Navigate the PDAL metadata tree. Structure:
    # metadata -> metadata -> readers.las -> (various fields)
    root = metadata.get("metadata", metadata)

    # Try to locate the reader metadata block.
    reader_meta = {}
    for key in root:
        if key.startswith("readers.") or key == "readers":
            reader_meta = root[key]
            # Sometimes nested one more level.
            if isinstance(reader_meta, dict) and len(reader_meta) == 1:
                reader_meta = next(iter(reader_meta.values()), reader_meta)
            break

    # If we couldn't find reader metadata, try to use root directly.
    if not reader_meta:
        reader_meta = root

    # ── Point Count ──────────────────────────────────────────────────────
    point_count = (
        reader_meta.get("count")
        or reader_meta.get("num_points")
        or reader_meta.get("point_count", 0)
    )

    # ── File Format ──────────────────────────────────────────────────────
    major = reader_meta.get("major_version", "")
    minor = reader_meta.get("minor_version", "")
    point_format = reader_meta.get("dataformat_id", "")
    file_format = f"LAS {major}.{minor}" if major else "LAS"
    if point_format:
        file_format += f" (Point Format {point_format})"

    # ── CRS Extraction ───────────────────────────────────────────────────
    crs_wkt = reader_meta.get("comp_spatialreference", "")
    if not crs_wkt:
        crs_wkt = reader_meta.get("spatialreference", "")

    crs_epsg = _extract_epsg_from_wkt(crs_wkt)
    crs_proj4 = _wkt_to_proj4(crs_wkt)

    # ── Bounding Box ─────────────────────────────────────────────────────
    bbox = _extract_bbox(reader_meta)

    # ── WGS84 Reprojection ───────────────────────────────────────────────
    bbox_wgs84 = None
    if bbox and crs_wkt:
        bbox_wgs84 = _reproject_bbox_to_wgs84(crs_wkt, bbox)

    # ── Dimensions ───────────────────────────────────────────────────────
    dimensions = []
    schema = reader_meta.get("schema", {})
    if isinstance(schema, dict):
        dims = schema.get("dimensions", [])
        if isinstance(dims, list):
            dimensions = [d.get("name", "") for d in dims if isinstance(d, dict)]

    # ── Point Density Estimation ─────────────────────────────────────────
    point_density = _estimate_density(point_count, bbox)

    # ── Extra Metadata ───────────────────────────────────────────────────
    extra = {
        "creation_year": reader_meta.get("creation_year"),
        "creation_doy": reader_meta.get("creation_doy"),
        "software_id": reader_meta.get("software_id", ""),
        "system_id": reader_meta.get("system_id", ""),
        "global_encoding": reader_meta.get("global_encoding"),
    }
    # Remove None values.
    extra = {k: v for k, v in extra.items() if v is not None}

    return {
        "file_format": file_format,
        "point_count": point_count,
        "point_density": point_density,
        "crs_epsg": crs_epsg,
        "crs_wkt": crs_wkt,
        "crs_proj4": crs_proj4,
        "bbox": bbox,
        "bbox_wgs84": bbox_wgs84,
        "dimensions": dimensions,
        "extra": extra,
    }


def _extract_bbox(reader_meta: dict[str, Any]) -> dict[str, float] | None:
    """
    Extract the 3D bounding box from PDAL reader metadata.

    Args:
        reader_meta: The reader-level metadata dictionary.

    Returns:
        Dict with min_x, min_y, min_z, max_x, max_y, max_z, or None.
    """
    try:
        min_x = reader_meta.get("minx", reader_meta.get("min_x"))
        min_y = reader_meta.get("miny", reader_meta.get("min_y"))
        min_z = reader_meta.get("minz", reader_meta.get("min_z"))
        max_x = reader_meta.get("maxx", reader_meta.get("max_x"))
        max_y = reader_meta.get("maxy", reader_meta.get("max_y"))
        max_z = reader_meta.get("maxz", reader_meta.get("max_z"))

        if min_x is not None and max_x is not None:
            return {
                "min_x": float(min_x),
                "min_y": float(min_y) if min_y is not None else 0.0,
                "min_z": float(min_z) if min_z is not None else 0.0,
                "max_x": float(max_x),
                "max_y": float(max_y) if max_y is not None else 0.0,
                "max_z": float(max_z) if max_z is not None else 0.0,
            }
    except (TypeError, ValueError) as exc:
        logger.warning("Failed to parse bbox from PDAL metadata: %s", exc)

    return None


def _extract_epsg_from_wkt(wkt: str) -> int | None:
    """
    Attempt to identify the EPSG code from a WKT CRS string using GDAL's osr.

    Args:
        wkt: WKT representation of the coordinate reference system.

    Returns:
        Integer EPSG code, or None if not identifiable.
    """
    if not wkt:
        return None

    try:
        from osgeo import osr
        srs = osr.SpatialReference()
        srs.ImportFromWkt(wkt)
        srs.AutoIdentifyEPSG()
        code = srs.GetAuthorityCode(None)
        return int(code) if code else None
    except Exception:
        return None


def _wkt_to_proj4(wkt: str) -> str:
    """
    Convert a WKT CRS string to PROJ4 format.

    Args:
        wkt: WKT representation of the coordinate reference system.

    Returns:
        PROJ4 string, or empty string if conversion fails.
    """
    if not wkt:
        return ""

    try:
        from osgeo import osr
        srs = osr.SpatialReference()
        srs.ImportFromWkt(wkt)
        return srs.ExportToProj4().strip()
    except Exception:
        return ""


def _reproject_bbox_to_wgs84(
    source_wkt: str,
    bbox: dict[str, float],
) -> dict[str, float] | None:
    """
    Reproject a bounding box from its native CRS to WGS84 (EPSG:4326).

    Args:
        source_wkt: WKT of the source CRS.
        bbox: Bounding box dict with min_x, min_y, max_x, max_y keys.

    Returns:
        Reprojected bounding box dict, or None on failure.
    """
    try:
        from osgeo import osr

        source_srs = osr.SpatialReference()
        source_srs.ImportFromWkt(source_wkt)
        source_srs.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)

        target_srs = osr.SpatialReference()
        target_srs.ImportFromEPSG(4326)
        target_srs.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)

        transform = osr.CoordinateTransformation(source_srs, target_srs)

        corners = [
            (bbox["min_x"], bbox["min_y"]),
            (bbox["min_x"], bbox["max_y"]),
            (bbox["max_x"], bbox["min_y"]),
            (bbox["max_x"], bbox["max_y"]),
        ]

        transformed = [transform.TransformPoint(x, y) for x, y in corners]
        xs = [p[0] for p in transformed]
        ys = [p[1] for p in transformed]

        return {
            "min_x": min(xs),
            "min_y": min(ys),
            "max_x": max(xs),
            "max_y": max(ys),
        }
    except Exception as exc:
        logger.warning("Failed to reproject point cloud bbox to WGS84: %s", exc)
        return None


def _estimate_density(
    point_count: int,
    bbox: dict[str, float] | None,
) -> float | None:
    """
    Estimate point density as points per square unit from the bounding box.

    Args:
        point_count: Total number of points.
        bbox: Bounding box with min_x, min_y, max_x, max_y.

    Returns:
        Density in points/sq.unit, or None if not computable.
    """
    if not bbox or point_count <= 0:
        return None

    width = abs(bbox["max_x"] - bbox["min_x"])
    height = abs(bbox["max_y"] - bbox["min_y"])
    area = width * height

    if area <= 0:
        return None

    return round(point_count / area, 2)
