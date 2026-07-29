# =============================================================================
# backend/services/raster_metadata.py
# =============================================================================
# GDAL-based raster metadata extraction service.
#
# Wraps the GDAL Python bindings to extract spatial metadata from raster
# datasets (.tif, .tiff, .ecw, .geotiff). Extracts CRS information,
# bounding box extents, pixel dimensions, band statistics, and driver info.
#
# This module is designed to run inside Celery workers (synchronous context).
# It NEVER loads pixel data into memory — only header/metadata reads.
#
# Upstream:  Called by backend.tasks.metadata_tasks.scan_raster_metadata_task
# Downstream: Results are persisted to PostGIS via backend.models.dataset
# =============================================================================

import logging
from pathlib import Path
from typing import Any

from osgeo import gdal, osr

# Configure GDAL to raise Python exceptions instead of writing to stderr.
gdal.UseExceptions()

logger = logging.getLogger(__name__)


def extract_raster_metadata(file_path: str) -> dict[str, Any]:
    """
    Extract comprehensive spatial metadata from a raster dataset using GDAL.

    Opens the raster in read-only mode and extracts all spatial properties
    without loading pixel data into memory. This makes it safe to run against
    multi-gigabyte rasters.

    Args:
        file_path: Absolute path to the raster file on disk.

    Returns:
        A dictionary containing:
            - file_format: GDAL driver long name (e.g., 'GeoTIFF').
            - driver_short_name: GDAL driver short name (e.g., 'GTiff').
            - raster_width: Pixel width of the dataset.
            - raster_height: Pixel height of the dataset.
            - band_count: Number of spectral/data bands.
            - pixel_size_x: Pixel resolution in the X direction.
            - pixel_size_y: Pixel resolution in the Y direction (typically negative).
            - crs_epsg: EPSG code if identifiable, else None.
            - crs_wkt: Full WKT string of the CRS.
            - crs_proj4: PROJ4 string of the CRS.
            - bbox: Dict with min_x, min_y, max_x, max_y extents.
            - bbox_wgs84: Bounding box reprojected to EPSG:4326 (for PostGIS storage).
            - band_info: List of per-band metadata dicts (dtype, nodata, min, max).
            - extra: Additional driver-specific metadata.

    Raises:
        FileNotFoundError: If the file does not exist at the given path.
        RuntimeError: If GDAL cannot open the file or extract metadata.
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Raster file not found: {file_path}")

    logger.info("Extracting raster metadata: %s", file_path)

    ds: gdal.Dataset = gdal.Open(str(path), gdal.GA_ReadOnly)
    if ds is None:
        raise RuntimeError(f"GDAL failed to open raster: {file_path}")

    try:
        result = _extract_from_dataset(ds, file_path)
    finally:
        # Explicitly close the dataset to release file handles.
        ds = None

    logger.info(
        "Raster metadata extracted: %s | CRS=EPSG:%s | Size=%dx%d | Bands=%d",
        path.name,
        result.get("crs_epsg"),
        result.get("raster_width", 0),
        result.get("raster_height", 0),
        result.get("band_count", 0),
    )

    return result


def _extract_from_dataset(ds: gdal.Dataset, file_path: str) -> dict[str, Any]:
    """
    Internal helper: extract all metadata fields from an open GDAL dataset.

    Args:
        ds: An open GDAL Dataset in read-only mode.
        file_path: Original file path (for logging context).

    Returns:
        Complete metadata dictionary.
    """
    driver = ds.GetDriver()
    geotransform = ds.GetGeoTransform()

    # ── Dimensions & Resolution ──────────────────────────────────────────
    width = ds.RasterXSize
    height = ds.RasterYSize
    band_count = ds.RasterCount
    pixel_size_x = geotransform[1]
    pixel_size_y = geotransform[5]  # Typically negative (north-up convention).

    # ── CRS Extraction ───────────────────────────────────────────────────
    projection_wkt = ds.GetProjection()
    srs = osr.SpatialReference()
    srs.ImportFromWkt(projection_wkt)

    # Attempt to identify EPSG code.
    srs.AutoIdentifyEPSG()
    epsg_code = srs.GetAuthorityCode(None)
    crs_epsg = int(epsg_code) if epsg_code else None
    crs_wkt = srs.ExportToWkt()
    crs_proj4 = srs.ExportToProj4().strip()

    # ── Bounding Box (native CRS) ───────────────────────────────────────
    origin_x = geotransform[0]
    origin_y = geotransform[3]
    min_x = origin_x
    max_x = origin_x + (width * pixel_size_x)
    # pixel_size_y is negative, so origin_y is the northern edge.
    max_y = origin_y
    min_y = origin_y + (height * pixel_size_y)

    bbox_native = {
        "min_x": min_x,
        "min_y": min_y,
        "max_x": max_x,
        "max_y": max_y,
    }

    # ── Reproject Bounding Box to WGS84 (EPSG:4326) ─────────────────────
    bbox_wgs84 = _reproject_bbox_to_wgs84(srs, bbox_native)

    # ── Per-Band Metadata ────────────────────────────────────────────────
    band_info = []
    for i in range(1, band_count + 1):
        band: gdal.Band = ds.GetRasterBand(i)
        nodata = band.GetNoDataValue()
        dtype_name = gdal.GetDataTypeName(band.DataType)

        # ComputeRasterMinMax is fast — it reads from the file header
        # or samples minimally if stats aren't pre-computed.
        try:
            stats = band.ComputeRasterMinMax(approx_ok=True)
            band_min, band_max = stats[0], stats[1]
        except Exception:
            band_min, band_max = None, None

        band_info.append({
            "band_index": i,
            "data_type": dtype_name,
            "nodata_value": nodata,
            "min_value": band_min,
            "max_value": band_max,
            "color_interp": gdal.GetColorInterpretationName(band.GetColorInterpretation()),
        })

    # ── Extra Driver Metadata ────────────────────────────────────────────
    extra = {}
    md = ds.GetMetadata()
    if md:
        extra["gdal_metadata"] = dict(md)

    return {
        "file_format": driver.LongName if driver else "Unknown",
        "driver_short_name": driver.ShortName if driver else "Unknown",
        "raster_width": width,
        "raster_height": height,
        "band_count": band_count,
        "pixel_size_x": pixel_size_x,
        "pixel_size_y": abs(pixel_size_y),
        "crs_epsg": crs_epsg,
        "crs_wkt": crs_wkt,
        "crs_proj4": crs_proj4,
        "bbox": bbox_native,
        "bbox_wgs84": bbox_wgs84,
        "band_info": band_info,
        "extra": extra,
    }


def _reproject_bbox_to_wgs84(
    source_srs: osr.SpatialReference,
    bbox: dict[str, float],
) -> dict[str, float] | None:
    """
    Reproject a bounding box from the source CRS to WGS84 (EPSG:4326).

    This is needed because the PostGIS `bbox_geom` column stores geometries
    in EPSG:4326 for uniform spatial indexing across datasets with different
    native projections.

    Args:
        source_srs: The source spatial reference system.
        bbox: Dict with min_x, min_y, max_x, max_y in the source CRS.

    Returns:
        Dict with reprojected min_x, min_y, max_x, max_y in WGS84,
        or None if reprojection fails.
    """
    try:
        target_srs = osr.SpatialReference()
        target_srs.ImportFromEPSG(4326)
        # Ensure consistent axis order (lon, lat) regardless of GDAL version.
        target_srs.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
        source_srs.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)

        transform = osr.CoordinateTransformation(source_srs, target_srs)

        # Transform all four corners for accuracy with projected CRSes.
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
        logger.warning("Failed to reproject bbox to WGS84: %s", exc)
        return None
