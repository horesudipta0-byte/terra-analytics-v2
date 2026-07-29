# =============================================================================
# backend/services/raster_processing.py
# =============================================================================
# Raster spatial computing service using rasterio.
#
# Implements the core geospatial analysis operations for raster datasets:
#   1. Normalized Height Model (nDSM / CHM): z_DSM - z_DTM
#   2. CRS alignment and reprojection between raster pairs.
#   3. Output export to Cloud-Optimized GeoTIFF (COG).
#
# These operations read and write rasters in windowed chunks to maintain
# bounded memory usage, making them safe for multi-gigabyte inputs.
#
# Upstream:  Called by backend.tasks.processing_tasks via Celery workers.
# Downstream: Outputs land in settings.STORAGE_PROCESSED_DIR, referenced by
#             the Feature Extraction Agent and Export Agent.
# =============================================================================

import logging
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.transform import array_bounds
from rasterio.vrt import WarpedVRT
from rasterio.windows import Window

from backend.core.config import settings

logger = logging.getLogger(__name__)

# Default processing chunk size in pixels (rows at a time).
# 512 rows at a time balances memory pressure vs I/O overhead.
PROCESSING_BLOCK_ROWS = 512


def compute_normalized_height_model(
    dsm_path: str,
    dtm_path: str,
    output_dir: str | None = None,
    output_filename: str | None = None,
    nodata_value: float = -9999.0,
) -> dict[str, Any]:
    """
    Compute a Normalized Height Model (nDSM / CHM) by subtracting the
    Digital Terrain Model from the Digital Surface Model.

    Formula:  z_height = z_DSM - z_DTM

    The resulting raster represents absolute feature heights (buildings,
    canopy, infrastructure) independent of regional topographic elevation.
    Values near zero represent bare ground; positive values represent
    above-ground features.

    If the DSM and DTM have different CRS or pixel grids, the DTM is
    automatically reprojected and resampled to match the DSM's grid using
    bilinear interpolation via rasterio's WarpedVRT.

    Processing is done in row-wise blocks to keep memory usage bounded
    regardless of raster size.

    Args:
        dsm_path: Absolute path to the Digital Surface Model raster.
        dtm_path: Absolute path to the Digital Terrain Model raster.
        output_filename: Optional custom filename for the output. If None,
                         auto-generated from the DSM filename.
        nodata_value: Value to assign to pixels where either input has
                      nodata. Defaults to -9999.0.

    Returns:
        A dictionary containing:
            - output_path: Absolute path to the generated nDSM GeoTIFF.
            - crs_epsg: EPSG code of the output raster.
            - width: Pixel width of the output.
            - height: Pixel height of the output.
            - bounds: Geographic bounds (left, bottom, right, top).
            - stats: Dict with min_height, max_height, mean_height values.
            - pixel_size_x: Pixel resolution in X direction.
            - pixel_size_y: Pixel resolution in Y direction.

    Raises:
        FileNotFoundError: If DSM or DTM file does not exist.
        RuntimeError: If rasterio cannot process the inputs.
    """
    dsm_file = Path(dsm_path)
    dtm_file = Path(dtm_path)

    if not dsm_file.exists():
        raise FileNotFoundError(f"DSM raster not found: {dsm_path}")
    if not dtm_file.exists():
        raise FileNotFoundError(f"DTM raster not found: {dtm_path}")

    # ── Determine output path ────────────────────────────────────────────
    if output_filename is None:
        stem = dsm_file.stem.replace("DSM", "nDSM").replace("dsm", "ndsm")
        if "nDSM" not in stem and "ndsm" not in stem:
            stem = f"{stem}_nDSM"
        output_filename = f"{stem}.tif"

    _out_dir = Path(output_dir) if output_dir else settings.STORAGE_PROCESSED_DIR
    _out_dir.mkdir(parents=True, exist_ok=True)
    output_path = _out_dir / output_filename

    logger.info(
        "Computing nDSM: DSM=%s, DTM=%s -> %s",
        dsm_file.name,
        dtm_file.name,
        output_path.name,
    )

    # ── Open both rasters ────────────────────────────────────────────────
    with rasterio.open(dsm_path) as dsm_ds:
        dsm_profile = dsm_ds.profile.copy()
        dsm_crs = dsm_ds.crs
        dsm_transform = dsm_ds.transform
        dsm_width = dsm_ds.width
        dsm_height = dsm_ds.height
        dsm_nodata = dsm_ds.nodata
        dsm_bounds = dsm_ds.bounds

        logger.info(
            "DSM: %dx%d, CRS=%s, nodata=%s",
            dsm_width, dsm_height, dsm_crs, dsm_nodata,
        )

        # ── Open DTM, potentially warping to match DSM grid ──────────────
        dtm_ds_raw = rasterio.open(dtm_path)
        dtm_crs = dtm_ds_raw.crs
        dtm_nodata = dtm_ds_raw.nodata

        logger.info(
            "DTM: %dx%d, CRS=%s, nodata=%s",
            dtm_ds_raw.width, dtm_ds_raw.height, dtm_crs, dtm_nodata,
        )

        # Use WarpedVRT to align DTM to DSM grid (handles CRS mismatch,
        # resolution differences, and extent mismatches automatically).
        dtm_ds = WarpedVRT(
            dtm_ds_raw,
            crs=dsm_crs,
            transform=dsm_transform,
            width=dsm_width,
            height=dsm_height,
            resampling=Resampling.bilinear,
        )

        if dsm_crs != dtm_crs:
            logger.info(
                "DTM reprojected from %s to %s via WarpedVRT.",
                dtm_crs, dsm_crs,
            )

        # ── Prepare output profile ───────────────────────────────────────
        out_profile = dsm_profile.copy()
        out_profile.update(
            driver="GTiff",
            dtype="float32",
            count=1,
            nodata=nodata_value,
            compress="deflate",
            predictor=2,
            tiled=True,
            blockxsize=256,
            blockysize=256,
        )

        # ── Process in row blocks ────────────────────────────────────────
        stats_collector = _StatsCollector()

        with rasterio.open(str(output_path), "w", **out_profile) as out_ds:
            for row_offset in range(0, dsm_height, PROCESSING_BLOCK_ROWS):
                block_height = min(PROCESSING_BLOCK_ROWS, dsm_height - row_offset)
                window = Window(0, row_offset, dsm_width, block_height)

                # Read DSM and DTM blocks as float32.
                dsm_block = dsm_ds.read(1, window=window).astype(np.float32)
                dtm_block = dtm_ds.read(1, window=window).astype(np.float32)

                # Build nodata mask from both inputs.
                mask = np.zeros(dsm_block.shape, dtype=bool)
                if dsm_nodata is not None:
                    mask |= np.isclose(dsm_block, dsm_nodata)
                if dtm_nodata is not None:
                    mask |= np.isclose(dtm_block, dtm_nodata)
                mask |= np.isnan(dsm_block) | np.isnan(dtm_block)

                # Compute normalized height: z_DSM - z_DTM
                ndsm_block = dsm_block - dtm_block
                ndsm_block[mask] = nodata_value

                # Accumulate statistics on valid pixels.
                stats_collector.update(ndsm_block, mask)

                out_ds.write(ndsm_block, 1, window=window)

        # ── Close DTM resources ──────────────────────────────────────────
        dtm_ds.close()
        dtm_ds_raw.close()

    # ── Compile result ───────────────────────────────────────────────────
    stats = stats_collector.finalize()

    # Extract EPSG code.
    epsg = None
    try:
        epsg = dsm_crs.to_epsg()
    except Exception:
        pass

    result = {
        "output_path": str(output_path),
        "output_filename": output_filename,
        "crs_epsg": epsg,
        "crs_wkt": dsm_crs.to_wkt() if dsm_crs else None,
        "width": dsm_width,
        "height": dsm_height,
        "bounds": {
            "left": dsm_bounds.left,
            "bottom": dsm_bounds.bottom,
            "right": dsm_bounds.right,
            "top": dsm_bounds.top,
        },
        "pixel_size_x": abs(dsm_transform.a),
        "pixel_size_y": abs(dsm_transform.e),
        "stats": stats,
        "nodata_value": nodata_value,
    }

    logger.info(
        "nDSM computed: %s | %dx%d | Heights: min=%.2f, max=%.2f, mean=%.2f",
        output_filename,
        dsm_width,
        dsm_height,
        stats.get("min_height", 0),
        stats.get("max_height", 0),
        stats.get("mean_height", 0),
    )

    return result


class _StatsCollector:
    """
    Incremental statistics accumulator for block-wise raster processing.

    Tracks min, max, sum, and count of valid pixels across multiple blocks
    without requiring the entire raster in memory.
    """

    def __init__(self) -> None:
        self._min: float = float("inf")
        self._max: float = float("-inf")
        self._sum: float = 0.0
        self._count: int = 0

    def update(self, block: np.ndarray, nodata_mask: np.ndarray) -> None:
        """
        Update statistics with a new data block.

        Args:
            block: 2D array of computed values.
            nodata_mask: Boolean mask where True = nodata pixel.
        """
        valid = block[~nodata_mask]
        if valid.size == 0:
            return

        self._min = min(self._min, float(np.nanmin(valid)))
        self._max = max(self._max, float(np.nanmax(valid)))
        self._sum += float(np.nansum(valid))
        self._count += int(valid.size)

    def finalize(self) -> dict[str, float]:
        """
        Return final statistics as a dictionary.

        Returns:
            Dict with min_height, max_height, mean_height, valid_pixel_count.
        """
        if self._count == 0:
            return {
                "min_height": 0.0,
                "max_height": 0.0,
                "mean_height": 0.0,
                "valid_pixel_count": 0,
            }

        return {
            "min_height": round(self._min, 4),
            "max_height": round(self._max, 4),
            "mean_height": round(self._sum / self._count, 4),
            "valid_pixel_count": self._count,
        }
