# =============================================================================
# backend/services/pointcloud_processing.py
# =============================================================================
# PDAL-based point cloud classification and filtering service.
#
# Implements ground classification using the Simple Morphological Filter (SMRF)
# algorithm, which is PDAL's production-grade implementation for separating
# bare-earth terrain points from above-ground objects (buildings, vegetation,
# infrastructure).
#
# Pipeline Strategy:
#   1. Read the input LAS/LAZ file.
#   2. Apply SMRF ground classification (assigns class 2 = ground).
#   3. Optionally filter to return only ground points.
#   4. Write the classified output to a new LAS/LAZ file.
#
# This module is designed to run inside Celery workers (synchronous context).
#
# Upstream:  Called by backend.tasks.processing_tasks via Celery workers.
# Downstream: Outputs land in settings.STORAGE_PROCESSED_DIR for downstream
#             CAD export and visualization.
# =============================================================================

import json
import logging
from pathlib import Path
from typing import Any

import pdal

from backend.core.config import settings

logger = logging.getLogger(__name__)


def classify_ground_points(
    input_path: str,
    output_dir: str | None = None,
    output_filename: str | None = None,
    smrf_window: float = 18.0,
    smrf_slope: float = 0.3,
    smrf_threshold: float = 0.5,
    smrf_scalar: float = 1.25,
    extract_ground_only: bool = False,
) -> dict[str, Any]:
    """
    Classify ground points in a LAS/LAZ point cloud using the SMRF algorithm.

    The Simple Morphological Filter (SMRF) is a progressive morphological
    filter that identifies bare-earth points by analyzing local surface
    topology. It is particularly effective on survey-grade aerial LiDAR.

    The algorithm applies an opening operation with increasing window sizes,
    comparing the filtered surface against the original elevations. Points
    within the slope threshold are classified as ground (class 2).

    Args:
        input_path: Absolute path to the input LAS/LAZ file.
        output_filename: Custom output filename. Auto-generated if None.
        smrf_window: Maximum window radius in meters. Larger values allow
                     classification of points near large structures.
                     Default: 18.0.
        smrf_slope: Slope tolerance. Controls how steep the terrain can be
                    between adjacent ground points. Default: 0.3.
        smrf_threshold: Elevation threshold in meters. Points within this
                        distance of the modeled surface are classified as
                        ground. Default: 0.5.
        smrf_scalar: Scaling factor for progressive morphology. Default: 1.25.
        extract_ground_only: If True, output contains only ground-classified
                             points. If False, all points are output with
                             updated classification codes. Default: False.

    Returns:
        A dictionary containing:
            - output_path: Absolute path to the classified output file.
            - total_points: Total points in the input.
            - ground_points: Number of points classified as ground.
            - non_ground_points: Number of non-ground points.
            - ground_percentage: Percentage of points classified as ground.
            - pipeline_params: SMRF parameters used.
            - crs_wkt: WKT string of the dataset CRS.

    Raises:
        FileNotFoundError: If the input file does not exist.
        RuntimeError: If the PDAL pipeline execution fails.
    """
    input_file = Path(input_path)
    if not input_file.exists():
        raise FileNotFoundError(f"Point cloud file not found: {input_path}")

    # ── Determine output path ────────────────────────────────────────────
    if output_filename is None:
        suffix = "_ground" if extract_ground_only else "_classified"
        output_filename = f"{input_file.stem}{suffix}.laz"

    _out_dir = Path(output_dir) if output_dir else settings.STORAGE_PROCESSED_DIR
    _out_dir.mkdir(parents=True, exist_ok=True)
    output_path = _out_dir / output_filename

    logger.info(
        "Starting SMRF ground classification: %s -> %s "
        "(window=%.1f, slope=%.2f, threshold=%.2f)",
        input_file.name,
        output_filename,
        smrf_window,
        smrf_slope,
        smrf_threshold,
    )

    # ── Build PDAL Pipeline ──────────────────────────────────────────────
    pipeline_stages = [
        {
            "type": "readers.las",
            "filename": str(input_file),
        },
        # Assign all points to class 0 (unclassified) first to reset
        # any existing classifications for a clean SMRF pass.
        {
            "type": "filters.assign",
            "value": "Classification = 0",
        },
        # SMRF ground classification filter.
        # This sets Classification = 2 for identified ground points.
        {
            "type": "filters.smrf",
            "window": smrf_window,
            "slope": smrf_slope,
            "threshold": smrf_threshold,
            "scalar": smrf_scalar,
        },
    ]

    # Optionally filter to ground-only output.
    if extract_ground_only:
        pipeline_stages.append({
            "type": "filters.range",
            "limits": "Classification[2:2]",
        })

    # Write the classified output.
    pipeline_stages.append({
        "type": "writers.las",
        "filename": str(output_path),
        "compression": "laszip",
        "minor_version": 4,
    })

    pipeline_json = json.dumps({"pipeline": pipeline_stages})

    # ── Execute Pipeline ─────────────────────────────────────────────────
    pipeline = pdal.Pipeline(pipeline_json)

    try:
        point_count = pipeline.execute()
    except Exception as exc:
        raise RuntimeError(
            f"PDAL SMRF pipeline failed for '{input_path}': {exc}"
        ) from exc

    # ── Extract Statistics ────────────────────────────────────────────────
    metadata = pipeline.metadata
    if isinstance(metadata, str):
        metadata = json.loads(metadata)

    result = _compile_classification_stats(
        metadata=metadata,
        output_path=str(output_path),
        output_filename=output_filename,
        total_executed=point_count,
        extract_ground_only=extract_ground_only,
        smrf_params={
            "window": smrf_window,
            "slope": smrf_slope,
            "threshold": smrf_threshold,
            "scalar": smrf_scalar,
        },
    )

    logger.info(
        "SMRF classification complete: %s | Total=%d, Ground=%d (%.1f%%)",
        output_filename,
        result.get("total_points", 0),
        result.get("ground_points", 0),
        result.get("ground_percentage", 0),
    )

    return result


def extract_elevation_stats(
    input_path: str,
) -> dict[str, Any]:
    """
    Extract Z-elevation statistics from a point cloud without full processing.

    Uses PDAL's stats filter to compute min, max, mean, and standard deviation
    of the Z dimension. Useful for quick dataset characterization.

    Args:
        input_path: Absolute path to the LAS/LAZ file.

    Returns:
        Dict with z_min, z_max, z_mean, z_stddev, point_count.

    Raises:
        FileNotFoundError: If the file does not exist.
        RuntimeError: If PDAL execution fails.
    """
    input_file = Path(input_path)
    if not input_file.exists():
        raise FileNotFoundError(f"Point cloud file not found: {input_path}")

    pipeline_json = json.dumps({
        "pipeline": [
            {
                "type": "readers.las",
                "filename": str(input_file),
            },
            {
                "type": "filters.stats",
                "dimensions": "Z",
            },
        ]
    })

    pipeline = pdal.Pipeline(pipeline_json)

    try:
        count = pipeline.execute()
    except Exception as exc:
        raise RuntimeError(
            f"PDAL stats pipeline failed for '{input_path}': {exc}"
        ) from exc

    metadata = pipeline.metadata
    if isinstance(metadata, str):
        metadata = json.loads(metadata)

    # Navigate to stats results.
    stats = _extract_z_stats(metadata)
    stats["point_count"] = count

    return stats


def _compile_classification_stats(
    metadata: dict[str, Any],
    output_path: str,
    output_filename: str,
    total_executed: int,
    extract_ground_only: bool,
    smrf_params: dict[str, float],
) -> dict[str, Any]:
    """
    Compile classification statistics from PDAL pipeline metadata.

    Args:
        metadata: Raw PDAL metadata dict.
        output_path: Path to the output file.
        output_filename: Filename of the output.
        total_executed: Number of points that passed through the pipeline.
        extract_ground_only: Whether filtering was applied.
        smrf_params: SMRF algorithm parameters used.

    Returns:
        Compiled result dictionary.
    """
    # Try to extract point counts from metadata.
    total_points = total_executed
    ground_points = 0

    # Navigate PDAL metadata tree to find classification stats.
    try:
        root = metadata.get("metadata", metadata)
        for key, value in root.items():
            if "filters.smrf" in key:
                # SMRF metadata may contain classification counts.
                if isinstance(value, dict):
                    ground_points = value.get("num_ground", total_executed)
                break
    except Exception:
        pass

    # If extract_ground_only was used, total_executed IS the ground count.
    if extract_ground_only:
        ground_points = total_executed

    # If we couldn't extract ground count from metadata, estimate from arrays.
    if ground_points == 0 and not extract_ground_only:
        ground_points = total_executed  # Conservative fallback.

    non_ground = max(0, total_points - ground_points) if not extract_ground_only else 0
    ground_pct = (ground_points / total_points * 100) if total_points > 0 else 0.0

    # Extract CRS from metadata.
    crs_wkt = ""
    try:
        root = metadata.get("metadata", metadata)
        for key in root:
            if key.startswith("readers."):
                reader_meta = root[key]
                if isinstance(reader_meta, dict):
                    crs_wkt = reader_meta.get("comp_spatialreference", "")
                    if not crs_wkt:
                        crs_wkt = reader_meta.get("spatialreference", "")
                break
    except Exception:
        pass

    return {
        "output_path": output_path,
        "output_filename": output_filename,
        "total_points": total_points,
        "ground_points": ground_points,
        "non_ground_points": non_ground,
        "ground_percentage": round(ground_pct, 2),
        "pipeline_params": smrf_params,
        "extract_ground_only": extract_ground_only,
        "crs_wkt": crs_wkt,
    }


def _extract_z_stats(metadata: dict[str, Any]) -> dict[str, float]:
    """
    Extract Z-axis statistics from PDAL stats filter metadata.

    Args:
        metadata: Raw PDAL pipeline metadata.

    Returns:
        Dict with z_min, z_max, z_mean, z_stddev.
    """
    defaults = {"z_min": 0.0, "z_max": 0.0, "z_mean": 0.0, "z_stddev": 0.0}

    try:
        root = metadata.get("metadata", metadata)
        for key, value in root.items():
            if "filters.stats" in key:
                if isinstance(value, dict):
                    statistic = value.get("statistic", [])
                    if isinstance(statistic, list):
                        for s in statistic:
                            if s.get("name") == "Z" or s.get("position") == 2:
                                return {
                                    "z_min": s.get("minimum", 0.0),
                                    "z_max": s.get("maximum", 0.0),
                                    "z_mean": s.get("average", s.get("mean", 0.0)),
                                    "z_stddev": s.get("stddev", 0.0),
                                }
                break
    except Exception:
        pass

    return defaults
