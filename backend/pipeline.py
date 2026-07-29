"""
Survey map generation pipeline orchestrator.

Takes raw DSM, DTM, and optional LAS/LAZ + orthomosaic inputs and runs:
nDSM → contours → Gemini feature classification → DXF → PDF map sheet.

Runs in a background thread with progress updates polled by the API.
"""

import logging
import uuid
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from backend.core.config import settings

logger = logging.getLogger(__name__)


@dataclass
class JobStatus:
    """Tracks the state of a processing job."""
    job_id: str
    status: str = "queued"
    progress: int = 0
    current_step: str = ""
    steps_completed: list[str] = field(default_factory=list)
    outputs: dict[str, str] = field(default_factory=dict)
    error: str | None = None
    download_path: str | None = None
    config: dict[str, Any] = field(default_factory=dict)


# In-memory job store
_jobs: dict[str, JobStatus] = {}


def get_job(job_id: str) -> JobStatus | None:
    return _jobs.get(job_id)

def list_jobs() -> list[JobStatus]:
    return list(_jobs.values())

def create_job(
    dsm_path: str, dtm_path: str,
    las_path: str | None = None, ortho_path: str | None = None,
    config: dict[str, Any] | None = None,
) -> str:
    job_id = uuid.uuid4().hex[:12]
    _jobs[job_id] = JobStatus(
        job_id=job_id,
        config={
            "dsm_path": dsm_path, "dtm_path": dtm_path,
            "las_path": las_path, "ortho_path": ortho_path,
            **(config or {}),
        },
    )
    return job_id


def run_pipeline(job_id: str) -> None:
    """Execute the full survey map generation pipeline in a background thread."""
    job = _jobs.get(job_id)
    if not job:
        return

    job.status = "running"
    job.progress = 0

    dsm_path = job.config["dsm_path"]
    dtm_path = job.config["dtm_path"]
    las_path = job.config.get("las_path")
    ortho_path = job.config.get("ortho_path")

    job_dir = settings.STORAGE_DELIVERABLES_DIR / job_id
    job_dir.mkdir(parents=True, exist_ok=True)

    try:
        # ── Step 1: Compute nDSM (DSM - DTM) ────────────────────────────
        _update(job, 5, "Computing normalized height model (nDSM)...")
        from backend.services.raster_processing import compute_normalized_height_model
        ndsm_result = compute_normalized_height_model(
            dsm_path=dsm_path, dtm_path=dtm_path,
            output_dir=str(job_dir), output_filename="nDSM.tif",
        )
        ndsm_path = ndsm_result["output_path"]
        job.outputs["nDSM"] = ndsm_path
        job.steps_completed.append("nDSM computation")
        crs_epsg = ndsm_result.get("crs_epsg")

        # ── Step 2: Generate contours from DTM ───────────────────────────
        _update(job, 20, "Generating contour lines from DTM...")
        from backend.services.contour_generation import generate_contours
        contour_result = generate_contours(
            dtm_path=dtm_path, output_dir=str(job_dir),
            interval_minor=job.config.get("contour_minor", 1.0),
            interval_major=job.config.get("contour_major", 5.0),
        )
        job.steps_completed.append("Contour generation")
        if contour_result.get("crs_epsg"):
            crs_epsg = contour_result["crs_epsg"]

        # ── Step 3: Classify point cloud (if LAS/LAZ provided) ───────────
        if las_path and Path(las_path).exists():
            _update(job, 35, "Classifying point cloud (SMRF ground filter)...")
            from backend.services.pointcloud_processing import classify_ground_points
            classify_result = classify_ground_points(
                input_path=las_path, output_dir=str(job_dir),
                output_filename="classified.laz",
            )
            job.outputs["classified_pointcloud"] = classify_result["output_path"]
            job.steps_completed.append("Point cloud classification")
        else:
            _update(job, 35, "Skipping point cloud (no LAS/LAZ provided)...")

        # ── Step 4: Vision-based feature extraction from orthomosaic ────────
        feature_sets = []
        if ortho_path and Path(ortho_path).exists():
            _update(job, 45, "Extracting features with vision model...")
            from backend.services.gemini_classifier import extract_features_with_vision
            try:
                feature_sets = extract_features_with_vision(
                    ortho_path=ortho_path,
                    ndsm_path=ndsm_path,
                    output_dir=str(job_dir),
                    progress_callback=lambda msg: _update(job, job.progress, msg),
                )
                job.steps_completed.append("Vision feature extraction")
            except Exception as vision_err:
                logger.warning("Vision extraction failed: %s. Using height fallback.", vision_err)
                from backend.services.gemini_classifier import fallback_height_extraction
                feature_sets = fallback_height_extraction(ndsm_path)
                job.steps_completed.append("Feature extraction (height fallback)")
        else:
            # No ortho — height-only extraction from nDSM
            _update(job, 45, "Extracting features from height model...")
            from backend.services.gemini_classifier import fallback_height_extraction
            feature_sets = fallback_height_extraction(ndsm_path)
            job.steps_completed.append("Feature extraction")

        # ── Step 5: Generate CAD drawing (DXF) ───────────────────────────
        _update(job, 70, "Generating CAD drawing (DXF)...")
        from backend.services.vector_export import generate_cad_drawing
        cad_result = generate_cad_drawing(
            feature_sets=feature_sets,
            output_dir=str(job_dir),
            output_filename="survey_export.dxf",
            contours=contour_result,
        )
        job.outputs["cad_drawing"] = cad_result["output_path"]
        job.steps_completed.append("CAD export")

        # ── Step 6: Compose survey map sheet (PDF) ───────────────────────
        _update(job, 82, "Composing professional survey map sheet...")
        from backend.services.map_composer import compose_survey_map
        import rasterio as _rio
        with _rio.open(dtm_path) as _ds:
            _b = _ds.bounds
            boundary = [
                (_b.left, _b.bottom), (_b.right, _b.bottom),
                (_b.right, _b.top), (_b.left, _b.top),
            ]

        map_result = compose_survey_map(
            output_path=str(job_dir / "survey_map.pdf"),
            dtm_path=dtm_path,
            ortho_path=ortho_path,
            contours=contour_result,
            features=feature_sets,
            boundary_coords=boundary,
            project_name=job.config.get("project_name", "SURFACE AND CONTOUR MAP"),
            client_name=job.config.get("client_name", ""),
            location_info=job.config.get("location_info"),
            survey_info=job.config.get("survey_info"),
            crs_epsg=crs_epsg,
        )
        job.outputs["survey_map"] = map_result["output_path"]
        job.steps_completed.append("Map composition")

        # ── Step 7: Package everything into a ZIP ────────────────────────
        _update(job, 95, "Packaging deliverables...")
        zip_path = job_dir / f"deliverables_{job_id}.zip"
        with zipfile.ZipFile(str(zip_path), "w", zipfile.ZIP_DEFLATED) as zf:
            for label, fpath in job.outputs.items():
                if Path(fpath).exists():
                    zf.write(fpath, Path(fpath).name)

        job.download_path = str(zip_path)
        job.steps_completed.append("Packaging")

        _update(job, 100, "Pipeline complete!")
        job.status = "completed"
        logger.info("Pipeline %s completed successfully.", job_id)

    except Exception as exc:
        logger.error("Pipeline %s failed: %s", job_id, exc, exc_info=True)
        job.status = "failed"
        job.error = str(exc)
        job.current_step = f"Failed: {exc}"


def _update(job: JobStatus, progress: int, step: str):
    job.progress = progress
    job.current_step = step
    logger.info("[%s] %d%% — %s", job.job_id, progress, step)
