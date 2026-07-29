"""
Terra Analytics V2 — FastAPI Application.

Simple upload → process → download pipeline.
No agents, no database, no task queue.
"""

import logging
import shutil
import threading
from pathlib import Path

from fastapi import FastAPI, File, UploadFile, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from backend.core.config import settings
from backend.pipeline import create_job, get_job, list_jobs, run_pipeline, JobStatus

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(message)s")
logger = logging.getLogger(__name__)

# ── Ensure storage directories exist ─────────────────────────────────────
for d in [settings.STORAGE_RAW_DIR, settings.STORAGE_PROCESSED_DIR,
          settings.STORAGE_DELIVERABLES_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# ── FastAPI app ──────────────────────────────────────────────────────────
app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    description="Upload DSM/DTM/LAS → Generate professional survey map sheets",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Request / Response Models ────────────────────────────────────────────

class ProcessRequest(BaseModel):
    dsm_filename: str
    dtm_filename: str
    las_filename: str | None = None
    ortho_filename: str | None = None
    # Map metadata
    project_name: str = "SURFACE AND CONTOUR MAP"
    client_name: str = ""
    location_info: dict[str, str] | None = None
    survey_info: dict[str, str] | None = None
    # Processing params
    contour_minor: float = 1.0
    contour_major: float = 5.0
    building_threshold: float = 2.5
    canopy_threshold: float = 1.0
    min_area: float = 10.0


class FileInfo(BaseModel):
    name: str
    size_bytes: int
    extension: str


class JobResponse(BaseModel):
    job_id: str
    status: str
    progress: int
    current_step: str
    steps_completed: list[str]
    error: str | None = None
    download_ready: bool = False


# ── Upload endpoint ──────────────────────────────────────────────────────

@app.post("/api/v1/upload")
async def upload_file(file: UploadFile = File(...)):
    """Upload a geospatial file (DSM, DTM, LAS, LAZ, orthomosaic TIF)."""
    if not file.filename:
        raise HTTPException(400, "No filename provided.")

    ext = Path(file.filename).suffix.lower()
    if ext not in settings.ALLOWED_EXTENSIONS:
        raise HTTPException(
            400,
            f"Unsupported format '{ext}'. Allowed: {', '.join(settings.ALLOWED_EXTENSIONS)}"
        )

    dest = settings.STORAGE_RAW_DIR / file.filename
    logger.info("Uploading: %s", file.filename)

    with open(dest, "wb") as f:
        while chunk := await file.read(4 * 1024 * 1024):  # 4MB chunks
            f.write(chunk)

    size = dest.stat().st_size
    logger.info("Upload complete: %s (%.1f MB)", file.filename, size / 1e6)

    return {
        "filename": file.filename,
        "size_bytes": size,
        "status": "uploaded",
        "message": f"File '{file.filename}' uploaded successfully.",
    }


# ── List uploaded files ──────────────────────────────────────────────────

@app.get("/api/v1/files")
async def list_files():
    """List all uploaded files in the raw storage directory."""
    files = []
    for p in sorted(settings.STORAGE_RAW_DIR.iterdir()):
        if p.is_file():
            files.append({
                "name": p.name,
                "size_bytes": p.stat().st_size,
                "extension": p.suffix.lower(),
            })
    return {"files": files, "total": len(files)}


# ── Delete a file ────────────────────────────────────────────────────────

@app.delete("/api/v1/files/{filename}")
async def delete_file(filename: str):
    """Delete an uploaded file."""
    filepath = settings.STORAGE_RAW_DIR / filename
    if not filepath.exists():
        raise HTTPException(404, f"File '{filename}' not found.")
    filepath.unlink()
    return {"status": "deleted", "filename": filename}


# ── Start processing pipeline ────────────────────────────────────────────

@app.post("/api/v1/process")
async def start_processing(req: ProcessRequest):
    """Start the survey map generation pipeline."""

    # Validate that required files exist
    dsm_path = settings.STORAGE_RAW_DIR / req.dsm_filename
    dtm_path = settings.STORAGE_RAW_DIR / req.dtm_filename

    if not dsm_path.exists():
        raise HTTPException(404, f"DSM file not found: {req.dsm_filename}")
    if not dtm_path.exists():
        raise HTTPException(404, f"DTM file not found: {req.dtm_filename}")

    las_path = None
    if req.las_filename:
        las_path = str(settings.STORAGE_RAW_DIR / req.las_filename)
        if not Path(las_path).exists():
            raise HTTPException(404, f"LAS file not found: {req.las_filename}")

    ortho_path = None
    if req.ortho_filename:
        ortho_path = str(settings.STORAGE_RAW_DIR / req.ortho_filename)
        if not Path(ortho_path).exists():
            raise HTTPException(404, f"Ortho file not found: {req.ortho_filename}")

    # Create job
    job_id = create_job(
        dsm_path=str(dsm_path),
        dtm_path=str(dtm_path),
        las_path=las_path,
        ortho_path=ortho_path,
        config={
            "project_name": req.project_name,
            "client_name": req.client_name,
            "location_info": req.location_info,
            "survey_info": req.survey_info,
            "contour_minor": req.contour_minor,
            "contour_major": req.contour_major,
            "building_threshold": req.building_threshold,
            "canopy_threshold": req.canopy_threshold,
            "min_area": req.min_area,
        },
    )

    # Run pipeline in background thread
    thread = threading.Thread(target=run_pipeline, args=(job_id,), daemon=True)
    thread.start()

    return {"job_id": job_id, "status": "queued", "message": "Pipeline started."}


# ── Poll job status ──────────────────────────────────────────────────────

@app.get("/api/v1/jobs/{job_id}")
async def get_job_status(job_id: str):
    """Get the status and progress of a processing job."""
    job = get_job(job_id)
    if not job:
        raise HTTPException(404, f"Job '{job_id}' not found.")

    return {
        "job_id": job.job_id,
        "status": job.status,
        "progress": job.progress,
        "current_step": job.current_step,
        "steps_completed": job.steps_completed,
        "error": job.error,
        "download_ready": job.download_path is not None and Path(job.download_path).exists(),
        "outputs": {k: Path(v).name for k, v in job.outputs.items()},
    }


# ── List all jobs ────────────────────────────────────────────────────────

@app.get("/api/v1/jobs")
async def get_all_jobs():
    """List all processing jobs."""
    jobs = list_jobs()
    return {
        "jobs": [
            {
                "job_id": j.job_id,
                "status": j.status,
                "progress": j.progress,
                "current_step": j.current_step,
                "download_ready": j.download_path is not None,
            }
            for j in jobs
        ],
        "total": len(jobs),
    }


# ── Download results ─────────────────────────────────────────────────────

@app.get("/api/v1/jobs/{job_id}/download")
async def download_results(job_id: str):
    """Download the results ZIP for a completed job."""
    job = get_job(job_id)
    if not job:
        raise HTTPException(404, f"Job '{job_id}' not found.")
    if job.status != "completed":
        raise HTTPException(400, f"Job is not completed (status: {job.status}).")
    if not job.download_path or not Path(job.download_path).exists():
        raise HTTPException(404, "Download file not found.")

    return FileResponse(
        path=job.download_path,
        filename=Path(job.download_path).name,
        media_type="application/zip",
    )


# ── Download individual output ───────────────────────────────────────────

@app.get("/api/v1/jobs/{job_id}/output/{label}")
async def download_output(job_id: str, label: str):
    """Download a specific output file (e.g., survey_map, cad_drawing, nDSM)."""
    job = get_job(job_id)
    if not job:
        raise HTTPException(404, f"Job '{job_id}' not found.")
    if label not in job.outputs:
        raise HTTPException(404, f"Output '{label}' not found. Available: {list(job.outputs.keys())}")

    fpath = Path(job.outputs[label])
    if not fpath.exists():
        raise HTTPException(404, f"Output file not found on disk.")

    return FileResponse(path=str(fpath), filename=fpath.name)


# ── Health check ─────────────────────────────────────────────────────────

@app.get("/api/v1/health")
async def health_check():
    return {
        "status": "healthy",
        "app": settings.APP_NAME,
        "version": settings.APP_VERSION,
    }
