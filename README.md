# 🌍 Terra Analytics V2 Platform

> **Automated Geospatial Feature Extraction & Cartographic Survey Map Generation Platform**

[![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688.svg?style=flat&logo=fastapi)](https://fastapi.tiangolo.com/)
[![React](https://img.shields.io/badge/React-19.1-61DAFB.svg?style=flat&logo=react)](https://react.dev/)
[![TypeScript](https://img.shields.io/badge/TypeScript-5.8-3178C6.svg?style=flat&logo=typescript)](https://www.typescriptlang.org/)
[![Python](https://img.shields.io/badge/Python-3.11+-3776AB.svg?style=flat&logo=python)](https://www.python.org/)
[![Vite](https://img.shields.io/badge/Vite-7.0-646CFF.svg?style=flat&logo=vite)](https://vitejs.dev/)
[![GDAL](https://img.shields.io/badge/GDAL%2FPDAL-Geospatial-green.svg)](https://gdal.org/)
[![License](https://img.shields.io/badge/License-Proprietary-red.svg)]()

---

## 📌 Executive Summary

**Terra Analytics V2** is an end-to-end automated geospatial processing platform designed for UAV drone mapping, photogrammetry, and LiDAR survey workflows. It ingests high-resolution Digital Surface Models (DSM), Digital Terrain Models (DTM), Orthomosaics (`.tif`/`.ecw`), and 3D Point Clouds (`.las`/`.laz`), executing automated surface normalization, ground point filtering, feature extraction, CAD drawing export (`.dxf`), and cartographic PDF survey map composition.

By eliminating tedious manual desktop GIS software operations (in QGIS, ArcGIS Pro, and AutoCAD), Terra Analytics V2 reduces survey deliverable turnaround times from days to minutes.

---

## 📐 System Architecture & Pipeline Workflow

```
                   ┌────────────────────────────────────────┐
                   │          React 19 Frontend             │
                   │      (Vite + TypeScript Client)        │
                   └───────────────────┬────────────────────┘
                                       │ REST / HTTP Streaming
                                       ▼
                   ┌────────────────────────────────────────┐
                   │            FastAPI Backend             │
                   │    (Async Processing Pipeline)         │
                   └───────┬────────────────────────┬───────┘
                           │                        │
        ┌──────────────────┴──────────┐   ┌─────────┴────────────────────┐
        ▼                             ▼   ▼                              ▼
 ┌───────────────┐           ┌───────────────────┐             ┌───────────────────┐
 │ GDAL / PDAL   │           │ Vision / AI Engine│             │ Map & CAD Engine  │
 │ Raster & LiDAR│           │ (Gemini / Ollama) │             │ (Matplotlib/ezdxf)│
 └───────┬───────┘           └─────────┬─────────┘             └─────────┬─────────┘
         │                             │                                 │
         └─────────────────────────────┼─────────────────────────────────┘
                                       │
                                       ▼
                   ┌────────────────────────────────────────┐
                   │         Deliverable Packages           │
                   │ (nDSM TIF, DXF CAD, Map PDF, ZIP)      │
                   └────────────────────────────────────────┘
```

### End-to-End Processing Steps

1. **Zero-Memory File Ingestion**: Streams multi-gigabyte files (`.tif`, `.las`, `.laz`, `.ecw`) in 4MB chunks directly to local storage.
2. **nDSM Computation**: Calculates Normalized Digital Surface Models via elevation subtraction:
   $$\text{nDSM} = \text{DSM} - \text{DTM}$$
3. **Contour Line Generation**: Computes index (major) and intermediate (minor) elevation contour vectors using GDAL/rasterio routines.
4. **LiDAR Ground Point Classification**: Filters raw point cloud tiles using PDAL's Simple Morphological Filter (SMRF) algorithm.
5. **AI Vision & Feature Extraction**: Extracts building footprints, canopy boundaries, and infrastructure features using vision language models (Gemini API or local Ollama LLMs) with height-threshold fallback.
6. **CAD Drawing Export**: Programmatically generates multi-layered AutoCAD `.dxf` vector drawings with exact spatial coordinates and elevation height labels via `ezdxf`.
7. **Cartographic Map Composition**: Assembles high-resolution print-ready A1/A0 survey PDF sheets complete with title block, UTM coordinate grid, scale bar, north arrow, elevation legend, and metadata.
8. **Automated Deliverables Packaging**: Bundles all outputs into a single downloadable `.zip` file.

---

## 🚀 Key Features

* ⚡ **High-Performance Ingestion**: Stream uploads up to multi-gigabyte scale without memory saturation.
* 🗺️ **Normalized Height Models**: Automatic raster alignment, CRS verification, and nDSM grid extraction.
* 🏔️ **Dynamic Contouring**: Configurable major (e.g., 5.0m) and minor (e.g., 1.0m) contour intervals.
* ☁️ **LiDAR SMRF Classification**: Classifies unclassified `.las`/`.laz` point clouds into bare ground vs non-ground.
* 🤖 **AI Feature Extraction**: Vision model analysis for automated building footprint and tree canopy detection.
* 📐 **Native CAD Integration**: Generates clean, layered `.dxf` files compatible with AutoCAD, Civil 3D, and MicroStation.
* 📄 **Professional Survey Maps**: Automated cartographic PDF composition with UTM grid overlay and survey metadata.
* 🔄 **Async Job Queue**: Multi-threaded execution pipeline with real-time job status and progress tracking.

---

## 📂 Project Directory Structure

```
Terra_analytics_v2/
├── backend/                        # FastAPI Python Backend
│   ├── core/
│   │   └── config.py               # Application settings & environment configuration
│   ├── services/                   # Core spatial & AI processing engines
│   │   ├── contour_generation.py   # GDAL contour vectorization service
│   │   ├── gemini_classifier.py    # AI vision feature extraction engine
│   │   ├── map_composer.py         # Matplotlib cartographic PDF survey sheet builder
│   │   ├── pointcloud_metadata.py  # LAS/LAZ header parsing & bounds extraction
│   │   ├── pointcloud_processing.py# PDAL SMRF ground filtering pipeline
│   │   ├── raster_metadata.py      # GeoTIFF CRS, extents & band reader
│   │   ├── raster_processing.py    # nDSM raster grid computation service
│   │   └── vector_export.py        # ezdxf CAD export engine
│   ├── main.py                     # FastAPI REST API endpoints
│   ├── pipeline.py                 # Asynchronous pipeline orchestrator
│   └── reset_db.py                 # Storage cleanup helper script
├── frontend/                       # React 19 + TypeScript + Vite Client
│   ├── src/                        # Component views, UI controls & API clients
│   ├── index.html                  # Main application HTML entry point
│   ├── package.json                # Frontend package dependencies
│   └── vite.config.ts              # Vite dev server configuration
├── tests/                          # Integration & Unit Test Suite
│   ├── test_agent_integration.py   # Test suite for agent pipeline integration
│   ├── test_agent_live.py          # Live server communication tests
│   ├── test_dataset_integration.py # Real geospatial dataset verification
│   ├── test_processing_integration.py # End-to-end spatial processing test
│   └── test_upload_integration.py  # File upload endpoint unit tests
├── miscellaneous/                  # System Architecture & Technical Reports
│   ├── ARCHITECTURE.md             # Detailed technical architecture document
│   ├── TERRA_ANALYTICS_V2_REPORT.md# Complete internship & benchmark report
│   ├── CHANGELOG.md                # Development changelog
│   └── TASKS.md                    # Roadmap & task tracker
├── .gitignore                      # Environment, binary dataset & cache exclusions
├── requirements.txt                # Python backend dependencies
├── start.bat                       # One-click Windows launch script
└── README.md                       # Comprehensive project documentation
```

---

## 🛠️ Requirements & Installation

### System Prerequisites
* **Operating System**: Windows 10/11, Ubuntu 22.04+, or macOS
* **Python**: 3.11+
* **Conda Environment**: `geo-env` containing GDAL, PDAL, rasterio, shapely, ezdxf
* **Node.js**: 18+ (with `pnpm` or `npm`)

### 1. Backend Setup

It is strongly recommended to use a Conda environment to satisfy native C++ spatial libraries (GDAL, PDAL, PROJ):

```bash
# Create and activate geospatial conda environment
conda create -n geo-env -c conda-forge gdal pdal rasterio shapely ezdxf python=3.11 -y
conda activate geo-env

# Install python web & AI dependencies
pip install -r requirements.txt
```

### 2. Frontend Setup

```bash
cd frontend
pnpm install
```

---

## 🚀 Running the Application

### Option A: One-Click Launch (Windows)

Simply run the included batch script to launch both services in separate terminal windows:

```cmd
start.bat
```

### Option B: Manual Launch

**1. Launch FastAPI Backend**:
```bash
# From workspace root
conda activate geo-env
python -m uvicorn backend.main:app --reload --port 8000
```
Backend API will be live at: **`http://localhost:8000`**  
Swagger API Docs available at: **`http://localhost:8000/docs`**

**2. Launch React Frontend**:
```bash
cd frontend
pnpm run dev
```
Frontend UI will be live at: **`http://localhost:5173`**

---

## 📡 REST API Reference

| Endpoint | Method | Description |
| :--- | :---: | :--- |
| `/api/v1/health` | `GET` | System health status & application version |
| `/api/v1/upload` | `POST` | Upload geospatial input file (`.tif`, `.las`, `.laz`, `.ecw`) |
| `/api/v1/files` | `GET` | List all uploaded raw files in storage |
| `/api/v1/files/{filename}` | `DELETE` | Remove a raw file from storage |
| `/api/v1/process` | `POST` | Trigger automated map generation pipeline job |
| `/api/v1/jobs` | `GET` | List all job processing statuses |
| `/api/v1/jobs/{job_id}` | `GET` | Poll specific job progress, current step, and error state |
| `/api/v1/jobs/{job_id}/download` | `GET` | Download full output package (`deliverables_{job_id}.zip`) |
| `/api/v1/jobs/{job_id}/output/{label}` | `GET` | Download individual deliverable asset (`nDSM`, `cad_drawing`, `survey_map`) |

### Example Pipeline Request (`POST /api/v1/process`)

```json
{
  "dsm_filename": "ALSAMIT_MURUD_MAY 26_DSM.tif",
  "dtm_filename": "ALSAMIT_MURUD_MAY 26_DTM.tif",
  "las_filename": "ALSAMIT_MURUD_MAY 26_DSM POINTCLOUD_1.laz",
  "ortho_filename": "ALSAMIT_MURUD_MAY 26_ORTHOPHOTO.ecw",
  "project_name": "MURUD SITE SURVEY MAP",
  "client_name": "Aeroscan Technology LLP",
  "contour_minor": 1.0,
  "contour_major": 5.0,
  "building_threshold": 2.5,
  "canopy_threshold": 1.0
}
```

---

## 🧪 Testing & Verification

The platform includes a test suite covering file upload, dataset bounds checking, pipeline execution, and live API endpoints.

```bash
# Run all integration tests
pytest tests/ -v
```

### Test Suite Modules:
* **`tests/test_upload_integration.py`**: Verifies upload bounds, format restrictions, and 4MB chunked streaming.
* **`tests/test_processing_integration.py`**: Validates end-to-end execution of nDSM computation, contouring, DXF output, and PDF map generation.
* **`tests/test_dataset_integration.py`**: Evaluates coordinate transformations and spatial metadata parsing.
* **`tests/test_agent_integration.py`**: Tests background task queuing and status updates.

---

## 📑 Technical Documentation

For detailed architectural diagrams, LLM performance evaluations, containerization specifications, and mathematical derivations, refer to the documents in `miscellaneous/`:

* 📖 [**Architecture Specification**](file:///e:/Terra_analytics_v2/miscellaneous/ARCHITECTURE.md)
* 📊 [**Technical & Internship Report**](file:///e:/Terra_analytics_v2/miscellaneous/TERRA_ANALYTICS_V2_REPORT.md)
* 📜 [**Changelog**](file:///e:/Terra_analytics_v2/miscellaneous/CHANGELOG.md)

---

## 👨‍💻 Authors & Credits

* **Developer**: Sudipta Hore (AI Intern)
* **Organization**: Aeroscan Technology LLP, Kolkata, West Bengal
* **Academic Partner**: Symbiosis Institute of Geoinformatics, Pune
* **Supervisor**: Mr. Indranil Mondal

---

## 📄 License

Proprietary Software — Developed for **Aeroscan Technology LLP**. All rights reserved.
