@echo off
setlocal

echo =================================================================
echo Terra Analytics V2 - Starting Services
echo =================================================================

set GEO_PYTHON=C:\ProgramData\anaconda3\envs\geo-env\python.exe

echo Starting FastAPI Backend...
start "Terra Backend" cmd /k "cd /d E:\Terra_analytics_v2 && "%GEO_PYTHON%" -m uvicorn backend.main:app --reload --reload-dir backend --port 8000"

echo Starting React Frontend...
start "Terra Frontend" cmd /k "cd /d E:\Terra_analytics_v2\frontend && pnpm run dev"

echo.
echo Both services launched in separate windows!
echo   Backend API : http://localhost:8000
echo   Frontend UI : http://localhost:5173
echo =================================================================
