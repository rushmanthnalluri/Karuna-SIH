@echo off
title Tiny Karuṇā Automatic Launcher
cls
echo ===================================================
echo   🐾 Starting Tiny Karuṇā ML Showcase... 🐾
echo ===================================================
echo.

echo [1/2] Starting FastAPI Backend on http://localhost:8081...
start "Tiny Karuna Backend" cmd /k "cd backend && python -m uvicorn main:app --host 0.0.0.0 --port 8081"

echo.
echo [2/2] Starting Streamlit Web Dashboard on http://localhost:8501...
start "Tiny Karuna Dashboard" cmd /k "cd streamlit_app && python -m streamlit run app.py --server.port 8501"

echo.
echo ===================================================
echo   🎉 Success! Both services have been launched.
echo   - Backend: http://localhost:8081
echo   - Streamlit: http://localhost:8501 (Opening browser...)
echo ===================================================
echo.
pause
