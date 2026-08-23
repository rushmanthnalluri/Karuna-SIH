@echo off
title Karuna - Startup Manager

if "%1"=="run_backend" goto run_backend
if "%1"=="run_citizen" goto run_citizen
if "%1"=="run_ngo" goto run_ngo

cls

echo =================================================================
echo                  KARUNA LOCAL DEVELOPMENT STARTER
echo                     FastAPI + React Portals
echo =================================================================
echo.
echo Please select what you want to launch:
echo.
echo [1] FastAPI Backend Only          (http://localhost:8081)
echo [2] Citizen Web App Only          (http://localhost:5173)
echo [3] NGO Web App Only              (http://localhost:5174)
echo [4] FastAPI Backend + Citizen App
echo [5] FastAPI Backend + NGO App
echo [6] Full Stack: Backend + Both Portals
echo [7] Tiny Karuna ML Showcase       (FastAPI + Streamlit)
echo [8] Exit
echo.
set /p choice="Enter choice (1-8): "

if "%choice%"=="1" goto backend_only
if "%choice%"=="2" goto citizen_only
if "%choice%"=="3" goto ngo_only
if "%choice%"=="4" goto backend_and_citizen
if "%choice%"=="5" goto backend_and_ngo
if "%choice%"=="6" goto full_stack
if "%choice%"=="7" goto tiny_showcase
if "%choice%"=="8" goto end
goto invalid

:backend_only
echo.
echo Starting FastAPI backend on http://localhost:8081 ...
start "Karuna FastAPI Backend" cmd /k call "%~f0" run_backend
goto success

:citizen_only
echo.
echo Starting Citizen Web App...
start "Karuna Citizen App" cmd /k call "%~f0" run_citizen
goto success

:ngo_only
echo.
echo Starting NGO Web App...
start "Karuna NGO App" cmd /k call "%~f0" run_ngo
goto success

:backend_and_citizen
echo.
echo Starting FastAPI backend...
start "Karuna FastAPI Backend" cmd /k call "%~f0" run_backend
timeout /t 4 >nul
echo Starting Citizen Web App...
start "Karuna Citizen App" cmd /k call "%~f0" run_citizen
goto success

:backend_and_ngo
echo.
echo Starting FastAPI backend...
start "Karuna FastAPI Backend" cmd /k call "%~f0" run_backend
timeout /t 4 >nul
echo Starting NGO Web App...
start "Karuna NGO App" cmd /k call "%~f0" run_ngo
goto success

:full_stack
echo.
echo Starting FastAPI backend...
start "Karuna FastAPI Backend" cmd /k call "%~f0" run_backend
timeout /t 4 >nul
echo Starting Citizen Web App...
start "Karuna Citizen App" cmd /k call "%~f0" run_citizen
echo Starting NGO Web App...
start "Karuna NGO App" cmd /k call "%~f0" run_ngo
goto success

:tiny_showcase
echo.
echo Starting Tiny Karuna ML Showcase...
start "Tiny Karuna Backend" cmd /k "cd tiny_karuna\backend && python -m uvicorn main:app --host 0.0.0.0 --port 8082"
timeout /t 2 >nul
start "Tiny Karuna Dashboard" cmd /k "cd tiny_karuna\streamlit_app && python -m streamlit run app.py --server.port 8501"
echo.
echo Tiny Karuna Backend:   http://localhost:8082
echo Streamlit Dashboard:   http://localhost:8501
timeout /t 3 >nul
goto end

:invalid
echo.
echo Invalid choice. Please enter a number between 1 and 8.
pause
goto end

:success
echo.
echo =================================================================
echo  Services launched in separate terminal windows!
echo.
echo    FastAPI Backend:   http://localhost:8081
echo    API Docs:          http://localhost:8081/docs
echo    Citizen Portal:    http://localhost:5173
echo    NGO Portal:        http://localhost:5174
echo =================================================================
echo.
echo  SETUP REMINDER (first run only):
echo    cd backend\fastapi
echo    python -m venv .venv
echo    .venv\Scripts\activate
echo    pip install -r requirements.txt
echo    copy .env.example .env  (then fill in DATABASE_URL)
echo    alembic upgrade head
echo =================================================================
timeout /t 5 >nul
goto end

:run_backend
cd /d "%~dp0backend\fastapi"
if not exist ".venv\Scripts\activate.bat" (
    echo Virtual environment not found. Creating...
    python -m venv .venv
)
call .venv\Scripts\activate.bat
if not exist ".env" (
    echo.
    echo WARNING: .env file not found!
    echo Please copy .env.example to .env and fill in your DATABASE_URL and other settings.
    echo.
    pause
    exit /b 1
)
python -m uvicorn main:app --reload --host 0.0.0.0 --port 8081
exit /b

:run_citizen
cd /d "%~dp0frontend\website\citizen"
if not exist "node_modules" (
    echo Installing dependencies...
    npm.cmd install
)
npm.cmd run dev -- --port 5173
exit /b

:run_ngo
cd /d "%~dp0frontend\website\ngo"
if not exist "node_modules" (
    echo Installing dependencies...
    npm.cmd install
)
npm.cmd run dev -- --port 5174
exit /b

:end
